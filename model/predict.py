"""Inference from pre-solve inputs only. All geometric quantities use SI units."""

from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from data import windows
from data.case import read_case, load_mesh, save_prediction
from data.patient import Patient
from .gpu import gpu_slot
from .rotor import add_gram
from .weights import HASHES, WEIGHTS, load_models, verify_weights

NATIVE_CHUNK = 32768
CYCLE_CHUNK = 12288


def move(d):
    if isinstance(d, dict):
        return {k: move(v) for k, v in d.items()}
    return d.to("cuda")


@contextmanager
def upstream_precision():
    # Frozen CycleNet used TF32. Window decoding runs with FP32 outside CNN autocast.
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def pair(encoded, q, e):
    # Preserve training-time rounding of each checkpoint before computing mean and difference.
    with upstream_precision():
        q, e = move(q), move(e)
        cols = []
        for net, latent in encoded:
            parts = []
            for start in range(0, len(q["s"]), CYCLE_CHUNK):
                s = slice(start, start + CYCLE_CHUNK)
                parts.append(
                    net.decode(
                        latent, {k: v[s] for k, v in q.items()}, {k: v[s] for k, v in e.items()}
                    )
                )
            cols.append(torch.cat(parts).half())
        result = torch.stack(cols, 1).cpu()
    if not torch.isfinite(result).all():
        raise ValueError("GNN 输出存在非有限值")
    return result


def window_inputs(d, encoded):
    pos, dw, near = d.local_sites()
    values = []
    for start in range(0, len(near), NATIVE_CHUNK):
        s = slice(start, start + NATIVE_CHUNK)
        values.append(pair(encoded, *d.inputs(pos[s], dw[s], near[s])))
    idx = d.grid["idx"]
    addon = windows.aggregate(torch.cat(values), idx, d.mat)
    n = len(d.mat)
    x = torch.zeros((n * windows.tl.A, windows.NC), device="cuda", dtype=torch.float16)
    x.index_copy_(0, idx.long().cuda(), d.grid["x"].cuda())
    x = x.view(n, windows.tl.A, windows.NC)
    data = dict(g=d.local_graph, mat=d.mat, B=d.B)
    add_gram(data)
    a = move(data)
    a["x"] = torch.cat((x, windows.lift(x, idx, addon)), 2)
    return a


def local_context(d, encoded, rotor):
    a = window_inputs(d, encoded)
    vol, frame, action = rotor.embed(a, 0, chunk=16)
    return vol.contiguous(memory_format=torch.channels_last_3d), frame, action


@torch.inference_mode()
def infer(d, weights=WEIGHTS):
    models, rotor = load_models(weights, "cuda")
    rotor = rotor.to(memory_format=torch.channels_last_3d)
    d.build_geometry()
    with upstream_precision():
        g = move(d.graph)
        encoded = [(m, m.encode(g)) for m in models]
    print(f"2/3  CycleNet 计算 {len(d.grid['idx']):,} 个局部采样位置", flush=True)
    context = local_context(d, encoded, rotor)
    print(f"3/3  RotorNet 修正 {len(d.ids):,} 个原生单元，{len(d.mat)} 个局部窗口", flush=True)
    velocity = np.empty((40, len(d.ids), 3), dtype="f4")
    B = d.B.cuda()
    for start in range(0, len(d.ids), NATIVE_CHUNK):
        sl = slice(start, start + NATIVE_CHUNK)
        idx = d.ids[sl]
        xyz = d.xyz[idx]
        q, e = d.inputs(xyz, d.wall[idx], idx)
        p = windows.queries(q, xyz, d.layout)
        p["q"]["prior"] = windows.baseline(pair(encoded, q, e))
        coeff = rotor.predict(context, move(p))
        velocity[:, sl] = torch.einsum("tk,nkc->tnc", B, coeff).cpu().numpy()
    return velocity


def predict(folder: Path, output: Path, *, centerline=None, mesh_python=None, weights=WEIGHTS):
    start = monotonic()
    if output.exists():
        raise FileExistsError(f"输出目录已存在 {output}")
    verify_weights(weights)
    case = read_case(folder, centerline)
    print(f"1/3  {case.name}  读取几何与 PhysCal 一维信号", flush=True)
    torch.set_num_threads(3)
    mesh = load_mesh(case, mesh_python)
    d = Patient(case, mesh)
    ready = monotonic()
    with gpu_slot():
        wait = monotonic() - ready
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("需要支持 BF16 的 NVIDIA GPU 和 CUDA 版 PyTorch")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        y = infer(d, weights)
    stats = dict(
        weights=HASHES,
        pipeline=["PhysCal 1D", "CycleNet", "RotorNet"],
        windows=len(d.mat),
        anchor_seed=d.seed,
        max_port_imbalance_rel=d.imbalance,
        queue_s=wait,
        compute_s=monotonic() - start - wait,
        torch=str(torch.__version__),
    )
    return save_prediction(output, case, mesh, y, stats)
