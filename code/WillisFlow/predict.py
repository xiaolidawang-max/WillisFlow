"""Inference from pre-solve inputs only. All geometric quantities use SI units."""
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree
import torch

from . import features, windows
from .case import WEIGHTS, read_case, load_mesh, save_prediction, verify_weights
from .gpu import gpu_slot
from .physics import geometry, physcal
from .physics.config import anchor_seed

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


class Patient:
    def __init__(self, case, mesh):
        self.name, self.geometry_id = case.name, case.geometry_id
        self.mesh = mesh
        self.xyz = mesh["cell_xyz_m"]
        self.wall = mesh["cell_dw_m"]
        if len(self.xyz) != case.cells:
            raise ValueError("网格与预检记录的单元数量不一致")
        self.ids = np.flatnonzero(mesh["anat_cell"])
        self.seed = anchor_seed(case.geometry_id)
        self.h, wave = physcal.solve(case.line, case.front, case.areas)
        self.imbalance = wave["max_port_imbalance_rel"]
        self.B, self.state = features.temporal_data(wave)
        self.arc = torch.as_tensor(self.h["arc_len_b"], dtype=torch.float32)
        self.tree = cKDTree(self.xyz)
        self.lumen = features.lumen_values(mesh)

    def build_geometry(self):
        self.grad = geometry.compute_wall_dist_gradient(
            self.xyz, self.wall, self.xyz, self.wall, k=12, ref_tree=self.tree)
        self.anchors = geometry.build_anchor_graph(
            self.h, self.xyz, self.wall, self.mesh["anat_cell"], seed=self.seed, ref_tree=self.tree)
        ai = self.anchors["anc_ids"]
        self.graph = features.fmt_cpu(features.anchor(
            geometry.dict_to_device(self.anchors, "cpu"), self.state, self.arc,
            self.B, self.h, torch.from_numpy(self.lumen[ai].astype("f4"))))
        self.layout = windows.tl.prepare(self.h, self.mesh, self.state)
        table = windows.make_tables(self.h, self.mesh, self.state)
        near = self.tree.query(self.layout["loc"], workers=1)[1]
        points = windows.points(self.h, self.mesh, near, self.grad, self.lumen, self.state,
                                self.arc, self.B, table)
        self.local_graph = features.fmt_cpu(dict(s=points["s"], v=points["v"]) |
                                             windows.inter_edges(self.layout, self.h))
        self.grid = windows.make_grid(self.mesh, self.grad, self.tree, self.layout,
                                      self.h, self.B, self.state, table)
        self.mat = torch.from_numpy(self.layout["mat"]).float()

    def local_sites(self):
        # Use the actual position of every occupied slot. Only the auxiliary
        # wall gradient and lumen moments come from the nearest mesh cell.
        idx = self.grid["idx"].numpy().astype("i8")
        win, slot = np.divmod(idx, windows.tl.A)
        pos = np.empty((len(idx), 3), dtype="f8")
        layout = self.layout
        ptr = self.grid["ptr"].numpy()
        for i in range(0, len(self.mat), 12):
            j = min(i + 12, len(self.mat))
            block = (layout["loc"][i:j, None] + layout["r"][i:j, None, None] *
                     (windows.tl.grid[None] @ layout["mat"][i:j])).reshape(-1, 3)
            sl = slice(ptr[i], ptr[j])
            pos[sl] = block[idx[sl] - i * windows.tl.A]
        near = self.tree.query(pos, workers=geometry.KD_WORKERS)[1]
        dw = self.grid["x"][:, 1].numpy().astype("f8") * layout["r"][win]
        return pos, dw, near

    def inputs(self, pos, dw, nearest, anchors=None):
        geom = geometry.precompute_point_geom(self.h, pos, dw, g_wall_world=self.grad[nearest])
        mapping = geometry.build_query_map(self.anchors if anchors is None else anchors,
                                           self.h, pos, geom, k_q=12)
        raw = geometry.dict_to_device(mapping, "cpu")
        z = torch.from_numpy(self.lumen[nearest].astype("f4"))
        q = features.nodes(raw, self.state, self.arc, self.B, self.h, z)
        return features.fmt_cpu(q), features.fmt_cpu(features.edge(raw, raw["frame"]))


def pair(encoded, q, e):
    # Preserve training-time rounding of each checkpoint before computing mean and difference.
    with upstream_precision():
        q, e = move(q), move(e)
        cols = []
        for net, latent in encoded:
            parts = []
            for start in range(0, len(q["s"]), CYCLE_CHUNK):
                s = slice(start, start + CYCLE_CHUNK)
                parts.append(net.decode(latent, {k: v[s] for k, v in q.items()},
                                        {k: v[s] for k, v in e.items()}))
            cols.append(torch.cat(parts).half())
        result = torch.stack(cols, 1).cpu()
    if not torch.isfinite(result).all():
        raise ValueError("GNN 输出存在非有限值")
    return result


def window_inputs(d, encoded):
    from .model import add_gram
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
    from .model import load_models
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


def predict(folder: Path, output: Path, *, centerline=None, mesh_python=None):
    start = monotonic()
    if output.exists():
        raise FileExistsError(f"输出目录已存在 {output}")
    verify_weights()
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
        y = infer(d)
    stats = dict(pipeline=["PhysCal 1D", "CycleNet", "RotorNet"], windows=len(d.mat),
                 anchor_seed=d.seed, max_port_imbalance_rel=d.imbalance, queue_s=wait,
                 compute_s=monotonic() - start - wait, torch=str(torch.__version__))
    return save_prediction(output, case, mesh, y, stats)
