"""从求解前几何与离线一维波形预测整个心动周期的三维速度。"""
import argparse
import os
from pathlib import Path
from datetime import datetime

from .case import WEIGHTS, verify_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", nargs="?", type=Path, help="包含网格、VTP 和 qc 文件的病例目录")
    p.add_argument("--centerline", type=Path, help="指定匹配的中心线 NPZ 文件")
    local = Path("D:/software/anaconda/envs/L/python.exe")
    p.add_argument("--mesh-python", type=Path, default=local if local.is_file() else None,
                   help="带 PyVista 和 h5py 的 Python")
    p.add_argument("--check", action="store_true", help="只检查依赖和权重，不需要病例")
    p.add_argument("--output", type=Path, help="新建输出目录，默认保存到 Z 盘 CFD 结果目录")
    args = p.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    import sys
    import subprocess
    import torch
    from .model import load_models
    from .predict import predict
    if args.check:
        from .batches import HOLDOUTS, TRAIN, RECIPE
        from .training import CYCLE, ROTOR
        if (sorted(sum(HOLDOUTS, [])) != sorted(TRAIN)
                or len(set(TRAIN)) != 46
                or list(CYCLE.checkpoints) != RECIPE["cycle"]["ema_steps"]
                or ROTOR.checkpoints[0] != RECIPE["rotor"]["ema_step"]):
            p.error("训练分组或模型版本不匹配")
        verify_weights()
        nets, rotor = load_models(WEIGHTS, device="cpu")
        subprocess.run([args.mesh_python or sys.executable, "-I", "-B", "-c",
                        "import pyvista, h5py, numpy, scipy"], check=True)
        print("权重与依赖检查通过。%s 两个检查点 → %s" %
              (type(nets[0]).__name__, type(rotor).__name__))
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            p.error("当前设备不能运行 BF16 GPU 推理")
        print("GPU", torch.cuda.get_device_name())
        return
    if args.case is None:
        p.error("请提供病例目录，或用 --check 检查运行环境")
    out = args.output or (Path("Z:/willis/cfd_runs/WillisFlow") /
                          datetime.now().strftime("%Y%m%d_%H%M%S") / args.case.resolve().name)
    print(predict(args.case, out, centerline=args.centerline, mesh_python=args.mesh_python))


if __name__ == "__main__":
    main()
