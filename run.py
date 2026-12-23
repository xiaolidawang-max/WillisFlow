"""WillisFlow · 无参数查看测评，提供病例目录进行预测。"""

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("case", nargs="?", type=Path, help="待预测的病例目录")
    action.add_argument("--check", action="store_true", help="检查本地权重、配方和运行环境")
    parser.add_argument("--weights", type=Path, help="权重目录，优先使用 model/weights")
    parser.add_argument("--output", type=Path, help="新的输出目录，默认保存到 outputs 下")
    parser.add_argument("--mesh-python", type=Path, help="单独解析网格的 Python 解释器")
    parser.add_argument("--centerline", type=Path, help="与病例匹配的中心线 NPZ")
    args = parser.parse_args()

    if args.case is None and not args.check:
        if args.output or args.centerline:
            parser.error("请提供病例目录")
        from evaluation.verify import main as show_results

        show_results()
        return

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    from model.weights import HASHES, WEIGHTS

    args.weights = args.weights or WEIGHTS
    # The original workstation keeps VTK in a separate environment.
    vtk_python = Path("D:/software/anaconda/envs/L/python.exe")
    if args.mesh_python is None and os.name == "nt" and vtk_python.is_file():
        args.mesh_python = vtk_python

    files = list(HASHES)
    if args.check:
        files.append("recipe.json")
    missing = [name for name in files if not (args.weights / name).is_file()]
    if missing:
        parser.error(f"{args.weights} 缺少 {', '.join(missing)}。请用 --weights 指向本地权重目录")

    if args.check:
        import torch
        from model.weights import load_models
        from training.batches import load_recipe

        load_recipe(args.weights)
        load_models(args.weights, device="cpu")
        subprocess.run(
            [
                args.mesh_python or sys.executable,
                "-I",
                "-B",
                "-c",
                "import pyvista, h5py, numpy, scipy",
            ],
            check=True,
        )
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("推理需要支持 BF16 的 NVIDIA GPU 和 CUDA 版 PyTorch")
        print("权重、训练划分和依赖检查通过。GPU", torch.cuda.get_device_name())
        return

    from model.predict import predict

    output = (
        args.output
        or Path("outputs") / datetime.now().strftime("%Y%m%d_%H%M%S") / args.case.resolve().name
    )
    print(
        predict(
            args.case,
            output,
            weights=args.weights,
            mesh_python=args.mesh_python,
            centerline=args.centerline,
        )
    )


if __name__ == "__main__":
    # Isolated Python (-I) omits the script directory from the search path.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    main()
