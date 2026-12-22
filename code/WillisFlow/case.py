"""读取求解前的病例输入，按原单元编号导出解剖区三维速度。"""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .physics.config import DT_MS, FRAMES, ROLES

WEIGHTS = Path(__file__).parent / "weights"
HASHES = {
    "cycle_400.pt": "406e198690c2607e5a0d6bfe557f773ba1f92fa6da2e347b51c45547f5d7fe5f",
    "cycle_1600.pt": "a2b6ba4035690560f2c9d55afa8da88533f6fecea66c0cf67f4d6bdcc0f6218d",
    "rotor.pt": "00f122a7089491132d60fb921cbd758ab2ae10cec566243b896618e9449bf56d"
}


@dataclass(frozen=True)
class Case:
    folder: Path
    name: str
    geometry_id: str
    line: Path
    front: dict
    areas: dict[str, float]
    hashes: dict[str, str]
    cells: int


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 校验失败，请核对文件来源和版本 {path}")


def verify_weights():
    for name, digest in HASHES.items():
        verify(WEIGHTS / name, digest)


def centerline(folder, front, supplied):
    if supplied is not None:
        path = Path(supplied)
    elif (folder / "qc/centerline.npz").is_file():
        path = folder / "qc/centerline.npz"
    else:
        path = folder / front.get("canonical_centerline_npz_path", "")
    if path.suffix.lower() != ".npz" or not path.is_file():
        raise FileNotFoundError("找不到中心线，请用 --centerline 指定匹配的 .npz 文件")
    verify(path, front["canonical_centerline_sha256"])
    return path


def _check_centerline_versions(qc, cfg, meta, front):
    """制网版对应 input，求解版对应 PhysCal。只有已复核的修复记录允许两版不同。"""
    exported = cfg["centerline_sha256"]
    solver = meta["centerline_sha256"]
    if solver != front["canonical_centerline_sha256"]:
        raise ValueError("预检与 PhysCal 波形的求解中心线版本不匹配")
    if exported != meta.get("mesh_centerline_at_export", solver):
        raise ValueError("制网中心线版本与预检记录不匹配")
    if exported == solver:
        return

    if (
        meta.get("review_repair_20261214") is not True
        or not meta.get("repair_source")
        or cfg.get("vtp_sha256") != meta["source_vtp"]
    ):
        raise ValueError("两版中心线不同，缺少有效的复核记录或源几何不一致")
    identity = json.loads((qc / "identity.json").read_bytes())
    keys = (
        "case", "geometry", "config", "source_vtp", "mesh_sha256", "offline_sha256",
        "mesh_centerline_at_export", "centerline_sha256", "repair_source", "review_repair_20261214",
    )
    if any(identity.get(k) != meta[k] for k in keys):
        raise ValueError("中心线修复记录与病例身份信息不匹配")
    verify(qc / "centerline_at_export.npz", exported)


def read_case(folder: Path, line: Path | None = None) -> Case:
    folder = folder.resolve()
    qc = folder / "qc"
    meta = json.loads((qc / "preflight.json").read_bytes())
    cfg = json.loads((qc / "input.json").read_bytes())
    offline = qc / "offline.json"
    verify(offline, meta["offline_sha256"])
    front = json.loads(offline.read_bytes())
    name = meta["case"]
    if not name or Path(name).name != name or name != cfg["case"]:
        raise ValueError("病例编号无效或不一致")
    if not (
        meta["geometry"] == cfg["id"] == front["geometry_id"]
        and meta["config"] == front["config_id"]
    ):
        raise ValueError("几何编号或 PhysCal 配置不匹配")
    _check_centerline_versions(qc, cfg, meta, front)
    line = centerline(folder, front, line)
    mesh = folder / meta["mesh"]
    if not mesh.name.endswith(".msh.h5") or mesh.resolve().parent != folder:
        raise ValueError("仅接受病例根目录中的求解前 .msh.h5 网格")
    verify(mesh, meta["mesh_sha256"])
    verify(folder / f"{name}.vtp", meta["source_vtp"])
    areas = {r: cfg["ports"][r.lower()]["area_mm2"] * 1e-6 for r in ROLES}
    hashes = {
        k: meta[k] for k in ("mesh_sha256", "source_vtp", "offline_sha256", "centerline_sha256")
    }
    if cfg["centerline_sha256"] != meta["centerline_sha256"]:
        hashes["mesh_centerline_at_export"] = cfg["centerline_sha256"]
        hashes["repair_source"] = meta["repair_source"]
    return Case(folder, name, meta["geometry"], line, front, areas, hashes, meta["cells"])


def load_mesh(case: Case, mesh_python: Path | None):
    # 本机 VTK 和 CUDA 分属两个 Python 环境。单环境安装也可直接调用。
    if mesh_python is None or mesh_python.resolve() == Path(sys.executable).resolve():
        from .physics.mesh import build_mesh

        return build_mesh(case.folder)
    with TemporaryDirectory(prefix="willis_mesh_") as tmp:
        native = Path(tmp) / "native.npz"
        script = Path(__file__).parent / "physics" / "mesh.py"
        subprocess.run([mesh_python, "-B", "-X", "utf8", script, case.folder, native], check=True)
        with np.load(native, allow_pickle=False) as data:
            return dict(data)


def _publish(source: Path, output: Path, digest: str):
    """让共享盘继承父目录权限。复制中断时从本地重试，回读核验后再改名。"""
    staging = output.with_name(f"{output.name}.partial-{uuid4().hex}")
    for attempt in range(3):
        try:
            if output.exists():
                raise FileExistsError(f"输出目录已存在 {output}")
            staging.mkdir(parents=True, exist_ok=True)
            for name in ("velocity.npz", "run.json"):
                shutil.copyfile(source / name, staging / name)
            if sha256(staging / "velocity.npz") != digest:
                raise OSError("速度文件回读校验失败")
            if (staging / "run.json").read_bytes() != (source / "run.json").read_bytes():
                raise OSError("运行记录回读校验失败")
            staging.rename(output)
            return
        except FileExistsError:
            raise
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def save_prediction(output: Path, case: Case, mesh, velocity, stats):
    """本地临时组装结果，发布到目标目录后清理本地副本。"""
    ids = np.flatnonzero(mesh["anat_cell"]).astype("i4")
    if not len(ids) or velocity.shape != (FRAMES, len(ids), 3) or not np.isfinite(velocity).all():
        raise ValueError("速度场的单元数、帧数或数值无效")
    if output.exists():
        raise FileExistsError(f"输出目录已存在 {output}")
    with TemporaryDirectory(prefix="willis_prediction_") as tmp:
        staging = Path(tmp)
        target = staging / "velocity.npz"
        np.savez(
            target,
            case=np.array(case.name),
            velocity_m_s=np.ascontiguousarray(velocity),
            cell_xyz_m=mesh["cell_xyz_m"][ids],
            cell_vol_m3=mesh["cell_vol_m3"][ids],
            native_index_zero_based=ids,
            phase_ms=np.arange(1, FRAMES + 1, dtype="i4") * DT_MS,
        )
        record = dict(
            case=case.name,
            geometry=case.geometry_id,
            cells=case.cells,
            anatomical=len(ids),
            inputs=case.hashes,
            weights=HASHES,
            velocity_sha256=sha256(target),
            **stats,
        )
        (staging / "run.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _publish(staging, output, record["velocity_sha256"])
    return output / "velocity.npz"
