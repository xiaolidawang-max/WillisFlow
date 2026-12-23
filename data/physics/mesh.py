"""从求解前的 Fluent 多面体网格和分区 VTP 重建单元几何。"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


PORTS = ("LICA", "RICA", "BA", "LACA", "LMCA", "RACA", "RMCA", "LPCA", "RPCA")
SEAM_MARGIN_M = 0.00020


def _anatomical_mask(path, origin_mm, xyz):
    """以 VTP 面心为准，排除人工延长段、端盖和接缝附近 0.20 mm。"""
    import pyvista as pv

    surface = pv.read(str(path))
    if "port_id" not in surface.cell_data:
        raise ValueError(f"{path} 缺少单元分区 port_id")
    wall = np.asarray(surface.cell_data["port_id"]).ravel() == 1
    if wall.size != surface.n_cells or not wall.any() or wall.all():
        raise ValueError("VTP 必须同时包含真实管壁和人工延长段或端盖")
    origin = np.asarray(origin_mm, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("原点 origin_mm 必须是三个有限坐标")
    centers = (np.asarray(surface.cell_centers().points, dtype=np.float64) - origin) * 1e-3
    dist_wall = cKDTree(centers[wall]).query(xyz, workers=3)[0]
    dist_other = cKDTree(centers[~wall]).query(xyz, workers=3)[0]
    mask = (dist_wall < dist_other) & (dist_other > SEAM_MARGIN_M)
    if not mask.any() or mask.all():
        raise ValueError("解剖区域掩膜异常，请核对 VTP 分区、原点及单位")
    return mask


def _face_geometry(mesh, n_faces):
    """用多边形顶点均值计算面心，分块累加有向面积向量。"""
    coords = mesh["nodes/coords"]
    if len(coords) != 1:
        raise ValueError("仅支持单坐标区网格")
    points = next(iter(coords.values()))[:].astype(np.float64, copy=False)
    faces = mesh["faces/nodes/1"]
    sizes = faces["nnodes"][:].astype(np.int64)
    ids = faces["nodes"][:].astype(np.int64) - 1
    if sizes.shape != (n_faces,) or sizes.min() < 3:
        raise ValueError("面数与 preflight 不符或存在少于三个顶点的面")
    offsets = np.r_[0, sizes.cumsum()]
    if offsets[-1] != len(ids) or ids.min() < 0 or ids.max() >= len(points):
        raise ValueError("面与节点的连接索引无效")

    centers = np.empty((n_faces, 3), dtype=np.float64)
    vectors = np.empty_like(centers)
    for start in range(0, n_faces, 160_000):
        stop = min(start + 160_000, n_faces)
        first = offsets[start:stop] - offsets[start]
        count = sizes[start:stop]
        vertices = points[ids[offsets[start] : offsets[stop]]]
        centers[start:stop] = np.add.reduceat(vertices, first, axis=0) / count[:, None]
        vertices -= np.repeat(centers[start:stop], count, axis=0)
        following = np.roll(vertices, -1, axis=0)
        following[first + count - 1] = vertices[first]
        vectors[start:stop] = 0.5 * np.add.reduceat(np.cross(vertices, following), first, axis=0)
    return centers, vectors


def _face_cells(dataset, n_faces, n_cells):
    """Fluent 从 1 编号，缺少相邻单元的边界面以 -1 表示。"""
    first = int(np.asarray(dataset.attrs["minId"]).flat[0]) - 1
    if first < 0 or first + len(dataset) > n_faces:
        raise ValueError(f"{dataset.name} 的面编号超出网格范围")
    cells = np.full(n_faces, -1, dtype=np.int64)
    cells[first : first + len(dataset)] = dataset[:].astype(np.int64) - 1
    if cells.max() >= n_cells or cells.min() < -1:
        raise ValueError(f"{dataset.name} 的单元编号无效")
    return cells


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _norm(a):
    return np.sqrt(_dot(a, a))


def _cell_geometry(centers, vectors, owner, neighbor, n_cells):
    """沿两侧单元中心连线校正面法向，用散度定理计算体积。"""
    internal = np.flatnonzero(neighbor >= 0)
    boundary = np.flatnonzero(neighbor < 0)
    i, j, b = owner[internal], neighbor[internal], owner[boundary]

    def total(indices, values=None):
        return np.bincount(indices, weights=values, minlength=n_cells)

    count = total(owner) + total(j)
    if count.min() < 4:
        raise ValueError("存在少于四个面的多面体单元")
    xyz = np.column_stack(
        [(total(owner, axis) + total(j, axis[internal])) / count for axis in centers.T]
    )
    dx = xyz[j] - xyz[i]
    db = centers[boundary] - xyz[b]
    inside, outer = vectors[internal], vectors[boundary]
    inside[_dot(inside, dx) < 0] *= -1
    outer[_dot(outer, db) < 0] *= -1

    def signed_sum(inner_values, outer_values):
        return total(i, inner_values) - total(j, inner_values) + total(b, outer_values)

    areas = _norm(inside)
    surface = total(i, areas) + total(j, areas) + total(b, _norm(outer))
    residual = np.column_stack([signed_sum(x, y) for x, y in zip(inside.T, outer.T)])
    closure = (_norm(residual) / surface).max()
    if not closure < 1e-4:
        raise ValueError(f"网格单元未闭合，最大相对残差为 {closure:.6g}")
    volume = (
        total(i, _dot(centers[internal] - xyz[i], inside))
        - total(j, _dot(centers[internal] - xyz[j], inside))
        + total(b, _dot(db, outer))
    ) / 3
    if not np.isfinite(volume).all() or volume.min() <= 1e-18:
        raise ValueError("单元体积无效")
    return xyz, volume


def build_mesh(folder: Path) -> dict[str, np.ndarray]:
    """读取病例目录，按原始单元编号返回 SI 单位的几何和布尔掩膜。"""
    folder = Path(folder)
    preflight = json.loads((folder / "qc/preflight.json").read_bytes())
    inputs = json.loads((folder / "qc/input.json").read_bytes())
    n, nf = preflight["cells"], preflight["faces"]
    path = folder / preflight["mesh"]
    if not path.name.endswith(".msh.h5") or n < 1 or nf < 1:
        raise ValueError("需要有效的求解前 .msh.h5 网格")
    with h5py.File(path, "r") as f:
        mesh = f["meshes/1"]
        if mesh["cells/zoneTopology/maxId"][:].max() != n:
            raise ValueError("网格单元数与 preflight 不符")
        zones = mesh["faces/zoneTopology"]
        names = zones["name"][0].decode().upper().split(";")
        regions = {
            name: slice(int(lo) - 1, int(hi))
            for name, lo, hi in zip(names, zones["minId"][:], zones["maxId"][:])
        }
        if not {"WALL", *PORTS}.issubset(regions):
            raise ValueError("网格缺少壁面或九个出入口分区")
        owner = _face_cells(mesh["faces/c0/1"], nf, n)
        neighbor = _face_cells(mesh["faces/c1/1"], nf, n)
        if owner.min() < 0:
            raise ValueError("存在未分配所属单元的面")
        centers, vectors = _face_geometry(mesh, nf)

    xyz, volume = _cell_geometry(centers, vectors, owner, neighbor, n)
    for role in PORTS:
        area_mm2 = _norm(vectors[regions[role]]).sum() * 1e6
        expected = inputs["ports"][role.lower()]["area_mm2"]
        if expected <= 0 or not abs(area_mm2 / expected - 1) < 0.001:
            raise ValueError(f"{role} 面积与输入记录不符")
    expected_volume = inputs["volume_mm3"]
    if expected_volume <= 0 or not abs(volume.sum() * 1e9 / expected_volume - 1) < 0.02:
        raise ValueError("网格总体积与输入记录不符")
    wall = centers[regions["WALL"]].copy()
    del centers, vectors, owner, neighbor
    if not len(wall):
        raise ValueError("壁面分区为空")
    distance = cKDTree(wall).query(xyz, workers=3)[0]
    mask = _anatomical_mask(folder / (preflight["case"] + ".vtp"), preflight["origin_mm"], xyz)
    return dict(cell_xyz_m=xyz, cell_vol_m3=volume, cell_dw_m=distance, anat_cell=mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    arrays = build_mesh(args.folder)
    with args.output.open("xb") as stream:
        np.savez(stream, **arrays)
