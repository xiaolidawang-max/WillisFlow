"""从中心线与网格构建水力图、锚点及局部坐标。"""

from __future__ import annotations
import math
import os
from pathlib import Path
from typing import Any
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import Tensor
from .config import MU, N_SMOOTH_BRANCHES, ROLES

KD_WORKERS: int = int(os.environ.get("WILLIS_KD_WORKERS", "3"))


def _clip_vec_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    nrm = np.linalg.norm(v, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.maximum(nrm, 1.0e-12))
    return v * scale


def _clip_vec_norm_torch(v: Tensor, max_norm: float) -> Tensor:
    nrm = torch.linalg.norm(v, dim=-1, keepdim=True)
    return v * torch.clamp(max_norm / torch.clamp(nrm, min=1.0e-12), max=1.0)


def dict_to_device(d: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Recursively move numpy/torch array leaves of a nested geometry dict onto ``device``."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if k == "struct_T":
            continue
        if isinstance(v, dict):
            out[k] = dict_to_device(v, device)
        elif isinstance(v, np.ndarray):
            if np.issubdtype(v.dtype, np.integer):
                out[k] = torch.as_tensor(v, dtype=torch.long, device=device)
            elif np.issubdtype(v.dtype, np.bool_):
                out[k] = torch.as_tensor(v, dtype=torch.bool, device=device)
            else:
                out[k] = torch.as_tensor(v, dtype=torch.float32, device=device)
        elif isinstance(v, Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def rodrigues_transport(v: np.ndarray, t_from: np.ndarray, t_to: np.ndarray) -> np.ndarray:
    """Minimal-rotation parallel transport of unit normal vector ``v`` from ``t_from`` to ``t_to``."""
    c = float(np.clip(np.dot(t_from, t_to), -1.0, 1.0))
    axis = np.cross(t_from, t_to)
    s = float(np.linalg.norm(axis))
    if s < 1.0e-10:
        out = v - np.dot(v, t_to) * t_to
    else:
        k = axis / s
        out = v * c + np.cross(k, v) * s + k * (np.dot(k, v) * (1.0 - c))
        out = out - np.dot(out, t_to) * t_to
    nrm = float(np.linalg.norm(out))
    return out / max(nrm, 1.0e-12)


def minimal_rotation_matrix(t_from: np.ndarray, t_to: np.ndarray) -> np.ndarray:
    """Exact 3x3 O(3)-equivariant minimal-rotation matrix mapping unit vector ``t_from -> t_to``."""
    c = float(np.clip(np.dot(t_from, t_to), -1.0, 1.0))
    v = np.cross(t_from, t_to)
    s = float(np.linalg.norm(v))
    if s < 1.0e-10:
        return np.eye(3, dtype=np.float64)
    k = v / s
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def load_centerline_dict(cl_path: Path | str | dict[str, Any]) -> dict[str, Any]:
    """Load centerline ``.npz`` into a dictionary on original coordinates."""
    if isinstance(cl_path, dict):
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cl_path.items()}
    with np.load(Path(cl_path), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def _compute_smooth_branch_affinity(
    b_i: np.ndarray,
    alpha_i: np.ndarray,
    b_j: np.ndarray,
    alpha_j: np.ndarray,
) -> np.ndarray:
    match = (b_i[..., :, None] == b_j[..., None, :]).astype(np.float64)
    return np.sum(alpha_i[..., :, None] * alpha_j[..., None, :] * match, axis=(-2, -1))


def _compute_smooth_1hop_branch_affinity(
    b_i: np.ndarray,
    alpha_i: np.ndarray,
    b_j: np.ndarray,
    alpha_j: np.ndarray,
    b_adj_1: np.ndarray,
) -> np.ndarray:
    adj = b_adj_1[b_i[..., :, None], b_j[..., None, :]].astype(np.float64)
    return np.sum(alpha_i[..., :, None] * alpha_j[..., None, :] * adj, axis=(-2, -1))


def build_hydraulics(cl_path: Path | str | dict[str, Any]) -> dict[str, Any]:
    """对齐支路方向，计算黏性阻力、Bishop 标架、局部曲率和沿支路的输运特征。"""
    z = load_centerline_dict(cl_path)
    pts = z["points_m"].astype(np.float64)
    tans_raw = z["tangents"].astype(np.float64)
    rad = np.maximum(z["wall_radius_m"].astype(np.float64), 1.5e-4)
    offsets = z["branch_offsets"].astype(np.int64)
    end_nodes = z["branch_end_nodes"].astype(np.int64)
    graph_nodes = z["graph_nodes_m"].astype(np.float64)
    port_nodes = z["port_graph_nodes"].astype(np.int64)
    port_roles = [str(r) for r in z["port_roles"]]

    n_nodes = len(graph_nodes)
    n_branches = len(end_nodes)
    M_pts = len(pts)

    deg = np.zeros(n_nodes, dtype=np.float64)
    inc_branches: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for b in range(n_branches):
        u, v = int(end_nodes[b, 0]), int(end_nodes[b, 1])
        deg[u] += 1.0
        deg[v] += 1.0
        inc_branches[u].append((b, 0))
        inc_branches[v].append((b, 1))

    role_to_node = {
        role: int(port_nodes[i]) for i, role in enumerate(port_roles) if int(port_nodes[i]) >= 0
    }
    cow_centroid = np.mean(pts, axis=0)

    R_b = np.zeros(n_branches, dtype=np.float64)
    arc_len_b = np.zeros(n_branches, dtype=np.float64)
    t_out_u = np.zeros((n_branches, 3), dtype=np.float64)
    t_out_v = np.zeros((n_branches, 3), dtype=np.float64)
    pt_branch = np.zeros(M_pts, dtype=np.int64)
    oriented_t = np.zeros((M_pts, 3), dtype=np.float64)
    bishop_n1 = np.zeros((M_pts, 3), dtype=np.float64)
    bishop_n2 = np.zeros((M_pts, 3), dtype=np.float64)
    curv_vec = np.zeros((M_pts, 3), dtype=np.float64)
    dr_ds = np.zeros(M_pts, dtype=np.float64)
    s_frac_pt = np.zeros(M_pts, dtype=np.float64)
    xi_res_pt = np.zeros(M_pts, dtype=np.float64)
    dist_end = np.zeros(M_pts, dtype=np.float64)
    r_prev3 = np.zeros(M_pts, dtype=np.float64)
    r_next3 = np.zeros(M_pts, dtype=np.float64)
    k_prev3 = np.zeros((M_pts, 3), dtype=np.float64)
    k_next3 = np.zeros((M_pts, 3), dtype=np.float64)
    P_from_u = np.broadcast_to(np.eye(3, dtype=np.float64), (M_pts, 3, 3)).copy()
    P_from_v = np.broadcast_to(np.eye(3, dtype=np.float64), (M_pts, 3, 3)).copy()
    w_from_u = np.ones(M_pts, dtype=np.float64)
    w_from_v = np.ones(M_pts, dtype=np.float64)
    dean_from_u = np.zeros((M_pts, 3), dtype=np.float64)
    dean_from_v = np.zeros((M_pts, 3), dtype=np.float64)
    bend_exposure = np.zeros(M_pts, dtype=np.float64)

    for b in range(n_branches):
        s0, s1 = int(offsets[b]), int(offsets[b + 1])
        u, v = int(end_nodes[b, 0]), int(end_nodes[b, 1])
        pt_branch[s0:s1] = b
        p_seg = pts[s0:s1]
        r_seg = rad[s0:s1]
        t_seg = tans_raw[s0:s1].copy()
        m = len(p_seg)

        reversed_seg = False
        if m >= 2:
            d_start_u = np.linalg.norm(p_seg[0] - graph_nodes[u])
            d_end_u = np.linalg.norm(p_seg[-1] - graph_nodes[u])
            fwd = p_seg[1:] - p_seg[:-1]
            mid_t = t_seg[:-1] + t_seg[1:]
            t_seg *= 1.0 if np.sum(fwd * mid_t) >= 0 else -1.0
            if d_end_u < d_start_u:
                reversed_seg = True
                t_seg = -t_seg
        t_seg = t_seg / np.maximum(np.linalg.norm(t_seg, axis=1, keepdims=True), 1.0e-12)

        ord_idx = np.arange(m - 1, -1, -1) if reversed_seg else np.arange(m)
        p_ord = p_seg[ord_idx]
        r_ord = r_seg[ord_idx]
        t_ord = t_seg[ord_idx]

        if m >= 2:
            ds = np.linalg.norm(np.diff(p_ord, axis=0), axis=1)
            arc_loc = np.concatenate([[0.0], np.cumsum(ds)])
            L_arc = max(float(arc_loc[-1]), 1.0e-4)
            r_mid = 0.5 * (r_ord[:-1] + r_ord[1:])
            R_b[b] = float(np.sum(8.0 * MU * ds / (math.pi * r_mid**4)))
        else:
            arc_loc = np.array([0.0])
            L_arc = max(float(np.linalg.norm(graph_nodes[v] - graph_nodes[u])), 1.0e-4)
            R_b[b] = 8.0 * MU * L_arc / (math.pi * r_ord[0] ** 4)
        arc_len_b[b] = L_arc

        t_out_u[b] = t_ord[0]
        t_out_v[b] = -t_ord[-1]

        k_ord = np.zeros_like(t_ord)
        dr_ord = np.zeros(m, dtype=np.float64)
        if m >= 3:
            w = min(3, m - 1)
            for i in range(m):
                i0 = max(0, i - w)
                i1 = min(m - 1, i + w)
                da = max(arc_loc[i1] - arc_loc[i0], 1.0e-5)
                dtv = t_ord[i1] - t_ord[i0]
                dtv = dtv - np.dot(dtv, t_ord[i]) * t_ord[i]
                k_ord[i] = dtv / da
                dr_ord[i] = (r_ord[i1] - r_ord[i0]) / da

        r_ref = max(float(np.mean(r_ord)), 1.5e-4)
        to_cow = cow_centroid - p_ord[0]
        to_cow_perp = to_cow - np.dot(to_cow, t_ord[0]) * t_ord[0]
        to_cow_norm = float(np.linalg.norm(to_cow_perp))
        c_dir = to_cow_perp / math.sqrt(to_cow_norm * to_cow_norm + (0.25 * r_ref) ** 2)

        k_mean = np.mean(k_ord, axis=0)
        k_perp = k_mean - np.dot(k_mean, t_ord[0]) * t_ord[0]
        k_norm_val = float(np.linalg.norm(k_perp))
        k_dir = k_perp / math.sqrt(k_norm_val * k_norm_val + (0.05 / r_ref) ** 2)

        w_k = math.exp(-((to_cow_norm / (0.5 * r_ref)) ** 2))
        n1_seed = c_dir + w_k * k_dir
        n1_seed = n1_seed - np.dot(n1_seed, t_ord[0]) * t_ord[0]
        if float(np.linalg.norm(n1_seed)) < 1.0e-8:
            diffs = graph_nodes - p_ord[0]
            diffs_perp = diffs - np.outer(diffs @ t_ord[0], t_ord[0])
            best_idx = int(np.argmax(np.linalg.norm(diffs_perp, axis=1)))
            n1_seed = diffs_perp[best_idx]
        n1_seed = n1_seed / max(float(np.linalg.norm(n1_seed)), 1.0e-12)

        n1_ord = np.zeros((m, 3), dtype=np.float64)
        n2_ord = np.zeros((m, 3), dtype=np.float64)
        n1_ord[0] = n1_seed
        n2_ord[0] = np.cross(t_ord[0], n1_ord[0])
        n2_ord[0] /= max(float(np.linalg.norm(n2_ord[0])), 1.0e-12)
        for i in range(1, m):
            n1_ord[i] = rodrigues_transport(n1_ord[i - 1], t_ord[i - 1], t_ord[i])
            n2_ord[i] = np.cross(t_ord[i], n1_ord[i])
            n2_ord[i] /= max(float(np.linalg.norm(n2_ord[i])), 1.0e-12)

        s_prev = np.clip(arc_loc - 3.0 * r_ord, 0.0, L_arc)
        s_next = np.clip(arc_loc + 3.0 * r_ord, 0.0, L_arc)
        if m >= 2 and L_arc > 1.0e-12:
            rp3_ord = np.interp(s_prev, arc_loc, r_ord)
            rn3_ord = np.interp(s_next, arc_loc, r_ord)
            kp3_ord = np.stack([np.interp(s_prev, arc_loc, k_ord[:, d]) for d in range(3)], axis=1)
            kn3_ord = np.stack([np.interp(s_next, arc_loc, k_ord[:, d]) for d in range(3)], axis=1)
        else:
            rp3_ord = r_ord.copy()
            rn3_ord = r_ord.copy()
            kp3_ord = k_ord.copy()
            kn3_ord = k_ord.copy()

        # Local within-branch 4.5R Dean curvature transport & parallel transport frames
        r_mean_b = max(float(np.mean(r_ord)), 2.0e-4)
        Pu_ord = np.broadcast_to(np.eye(3, dtype=np.float64), (m, 3, 3)).copy()
        Pv_ord = np.broadcast_to(np.eye(3, dtype=np.float64), (m, 3, 3)).copy()
        du_ord = np.zeros((m, 3), dtype=np.float64)
        dv_ord = np.zeros((m, 3), dtype=np.float64)
        for i in range(1, m):
            ds_step = float(arc_loc[i] - arc_loc[i - 1])
            R_step = minimal_rotation_matrix(t_ord[i - 1], t_ord[i])
            Pu_ord[i] = R_step @ Pu_ord[i - 1]
            dec_k = math.exp(-ds_step / (4.5 * max(float(r_ord[i]), 2.0e-4)))
            du_ord[i] = (R_step @ du_ord[i - 1]) * dec_k + (-k_ord[i]) * ds_step
            du_ord[i] = du_ord[i] - np.dot(du_ord[i], t_ord[i]) * t_ord[i]
        for i in range(m - 2, -1, -1):
            ds_step = float(arc_loc[i + 1] - arc_loc[i])
            R_step = minimal_rotation_matrix(t_ord[i + 1], t_ord[i])
            Pv_ord[i] = R_step @ Pv_ord[i + 1]
            dec_k = math.exp(-ds_step / (4.5 * max(float(r_ord[i]), 2.0e-4)))
            dv_ord[i] = (R_step @ dv_ord[i + 1]) * dec_k + (-k_ord[i]) * ds_step
            dv_ord[i] = dv_ord[i] - np.dot(dv_ord[i], t_ord[i]) * t_ord[i]
        wu_ord = np.exp(-arc_loc / (5.0 * r_mean_b))
        wv_ord = np.exp(-(L_arc - arc_loc) / (5.0 * r_mean_b))
        du_ord = _clip_vec_norm(du_ord, 2.0)
        dv_ord = _clip_vec_norm(dv_ord, 2.0)

        sfrac_ord = arc_loc / max(L_arc, 1.0e-6)
        dend_ord = np.minimum(arc_loc, L_arc - arc_loc)
        inv_map = s0 + ord_idx
        oriented_t[inv_map] = t_ord
        bishop_n1[inv_map] = n1_ord
        bishop_n2[inv_map] = n2_ord
        curv_vec[inv_map] = k_ord
        dr_ds[inv_map] = dr_ord
        s_frac_pt[inv_map] = sfrac_ord
        dist_end[inv_map] = dend_ord
        r_prev3[inv_map] = rp3_ord
        r_next3[inv_map] = rn3_ord
        k_prev3[inv_map] = kp3_ord
        k_next3[inv_map] = kn3_ord
        P_from_u[inv_map] = Pu_ord
        P_from_v[inv_map] = Pv_ord
        w_from_u[inv_map] = wu_ord
        w_from_v[inv_map] = wv_ord
        dean_from_u[inv_map] = du_ord
        dean_from_v[inv_map] = dv_ord

        # Symmetric within-branch bend-exposure scalar for O(3)-invariant siphon anchor stratification
        if m >= 2:
            e_u = np.zeros(m, dtype=np.float64)
            e_v = np.zeros(m, dtype=np.float64)
            for i in range(1, m):
                ds_e = float(np.linalg.norm(p_ord[i] - p_ord[i - 1]))
                r_m_e = max(0.5 * float(r_ord[i - 1] + r_ord[i]), 2.0e-4)
                k_c = 0.5 * (k_ord[i - 1] + k_ord[i])
                k_p = k_c - float(np.dot(k_c, t_ord[i])) * t_ord[i]
                kr_m = min(float(np.linalg.norm(k_p)) * r_m_e, 1.5)
                e_u[i] = math.exp(-ds_e / (12.0 * r_m_e)) * e_u[i - 1] + (kr_m * kr_m) * (
                    ds_e / r_m_e
                )
            for i in range(m - 2, -1, -1):
                ds_e = float(np.linalg.norm(p_ord[i] - p_ord[i + 1]))
                r_m_e = max(0.5 * float(r_ord[i + 1] + r_ord[i]), 2.0e-4)
                k_c = 0.5 * (k_ord[i + 1] + k_ord[i])
                k_p = k_c - float(np.dot(k_c, t_ord[i])) * t_ord[i]
                kr_m = min(float(np.linalg.norm(k_p)) * r_m_e, 1.5)
                e_v[i] = math.exp(-ds_e / (12.0 * r_m_e)) * e_v[i + 1] + (kr_m * kr_m) * (
                    ds_e / r_m_e
                )
            bend_exposure[inv_map] = 0.5 * (e_u + e_v)

        # Pressure interpolation uses cumulative viscous resistance along each branch.
        if m >= 2:
            r_visc_seg = 8.0 * MU * ds / (math.pi * (r_mid**4))
            cum_r = np.concatenate([[0.0], np.cumsum(r_visc_seg)])
            xi_res_pt[inv_map] = cum_r / max(float(cum_r[-1]), 1.0e-12)
        else:
            xi_res_pt[inv_map] = 0.5

    branch_adj = np.eye(n_branches, dtype=bool)
    for node in range(n_nodes):
        inc = inc_branches[node]
        for bi, _ in inc:
            for bj, _ in inc:
                branch_adj[bi, bj] = True

    return {
        "n_nodes": n_nodes,
        "n_branches": n_branches,
        "end_nodes": end_nodes,
        "R_b": R_b,
        "arc_len_b": arc_len_b,
        "points_m": pts,
        "tangents": oriented_t,
        "bishop_n1": bishop_n1,
        "bishop_n2": bishop_n2,
        "curv_vec": curv_vec,
        "dr_ds": dr_ds,
        "s_frac_pt": s_frac_pt,
        "xi_res_pt": xi_res_pt,
        "dist_end": dist_end,
        "r_prev3": r_prev3,
        "r_next3": r_next3,
        "k_prev3": k_prev3,
        "k_next3": k_next3,
        "t_out_u": t_out_u,
        "t_out_v": t_out_v,
        "P_from_u": P_from_u,
        "P_from_v": P_from_v,
        "w_from_u": w_from_u,
        "w_from_v": w_from_v,
        "dean_from_u": dean_from_u,
        "dean_from_v": dean_from_v,
        "bend_exposure": bend_exposure,
        "branch_adj": branch_adj,
        "radius_m": rad,
        "pt_branch": pt_branch,
        "role_to_node": role_to_node,
        "graph_nodes_m": graph_nodes,
        "node_deg": deg,
    }


def prepare_1d_graph(
    hyd: dict[str, Any], port_areas: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """按三入六出顺序固定节点列。自环支路对同一节点的流入、流出相抵。"""
    if any(not np.isfinite(port_areas[r]) or port_areas[r] <= 0 for r in ROLES):
        raise ValueError("九个端口的面积必须为正且有限。")
    ports = [hyd["role_to_node"][role] for role in ROLES]
    if len(set(ports)) != len(ROLES):
        raise ValueError("九个端口必须对应不同的中心线节点。")
    end_nodes = hyd["end_nodes"]
    incidence = np.zeros((len(end_nodes), hyd["n_nodes"]), dtype=np.float64)
    branches = np.arange(len(end_nodes))
    incidence[branches, end_nodes[:, 0]] += 1.0
    incidence[branches, end_nodes[:, 1]] -= 1.0
    return incidence, incidence[:, ports[3:]].T.copy()


def compute_wall_dist_gradient(
    xyz_m: np.ndarray,
    dw_m: np.ndarray,
    ref_xyz_m: np.ndarray,
    ref_dw_m: np.ndarray,
    k: int = 12,
    ref_tree: cKDTree | None = None,
) -> np.ndarray:
    """GPU-accelerated (`torch.float64`) O(3)-equivariant ridge-regularized WLS gradient of `d_wall`."""
    n_pts = len(xyz_m)
    k_eff = min(k + 1, len(ref_xyz_m))
    if k_eff < 4:
        return np.zeros((n_pts, 3), dtype=np.float64)
    if ref_tree is not None:
        dists, nbrs = ref_tree.query(xyz_m, k=k_eff, workers=KD_WORKERS)
    else:
        c_ref = np.mean(ref_xyz_m, axis=0, keepdims=True)
        dists, nbrs = cKDTree(ref_xyz_m - c_ref).query(xyz_m - c_ref, k=k_eff, workers=KD_WORKERS)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_x_g = torch.as_tensor(ref_xyz_m, dtype=torch.float64, device=dev)
    ref_d_g = torch.as_tensor(ref_dw_m, dtype=torch.float64, device=dev)
    out = np.empty((n_pts, 3), dtype=np.float64)
    eye3 = torch.eye(3, dtype=torch.float64, device=dev).unsqueeze(0)

    with torch.no_grad():
        for s0 in range(0, n_pts, 65536):
            s1 = min(s0 + 65536, n_pts)
            qx = torch.as_tensor(xyz_m[s0:s1], dtype=torch.float64, device=dev)
            qd = torch.as_tensor(dw_m[s0:s1], dtype=torch.float64, device=dev)
            dc = torch.as_tensor(dists[s0:s1], dtype=torch.float64, device=dev)
            nc = torch.as_tensor(nbrs[s0:s1], dtype=torch.long, device=dev)

            dx = ref_x_g[nc] - qx.unsqueeze(1)
            dd = ref_d_g[nc] - qd.unsqueeze(1)
            h = torch.clamp(dc[:, -1:], min=1.0e-4)
            w = torch.exp(-2.0 * (dc / h) ** 2) * (dc > 1.0e-9).to(torch.float64)
            dx_n = dx / h.unsqueeze(-1)
            dd_n = dd / h
            M_mat = torch.einsum("nk,nka,nkb->nab", w, dx_n, dx_n)
            w_sum = torch.clamp(torch.sum(w, dim=1), min=1.0e-6)
            M_mat = M_mat + (0.08 * w_sum)[:, None, None] * eye3
            rhs = torch.einsum("nk,nk,nka->na", w, dd_n, dx_n)
            g = torch.linalg.solve(M_mat, rhs.unsqueeze(-1)).squeeze(-1)
            gn = torch.linalg.norm(g, dim=1, keepdim=True)
            g = g * torch.clamp(1.5 / torch.clamp(gn, min=1.0e-12), max=1.0)
            out[s0:s1] = g.cpu().numpy()
    return out


def precompute_point_geom(
    hyd: dict[str, Any],
    xyz_m: np.ndarray,
    d_wall_m: np.ndarray,
    ref_xyz_m: np.ndarray | None = None,
    ref_dw_m: np.ndarray | None = None,
    ref_tree: cKDTree | None = None,
    blend_beta: float = 6.0,
    cutoff_gamma: float = 0.40,
    g_wall_world: np.ndarray | None = None,
    omega_rad_s: float = 2.0 * math.pi / 0.80,
) -> dict[str, Any]:
    """按至多四条近邻支路的壁面间距加权，计算几何特征和局部标架。"""
    if g_wall_world is not None:
        g_wall_w = g_wall_world
    elif ref_xyz_m is not None and ref_dw_m is not None:
        g_wall_w = compute_wall_dist_gradient(
            xyz_m, d_wall_m, ref_xyz_m, ref_dw_m, k=12, ref_tree=ref_tree
        )
    else:
        g_wall_w = compute_wall_dist_gradient(xyz_m, d_wall_m, xyz_m, d_wall_m, k=12)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pts = hyd["points_m"].astype(np.float64)
    c_mid = np.mean(pts, axis=0, keepdims=True)
    n_pts = len(xyz_m)
    n_b = int(hyd["n_branches"])
    M = min(N_SMOOTH_BRANCHES, n_b)
    end_nodes = hyd["end_nodes"].astype(np.int64)
    pt_b = hyd["pt_branch"].astype(np.int64)

    out_frame = np.empty((n_pts, 3, 3), dtype=np.float32)
    out_sf = np.empty((n_pts, 20), dtype=np.float32)
    out_alpha = np.empty((n_pts, M), dtype=np.float32)
    out_bm = np.empty((n_pts, M), dtype=np.int64)
    out_xires = np.empty((n_pts, M), dtype=np.float32)
    out_Am = np.empty((n_pts, M), dtype=np.float32)
    out_Rm = np.empty((n_pts, M), dtype=np.float32)
    out_phi2m = np.empty((n_pts, M), dtype=np.float32)
    out_proxm = np.empty((n_pts, M), dtype=np.float32)
    out_knormm = np.empty((n_pts, M), dtype=np.float32)
    out_oddsf = np.empty((n_pts, M, 4), dtype=np.float32)
    out_tm_w = np.empty((n_pts, M, 3), dtype=np.float32)
    out_tm_l = np.empty((n_pts, M, 3), dtype=np.float32)
    out_kdiffm_l = np.empty((n_pts, M, 3), dtype=np.float32)
    out_FPu = np.empty((n_pts, M, 3, 3), dtype=np.float32)
    out_FPv = np.empty((n_pts, M, 3, 3), dtype=np.float32)
    out_wu = np.empty((n_pts, M), dtype=np.float32)
    out_wv = np.empty((n_pts, M), dtype=np.float32)
    out_du_l = np.empty((n_pts, M, 3), dtype=np.float32)
    out_dv_l = np.empty((n_pts, M, 3), dtype=np.float32)
    out_rperp_l = np.empty((n_pts, 3), dtype=np.float32)
    out_k0_l = np.empty((n_pts, 3), dtype=np.float32)
    out_ksym_l = np.empty((n_pts, 3), dtype=np.float32)
    out_gw_l = np.empty((n_pts, 3), dtype=np.float32)
    out_gw_n = np.empty((n_pts,), dtype=np.float32)
    out_eta = np.empty((n_pts,), dtype=np.float32)
    out_R0 = np.empty((n_pts,), dtype=np.float32)
    out_sT = np.empty((n_pts, 3, 3), dtype=np.float64)

    with torch.no_grad():
        pts_c_g = torch.as_tensor(pts - c_mid, dtype=torch.float64, device=dev)
        c_mid_g = torch.as_tensor(c_mid, dtype=torch.float64, device=dev)
        tans_g = torch.as_tensor(hyd["tangents"], dtype=torch.float64, device=dev)
        n1s_g = torch.as_tensor(hyd["bishop_n1"], dtype=torch.float64, device=dev)
        n2s_g = torch.as_tensor(hyd["bishop_n2"], dtype=torch.float64, device=dev)
        rad_g = torch.clamp(
            torch.as_tensor(hyd["radius_m"], dtype=torch.float64, device=dev), min=1.5e-4
        )
        curv_g = torch.as_tensor(hyd["curv_vec"], dtype=torch.float64, device=dev)
        dr_ds_g = torch.as_tensor(hyd["dr_ds"], dtype=torch.float64, device=dev)
        dist_end_g = torch.as_tensor(hyd["dist_end"], dtype=torch.float64, device=dev)
        xires_g = torch.as_tensor(hyd["xi_res_pt"], dtype=torch.float64, device=dev)
        rp3_g = torch.as_tensor(hyd["r_prev3"], dtype=torch.float64, device=dev)
        rn3_g = torch.as_tensor(hyd["r_next3"], dtype=torch.float64, device=dev)
        kp3_g = torch.as_tensor(hyd["k_prev3"], dtype=torch.float64, device=dev)
        kn3_g = torch.as_tensor(hyd["k_next3"], dtype=torch.float64, device=dev)
        Pu_g = torch.as_tensor(hyd["P_from_u"], dtype=torch.float64, device=dev)
        Pv_g = torch.as_tensor(hyd["P_from_v"], dtype=torch.float64, device=dev)
        wu_g = torch.as_tensor(hyd["w_from_u"], dtype=torch.float64, device=dev)
        wv_g = torch.as_tensor(hyd["w_from_v"], dtype=torch.float64, device=dev)
        du_g = torch.as_tensor(hyd["dean_from_u"], dtype=torch.float64, device=dev)
        dv_g = torch.as_tensor(hyd["dean_from_v"], dtype=torch.float64, device=dev)
        arc_b_g = torch.as_tensor(hyd["arc_len_b"], dtype=torch.float64, device=dev)
        end_deg_b_np = np.maximum(
            hyd["node_deg"][end_nodes[:, 0]], hyd["node_deg"][end_nodes[:, 1]]
        )
        end_deg_b_g = torch.as_tensor(
            (end_deg_b_np >= 3).astype(np.float64), dtype=torch.float64, device=dev
        )

        b_idx_list = [
            torch.as_tensor(np.flatnonzero(pt_b == b), dtype=torch.long, device=dev)
            for b in range(n_b)
        ]

        for s0 in range(0, n_pts, 16384):
            s1 = min(s0 + 16384, n_pts)
            nc = s1 - s0
            qx_c = torch.as_tensor(xyz_m[s0:s1], dtype=torch.float64, device=dev) - c_mid_g
            dw_c = torch.as_tensor(d_wall_m[s0:s1], dtype=torch.float64, device=dev)
            gw_c = torch.as_tensor(g_wall_w[s0:s1], dtype=torch.float64, device=dev)

            dmat = torch.cdist(qx_c, pts_c_g, compute_mode="donot_use_mm_for_euclid_dist")
            d_all = torch.full((nc, n_b), 1.0e6, dtype=torch.float64, device=dev)
            nn_all = torch.zeros((nc, n_b), dtype=torch.long, device=dev)
            for b in range(n_b):
                bi = b_idx_list[b]
                if bi.numel() > 0:
                    db, li = torch.min(dmat[:, bi], dim=1)
                    d_all[:, b] = db
                    nn_all[:, b] = bi[li]

            r_all = rad_g[nn_all]
            tau_all = torch.clamp(d_all - r_all, min=0.0) / torch.clamp(
                r_all, min=1.0e-4
            ) + 0.15 * d_all / torch.clamp(r_all, min=3.0e-4)

            tie_key = tau_all - 1.0e-9 * arc_b_g.unsqueeze(0)
            _, ord_b = torch.topk(tie_key, k=M, dim=1, largest=False, sorted=True)

            nn_m = torch.gather(nn_all, 1, ord_b)
            R_m = torch.gather(r_all, 1, ord_b)
            tau_m = torch.gather(tau_all, 1, ord_b)

            tau_min = tau_m[:, 0:1]
            dtau = torch.clamp(tau_m - tau_min, min=0.0)
            compact = torch.clamp(1.0 - dtau / cutoff_gamma, min=0.0) ** 3
            w_raw = torch.exp(-blend_beta * torch.clamp(tau_m**2 - tau_min**2, 0.0, 30.0)) * compact
            w_raw[:, 0] = torch.clamp(w_raw[:, 0], min=1.0e-12)
            alpha_m = w_raw / torch.sum(w_raw, dim=1, keepdim=True)

            nn0 = nn_m[:, 0]
            F = torch.stack([tans_g[nn0], n1s_g[nn0], n2s_g[nn0]], dim=1)

            t_m = tans_g[nn_m]
            c_m = pts_c_g[nn_m]
            rel_m = qx_c.unsqueeze(1) - c_m
            r_perp_m = rel_m - torch.sum(rel_m * t_m, dim=-1, keepdim=True) * t_m
            r_mag_m = torch.linalg.norm(r_perp_m, dim=-1)
            r_over_R_m = torch.clamp(r_mag_m / R_m, 0.0, 2.0)
            r_perp_hat_m = _clip_vec_norm_torch(r_perp_m / R_m.unsqueeze(-1), 2.0)

            dw_col = dw_c.unsqueeze(1)
            R_eff_m = torch.clamp(r_mag_m + dw_col, min=1.5e-4)
            eta_eff_m = torch.clamp(dw_col / R_eff_m, 0.0, 1.0)
            eta_insc_m = torch.clamp(dw_col / R_m, 0.0, 1.5)
            ellip_m = torch.clamp(torch.log(R_eff_m / R_m), -1.0, 1.0)
            phi2_m = 2.0 * (1.0 - (1.0 - eta_eff_m) ** 2)
            phi3_m = (5.0 / 3.0) * (1.0 - (1.0 - eta_eff_m) ** 3)

            k0_hat_m = _clip_vec_norm_torch(curv_g[nn_m] * R_m.unsqueeze(-1), 2.0)
            k_norm_m = torch.linalg.norm(k0_hat_m, dim=-1)
            rk_dot_m = torch.clamp(torch.sum(r_perp_hat_m * k0_hat_m, dim=-1), -4.0, 4.0)

            log_rp3_m = torch.clamp(torch.log(rp3_g[nn_m] / R_m), -1.5, 1.5)
            log_rn3_m = torch.clamp(torch.log(rn3_g[nn_m] / R_m), -1.5, 1.5)
            log_r_sym_m = 0.5 * (log_rp3_m + log_rn3_m)
            log_r_diff_m = 0.5 * (log_rn3_m - log_rp3_m)

            kp3_m = kp3_g[nn_m] * R_m.unsqueeze(-1)
            kn3_m = kn3_g[nn_m] * R_m.unsqueeze(-1)
            k_sym_m = _clip_vec_norm_torch(0.5 * (kp3_m + kn3_m), 2.0)
            k_diff_m = _clip_vec_norm_torch(0.5 * (kn3_m - kp3_m), 2.0)
            k_sym_norm_m = torch.linalg.norm(k_sym_m, dim=-1)
            k_diff_norm_m = torch.linalg.norm(k_diff_m, dim=-1)
            rk_sym_dot_m = torch.clamp(torch.sum(r_perp_hat_m * k_sym_m, dim=-1), -4.0, 4.0)
            k0_ksym_dot_m = torch.clamp(torch.sum(k0_hat_m * k_sym_m, dim=-1), -4.0, 4.0)
            rk_anti_m = torch.clamp(torch.sum(r_perp_hat_m * k_diff_m, dim=-1), -4.0, 4.0)
            k0_kanti_m = torch.clamp(torch.sum(k0_hat_m * k_diff_m, dim=-1), -4.0, 4.0)

            bif_prox_m = (
                torch.exp(-dist_end_g[nn_m] / torch.clamp(3.0 * R_m, min=3.0e-4))
                * end_deg_b_g[ord_b]
            )
            end_exp2_m = torch.exp(-dist_end_g[nn_m] / torch.clamp(2.0 * R_m, min=2.0e-4))

            prox_all = torch.exp(-tau_all / 2.0)
            prox_sum_all = torch.sum(prox_all, dim=1)
            prox_sq_all = torch.sum(prox_all**2, dim=1)
            seam_entropy = -torch.sum(
                alpha_m * torch.log(torch.clamp(alpha_m, min=1.0e-12)), dim=1
            ) / math.log(max(M, 2))
            seam_purity = torch.sum(alpha_m**2, dim=1)

            def _bl(arr: Tensor) -> Tensor:
                return torch.sum(alpha_m * arr, dim=1)

            R_bar = _bl(R_m)
            eta_bar = _bl(eta_eff_m)
            # 20 static scalars (`_bl(phi2_m)` dropped: strictly `4*eta_bar - 2*_bl(eta_eff_m**2)`)
            sf = torch.stack(
                [
                    _bl(r_over_R_m),  # 0
                    eta_bar,  # 1
                    _bl(eta_eff_m**2),  # 2
                    _bl(eta_insc_m),  # 3
                    _bl(ellip_m),  # 4
                    _bl(phi3_m),  # 5
                    _bl(
                        torch.log(R_m / 1.0e-3)
                    ),  # 6 (replaced by log_Wo in build_dynamic_features)
                    _bl(k_norm_m),  # 7
                    _bl(rk_dot_m),  # 8
                    _bl(log_r_sym_m),  # 9
                    _bl(k_sym_norm_m),  # 10
                    _bl(k_diff_norm_m),  # 11
                    _bl(rk_sym_dot_m),  # 12
                    _bl(k0_ksym_dot_m),  # 13
                    _bl(bif_prox_m),  # 14
                    _bl(end_exp2_m),  # 15
                    prox_sum_all - 1.0,  # 16
                    seam_entropy,  # 17
                    prox_sq_all - 1.0,  # 18
                    1.0 - seam_purity,  # 19
                ],
                dim=1,
            )

            # 4 branch-orientation-odd scalars (zero chiral slot dropped)
            odd_sf = torch.stack(
                [
                    torch.clamp(dr_ds_g[nn_m], -1.0, 1.0),
                    log_r_diff_m,
                    rk_anti_m,
                    k0_kanti_m,
                ],
                dim=2,
            )

            r_perp_w = torch.sum(alpha_m.unsqueeze(-1) * r_perp_hat_m, dim=1)
            k0_w = torch.sum(alpha_m.unsqueeze(-1) * k0_hat_m, dim=1)
            ksym_w = torch.sum(alpha_m.unsqueeze(-1) * k_sym_m, dim=1)

            r_perp_l = torch.einsum("nab,nb->na", F, r_perp_w)
            k0_l = torch.einsum("nab,nb->na", F, k0_w)
            ksym_l = torch.einsum("nab,nb->na", F, ksym_w)
            gw_l = torch.einsum("nab,nb->na", F, gw_c)
            gw_n = torch.linalg.norm(gw_l, dim=1)

            out_frame[s0:s1] = F.float().cpu().numpy()
            out_sf[s0:s1] = sf.float().cpu().numpy()
            out_alpha[s0:s1] = alpha_m.float().cpu().numpy()
            out_bm[s0:s1] = ord_b.cpu().numpy()
            out_xires[s0:s1] = xires_g[nn_m].float().cpu().numpy()
            out_Am[s0:s1] = (math.pi * (R_m**2)).float().cpu().numpy()
            out_Rm[s0:s1] = R_m.float().cpu().numpy()
            out_phi2m[s0:s1] = phi2_m.float().cpu().numpy()
            out_proxm[s0:s1] = torch.exp(-tau_m / 2.0).float().cpu().numpy()
            out_knormm[s0:s1] = k_norm_m.float().cpu().numpy()
            out_oddsf[s0:s1] = odd_sf.float().cpu().numpy()
            out_tm_w[s0:s1] = t_m.float().cpu().numpy()
            out_tm_l[s0:s1] = torch.einsum("nab,nmb->nma", F, t_m).float().cpu().numpy()
            out_kdiffm_l[s0:s1] = torch.einsum("nab,nmb->nma", F, k_diff_m).float().cpu().numpy()
            out_FPu[s0:s1] = torch.einsum("nab,nmbc->nmac", F, Pu_g[nn_m]).float().cpu().numpy()
            out_FPv[s0:s1] = torch.einsum("nab,nmbc->nmac", F, Pv_g[nn_m]).float().cpu().numpy()
            out_wu[s0:s1] = wu_g[nn_m].float().cpu().numpy()
            out_wv[s0:s1] = wv_g[nn_m].float().cpu().numpy()
            out_du_l[s0:s1] = torch.einsum("nab,nmb->nma", F, du_g[nn_m]).float().cpu().numpy()
            out_dv_l[s0:s1] = torch.einsum("nab,nmb->nma", F, dv_g[nn_m]).float().cpu().numpy()
            out_rperp_l[s0:s1] = r_perp_l.float().cpu().numpy()
            out_k0_l[s0:s1] = k0_l.float().cpu().numpy()
            out_ksym_l[s0:s1] = ksym_l.float().cpu().numpy()
            out_gw_l[s0:s1] = gw_l.float().cpu().numpy()
            out_gw_n[s0:s1] = gw_n.float().cpu().numpy()
            out_eta[s0:s1] = eta_bar.float().cpu().numpy()
            out_R0[s0:s1] = R_bar.float().cpu().numpy()
            out_sT[s0:s1] = torch.einsum("nm,nma,nmb->nab", alpha_m, t_m, t_m).cpu().numpy()

    return {
        "frame": out_frame,
        "static_feats": out_sf,
        "alpha_m": out_alpha,
        "b_m": out_bm,
        "u_m": end_nodes[out_bm, 0].astype(np.int64),
        "v_m": end_nodes[out_bm, 1].astype(np.int64),
        "xi_res_m": out_xires,
        "A_m": out_Am,
        "R_m": out_Rm,
        "phi2_m": out_phi2m,
        "prox_m": out_proxm,
        "k_norm_m": out_knormm,
        "odd_static_m": out_oddsf,
        "t_m_world": out_tm_w,
        "t_m_loc": out_tm_l,
        "k_diff_m_loc": out_kdiffm_l,
        "F_P_u_m": out_FPu,
        "F_P_v_m": out_FPv,
        "w_from_u_m": out_wu,
        "w_from_v_m": out_wv,
        "dean_u_m_loc": out_du_l,
        "dean_v_m_loc": out_dv_l,
        "r_perp_loc": out_rperp_l,
        "k0_loc": out_k0_l,
        "k_sym_loc": out_ksym_l,
        "g_wall_loc": out_gw_l,
        "g_wall_norm": out_gw_n,
        "end_nodes_b": end_nodes,
        "t_out_u_b": hyd["t_out_u"].astype(np.float32),
        "t_out_v_b": hyd["t_out_v"].astype(np.float32),
        "n_graph_nodes": int(hyd["n_nodes"]),
        "eta_eff": out_eta,
        "R0": out_R0,
        "b0": out_bm[:, 0].astype(np.int64),
        "struct_T": out_sT,
        "omega_rad_s": float(omega_rad_s),
    }


def _sample_wall_core(
    pool_idx: np.ndarray,
    eta_proxy: np.ndarray,
    n_want: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n_want <= 0 or len(pool_idx) == 0:
        return np.empty(0, dtype=np.int64)
    if len(pool_idx) <= n_want:
        return pool_idx.copy()
    near = pool_idx[eta_proxy[pool_idx] < 0.35]
    core = pool_idx[eta_proxy[pool_idx] >= 0.35]
    n_near = min(len(near), n_want // 2)
    n_core = min(len(core), n_want - n_near)
    if n_near + n_core < n_want:
        rem_need = n_want - (n_near + n_core)
        if len(near) - n_near >= rem_need:
            n_near += rem_need
        else:
            n_core = min(len(core), n_core + rem_need)
    out = []
    if n_near > 0:
        out.append(rng.choice(near, size=n_near, replace=False))
    if n_core > 0:
        out.append(rng.choice(core, size=n_core, replace=False))
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def _sample_wall_core_ratio(
    pool_idx: np.ndarray,
    eta_proxy: np.ndarray,
    n_want: int,
    rng: np.random.Generator,
    core_frac: float = 0.52,
    eta_split: float = 0.33,
) -> np.ndarray:
    if n_want <= 0 or len(pool_idx) == 0:
        return np.empty(0, dtype=np.int64)
    if len(pool_idx) <= n_want:
        return pool_idx.copy()
    near = pool_idx[eta_proxy[pool_idx] < eta_split]
    core = pool_idx[eta_proxy[pool_idx] >= eta_split]
    n_core = min(len(core), int(round(n_want * core_frac)))
    n_near = min(len(near), n_want - n_core)
    if n_near + n_core < n_want:
        rem_need = n_want - (n_near + n_core)
        if len(core) - n_core >= rem_need:
            n_core += rem_need
        else:
            n_near = min(len(near), n_near + rem_need)
    out = []
    if n_near > 0:
        out.append(rng.choice(near, size=n_near, replace=False))
    if n_core > 0:
        out.append(rng.choice(core, size=n_core, replace=False))
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def build_anchor_graph(
    hyd: dict[str, Any],
    all_xyz_m: np.ndarray,
    all_dw_m: np.ndarray,
    anatomical_mask: np.ndarray,
    *,
    seed: int,
    n_anchors: int = 4096,
    k_neighbors: int = 16,
    ref_tree: cKDTree | None = None,
    omega_rad_s: float = 2.0 * math.pi / 0.80,
    bif_frac: float = 0.42,
    siphon_frac: float = 0.28,
    mid_frac: float = 0.20,
    max_radius_mult: float = 6.0,
    blend_beta: float = 6.0,
    cutoff_gamma: float = 0.40,
) -> dict[str, Any]:
    """Build 4,096 stratified siphon/bifurcation-core anchors directly on original coordinates.

    All stratum masks (`bif_prox`, `kappa*R0 >= 0.13`, `bend_exposure >= 0.18`) are strictly
    O(3)-invariant under rotations, reflections, and branch orientation flips.
    """
    n_total = len(all_xyz_m)
    rng = np.random.default_rng(seed)
    c_mid = np.mean(hyd["points_m"], axis=0, keepdims=True)
    cl_tree = cKDTree(hyd["points_m"] - c_mid)
    rad_cl = np.maximum(hyd["radius_m"], 1.5e-4)
    curv_cl = np.linalg.norm(hyd["curv_vec"], axis=1)
    bend_exp_cl = hyd["bend_exposure"]
    if n_total <= n_anchors:
        sel_anc_ids = np.arange(n_total, dtype=np.int64)
    else:
        _, nn_cl = cl_tree.query(all_xyz_m - c_mid, k=1, workers=KD_WORKERS)
        r0_all = rad_cl[nn_cl]
        eta_proxy = np.clip(all_dw_m / r0_all, 0.0, 1.0)
        b0_all = hyd["pt_branch"][nn_cl]
        end_nodes = hyd["end_nodes"]
        deg = hyd["node_deg"]
        end_deg = np.maximum(deg[end_nodes[b0_all, 0]], deg[end_nodes[b0_all, 1]])
        bif_prox = np.exp(-hyd["dist_end"][nn_cl] / np.maximum(3.0 * r0_all, 3.0e-4)) * (
            end_deg >= 3
        ).astype(np.float64)
        kr_all = curv_cl[nn_cl] * r0_all
        bend_exp_all = bend_exp_cl[nn_cl]
        is_siphon_bend = (kr_all >= 0.13) | (bend_exp_all >= 0.18)
        anat = anatomical_mask.astype(bool)
        bif_pool = np.flatnonzero(anat & (bif_prox > 0.30))
        siph_pool = np.flatnonzero(anat & (bif_prox <= 0.30) & is_siphon_bend)
        mid_pool = np.flatnonzero(anat & (bif_prox <= 0.30) & (~is_siphon_bend))
        ext_pool = np.flatnonzero(~anat)
        n_bif = int(round(n_anchors * bif_frac))
        n_siph = int(round(n_anchors * siphon_frac))
        n_mid = int(round(n_anchors * mid_frac))
        n_ext = max(0, n_anchors - n_bif - n_siph - n_mid)
        sel_parts = [
            _sample_wall_core_ratio(
                bif_pool, eta_proxy, n_bif, rng, core_frac=0.52, eta_split=0.33
            ),
            _sample_wall_core_ratio(
                siph_pool, eta_proxy, n_siph, rng, core_frac=0.56, eta_split=0.33
            ),
            _sample_wall_core_ratio(
                mid_pool, eta_proxy, n_mid, rng, core_frac=0.50, eta_split=0.33
            ),
            _sample_wall_core(ext_pool, eta_proxy, n_ext, rng),
        ]
        sel = (
            np.concatenate([p for p in sel_parts if len(p) > 0])
            if any(len(p) > 0 for p in sel_parts)
            else np.empty(0, dtype=np.int64)
        )
        if len(sel) < n_anchors:
            rem_anat = np.setdiff1d(np.flatnonzero(anat), sel, assume_unique=False)
            if len(rem_anat) > 0:
                add_a = _sample_wall_core_ratio(
                    rem_anat, eta_proxy, n_anchors - len(sel), rng, core_frac=0.54, eta_split=0.33
                )
                sel = np.concatenate([sel, add_a])
        if len(sel) < n_anchors:
            rem_all = np.setdiff1d(np.arange(n_total, dtype=np.int64), sel, assume_unique=False)
            if len(rem_all) > 0:
                sel = np.concatenate(
                    [sel, _sample_wall_core(rem_all, eta_proxy, n_anchors - len(sel), rng)]
                )
        sel_anc_ids = np.sort(sel[:n_anchors])
    anc_xyz = all_xyz_m[sel_anc_ids].astype(np.float64)
    anc_dw = all_dw_m[sel_anc_ids].astype(np.float64)
    anc_geom = precompute_point_geom(
        hyd,
        anc_xyz,
        anc_dw,
        ref_xyz_m=all_xyz_m,
        ref_dw_m=all_dw_m,
        ref_tree=ref_tree,
        blend_beta=blend_beta,
        cutoff_gamma=cutoff_gamma,
        omega_rad_s=omega_rad_s,
    )

    n_a = len(anc_xyz)
    k_eff = min(k_neighbors, max(1, n_a - 1))
    anc_b0 = anc_geom["b0"]
    R0 = anc_geom["R0"].astype(np.float64)
    b_adj_1 = hyd["branch_adj"].astype(bool)

    a_mid = np.mean(anc_xyz, axis=0, keepdims=True)
    tree = cKDTree(anc_xyz - a_mid)
    if k_eff > 8 and n_a >= 256:
        k_loc = 8
        k_ms = k_eff - k_loc
        k_cand = min(max(384, int(round(384 * n_a / 4096.0))), n_a - 1)
        cand_d, cand_i = tree.query(anc_xyz - a_mid, k=k_cand + 1, workers=KD_WORKERS)
        cand_d = cand_d[:, 1:]
        cand_i = cand_i[:, 1:]
        valid_topo = b_adj_1[anc_b0[:, None], anc_b0[cand_i]]
        r_mult_targets = np.geomspace(1.0, max_radius_mult, num=k_ms)

        nbrs = np.empty((n_a, k_eff), dtype=np.int64)
        dists = np.empty((n_a, k_eff), dtype=np.float64)
        for i in range(n_a):
            ci_row = cand_i[i]
            cd_row = cand_d[i]
            v_pos = np.flatnonzero(valid_topo[i])
            if len(v_pos) >= k_eff:
                sel_pos = list(v_pos[:k_loc])
                used = set(sel_pos)
                vd = cd_row[v_pos]
                r_i = max(float(R0[i]), 1.5e-4)
                for dt_val in r_i * r_mult_targets:
                    for o in np.argsort(np.abs(vd - dt_val)):
                        p = int(v_pos[int(o)])
                        if p not in used:
                            sel_pos.append(p)
                            used.add(p)
                            break
                sel_arr = np.array(sel_pos[:k_eff], dtype=np.int64)
                nbrs[i] = ci_row[sel_arr]
                dists[i] = cd_row[sel_arr]
            else:
                nbrs[i] = ci_row[:k_eff]
                dists[i] = cd_row[:k_eff]
    else:
        dists, nbrs = tree.query(anc_xyz - a_mid, k=k_eff + 1, workers=KD_WORKERS)
        nbrs = nbrs[:, 1:]
        dists = dists[:, 1:]

    dst = np.repeat(np.arange(n_a, dtype=np.int64), k_eff)
    src = nbrs.reshape(-1).astype(np.int64)
    edge_index = np.stack([src, dst], axis=0)

    F = anc_geom["frame"].astype(np.float64)
    eta = anc_geom["eta_eff"].astype(np.float64)
    b_m = anc_geom["b_m"]
    al_m = anc_geom["alpha_m"].astype(np.float64)
    sT = anc_geom["struct_T"]

    dx_world = anc_xyz[src] - anc_xyz[dst]
    dx_loc = np.einsum("ecd,ed->ec", F[dst], dx_world) / np.maximum(R0[dst, None], 1.5e-4)
    dx_loc_clipped = _clip_vec_norm(dx_loc, 12.0)
    dist_over_r = np.log1p(np.clip(dists.reshape(-1) / np.maximum(R0[dst], 1.5e-4), 0.0, 20.0))
    d_eta = (eta[src] - eta[dst]).astype(np.float64)
    branch_aff = _compute_smooth_branch_affinity(b_m[dst], al_m[dst], b_m[src], al_m[src])
    aff_1hop = _compute_smooth_1hop_branch_affinity(
        b_m[dst], al_m[dst], b_m[src], al_m[src], b_adj_1
    )
    log_r_ratio = np.clip(
        np.log(np.maximum(R0[src], 1.5e-4) / np.maximum(R0[dst], 1.5e-4)), -1.5, 1.5
    )
    struct_align = np.sqrt(np.clip(np.einsum("eab,eab->e", sT[dst], sT[src]), 0.0, 1.0))
    rel_rot = np.einsum("eab,ecb->eac", F[dst], F[src]).astype(np.float32)

    edge_attr = np.stack(
        [dist_over_r, d_eta, branch_aff, aff_1hop, log_r_ratio, struct_align], axis=1
    ).astype(np.float32)
    return {
        "anc_ids": sel_anc_ids,
        "anc_seed": seed,
        "anc_xyz_m": anc_xyz,
        "anc_dw_m": anc_dw,
        "anc_geom": anc_geom,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_rel_rot": rel_rot,
        "edge_dx_loc": dx_loc_clipped.astype(np.float32),
    }


def build_query_map(
    anc_graph: dict[str, Any],
    hyd: dict[str, Any],
    q_xyz_m: np.ndarray,
    q_geom: dict[str, Any],
    k_q: int = 12,
) -> dict[str, Any]:
    """Map native queries to their nearest anchors and compute relative frame features."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    anc_xyz = anc_graph["anc_xyz_m"]
    ag = anc_graph["anc_geom"]
    a_mid = np.mean(anc_xyz, axis=0, keepdims=True)
    n_q = len(q_xyz_m)
    k_eff = min(k_q, len(anc_xyz))

    out_anc_idx = np.empty((n_q, k_eff), dtype=np.int64)
    out_ea = np.empty((n_q, k_eff, 6), dtype=np.float32)
    out_dx = np.empty((n_q, k_eff, 3), dtype=np.float32)
    out_rot = np.empty((n_q, k_eff, 3, 3), dtype=np.float32)
    out_wp = np.empty((n_q, k_eff), dtype=np.float32)

    with torch.no_grad():
        a_mid_g = torch.as_tensor(a_mid, dtype=torch.float64, device=dev)
        anc_x_g = torch.as_tensor(anc_xyz - a_mid, dtype=torch.float64, device=dev)
        anc_F_g = torch.as_tensor(ag["frame"], dtype=torch.float64, device=dev)
        anc_R0_g = torch.clamp(
            torch.as_tensor(ag["R0"], dtype=torch.float64, device=dev), min=1.5e-4
        )
        anc_eta_g = torch.as_tensor(ag["eta_eff"], dtype=torch.float64, device=dev)
        anc_bm_g = torch.as_tensor(ag["b_m"], dtype=torch.long, device=dev)
        anc_alm_g = torch.as_tensor(ag["alpha_m"], dtype=torch.float64, device=dev)
        anc_sT_g = torch.as_tensor(ag["struct_T"], dtype=torch.float64, device=dev)
        b_adj_g = torch.as_tensor(hyd["branch_adj"].astype(bool), dtype=torch.float64, device=dev)

        m0 = (k_eff - 1) // 2
        m1 = k_eff // 2

        for s0 in range(0, n_q, 16384):
            s1 = min(s0 + 16384, n_q)
            qx_g = torch.as_tensor(q_xyz_m[s0:s1], dtype=torch.float64, device=dev) - a_mid_g
            q_F_g = torch.as_tensor(q_geom["frame"][s0:s1], dtype=torch.float64, device=dev)
            q_R0_g = torch.clamp(
                torch.as_tensor(q_geom["R0"][s0:s1], dtype=torch.float64, device=dev), min=1.5e-4
            )
            q_eta_g = torch.as_tensor(q_geom["eta_eff"][s0:s1], dtype=torch.float64, device=dev)
            q_bm_g = torch.as_tensor(q_geom["b_m"][s0:s1], dtype=torch.long, device=dev)
            q_alm_g = torch.as_tensor(q_geom["alpha_m"][s0:s1], dtype=torch.float64, device=dev)
            q_sT_g = torch.as_tensor(q_geom["struct_T"][s0:s1], dtype=torch.float64, device=dev)

            dmat = torch.cdist(qx_g, anc_x_g, compute_mode="donot_use_mm_for_euclid_dist")
            dists_c, nbrs_c = torch.topk(dmat, k=k_eff, dim=1, largest=False, sorted=True)

            dx_w = anc_x_g[nbrs_c] - qx_g.unsqueeze(1)
            dx_l = torch.einsum("ncd,nkd->nkc", q_F_g, dx_w) / q_R0_g[:, None, None]
            dx_l_clip = _clip_vec_norm_torch(dx_l, 12.0)
            dist_over_r = torch.log1p(torch.clamp(dists_c / q_R0_g.unsqueeze(1), 0.0, 20.0))
            d_eta = anc_eta_g[nbrs_c] - q_eta_g.unsqueeze(1)

            abm = anc_bm_g[nbrs_c]
            aalm = anc_alm_g[nbrs_c]
            match0 = (q_bm_g[:, None, :, None] == abm[:, :, None, :]).to(torch.float64)
            branch_aff = torch.sum(
                q_alm_g[:, None, :, None] * aalm[:, :, None, :] * match0, dim=(-2, -1)
            )
            adj1 = b_adj_g[q_bm_g[:, None, :, None], abm[:, :, None, :]]
            aff_1hop = torch.sum(
                q_alm_g[:, None, :, None] * aalm[:, :, None, :] * adj1, dim=(-2, -1)
            )

            log_rr = torch.clamp(torch.log(anc_R0_g[nbrs_c] / q_R0_g.unsqueeze(1)), -1.5, 1.5)
            st_al = torch.sqrt(
                torch.clamp(torch.einsum("nab,nkab->nk", q_sT_g, anc_sT_g[nbrs_c]), 0.0, 1.0)
            )
            rel_r = torch.einsum("nab,nkcb->nkac", q_F_g, anc_F_g[nbrs_c])

            d_cut = torch.clamp(dists_c[:, -1:], min=1.0e-6)
            taper = torch.clamp(1.0 - dists_c / d_cut, min=0.0) ** 3
            taper[:, 0] = torch.clamp(taper[:, 0], min=1.0e-4)
            med_d = 0.5 * (dists_c[:, m0 : m0 + 1] + dists_c[:, m1 : m1 + 1])
            h_bw = torch.maximum(2.2 * q_R0_g.unsqueeze(1), med_d + 1.0e-4)
            w_raw = taper * torch.exp(-1.2 * (dists_c / h_bw) ** 2) * (0.02 + 0.98 * aff_1hop)
            w_pr = w_raw / torch.clamp(torch.sum(w_raw, dim=1, keepdim=True), min=1.0e-12)

            ea_c = torch.stack([dist_over_r, d_eta, branch_aff, aff_1hop, log_rr, st_al], dim=2)
            out_anc_idx[s0:s1] = nbrs_c.cpu().numpy()
            out_ea[s0:s1] = ea_c.float().cpu().numpy()
            out_dx[s0:s1] = dx_l_clip.float().cpu().numpy()
            out_rot[s0:s1] = rel_r.float().cpu().numpy()
            out_wp[s0:s1] = w_pr.float().cpu().numpy()

    out = dict(q_geom)
    out["q_anc_idx"] = out_anc_idx
    out["q_edge_attr"] = out_ea
    out["q_dx_loc"] = out_dx
    out["q_rel_rot"] = out_rot
    out["q_w_prior"] = out_wp
    return out
