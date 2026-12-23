"""Section estimates from the pre-solve lumen mesh.

prepare() performs one CPU geometry pass per subject. No files are accessed.
The only flow input is the mean signed PhysCal branch flow. Batches of
anchors and queries can share the same small table, optionally moved to the
query device in advance. The section integrals are estimates, not exact
intersections of the mesh with planes.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree


NS, NV = 16, 4
SCALARS = (
    "support",
    "log_area_ratio",
    "inverse_area_gain_minus_one",
    "log_eq_radius_mm",
    "ellipticity",
    "offset_length",
    "compactness_deficit",
    "speed_fraction",
    "flow_expansion",
    "abs_expansion",
    "upstream_log_area",
    "downstream_log_area",
    "offset_radial",
    "offset_wall",
    "shape_radial",
    "shape_wall",
)
VECTORS = ("centroid", "shape_times_radial", "shape_times_wall", "mean_speed_difference")
assert (NS, NV) == (len(SCALARS), len(VECTORS))
_U = 0.4  # m/s


def _gate(x, lo, hi):
    t = np.minimum(1.0, np.maximum(0.0, (x - lo) / (hi - lo)))
    return t * t * (3.0 - 2.0 * t)


def _cdf(t):
    # CDF of the quartic axial kernel 15/16 (1 - t^2)^2 on [-1,1].
    t = min(1.0, max(-1.0, t))
    return 0.5 + (15.0 / 16.0) * t * (1.0 + t * t * (-2.0 / 3.0 + t * t / 5.0))


def _group_cells(points, mesh):
    """Each native cell can contribute to one branch only.

    Include the supplied geometric extensions to avoid a false discontinuity
    where the anatomical scoring mask ends. Cells whose closest site is a
    shared branch vertex have ambiguous ownership and are excluded.
    """
    xyz = np.asarray(mesh["cell_xyz_m"], dtype=np.float64)
    vol = np.asarray(mesh["cell_vol_m3"], dtype=np.float64)
    if xyz.shape != (len(vol), 3) or vol.ndim != 1 or not len(vol):
        raise ValueError("expected nonempty cell centres [n,3] and volumes [n]")
    if not (np.isfinite(vol).all() and (vol > 0.0).all()):
        raise ValueError("invalid cell volumes")
    unique, first, count = np.unique(points, axis=0, return_index=True, return_counts=True)
    owner = np.where(count == 1, first, len(points))
    tree = cKDTree(unique)
    rank = np.empty(len(vol), np.int32)
    for start in range(0, len(vol), 262144):
        sl = slice(start, start + 262144)
        rank[sl] = owner[tree.query(xyz[sl], k=1, workers=2)[1]]
    ptr = np.zeros(len(points) + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(rank, minlength=len(points) + 1)[:-1])
    ids = np.argsort(rank, kind="stable")[: ptr[-1]]
    return xyz[ids], vol[ids], ptr


def _measure(hyd, mesh, order):
    """Volume quadrature on a thin slab normal to each local tangent.

    Native volumes times a normalized 1-D kernel have units of area. Direct
    plane-normal integration avoids interpreting a curved tube's partition
    into nearest-point cells as slabs of equal physical thickness.
    """

    def arr(k):
        return np.asarray(hyd[k], dtype=np.float64)[order]

    p, t = arr("points_m"), arr("tangents")
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1.0e-12)
    r = np.maximum(arr("radius_m"), 1.5e-4)
    b = np.asarray(hyd["pt_branch"], dtype=np.int64)[order]
    length = np.asarray(hyd["arc_len_b"], dtype=np.float64)
    ends = np.asarray(hyd["end_nodes"], dtype=np.int64)
    degrees = np.asarray(hyd["node_deg"])[ends]
    s = arr("s_frac_pt") * length[b]
    xyz, vol, ptr = _group_cells(p, mesh)
    # The exact median is invariant to branch reordering and reversal.
    # A floor of two typical cell widths suppresses axial aliasing.
    h_min = max(1.0e-4, 2.3 * np.cbrt(np.median(vol))) if len(vol) else 1.0e-4
    area = np.pi * r * r
    confidence = np.zeros_like(r)
    center = np.zeros_like(p)
    shape = np.zeros((len(r), 3, 3))
    ecc = np.zeros_like(r)
    deficit = np.zeros_like(r)
    pieces = []
    for branch, L in enumerate(length):
        jj = np.flatnonzero(b == branch)
        if not len(jj):
            continue
        if np.any(np.diff(s[jj]) < -1.0e-11):
            raise ValueError("branch arc and resistance coordinates disagree")
        pieces.append(jj)
        if len(jj) < 2:
            continue
        du, dv = degrees[branch]
        h = np.maximum(0.46 * r[jj], h_min)
        reach = np.maximum(1.45 * r[jj], 3.0 * h) + 0.6 * np.max(np.diff(s[jj]))
        first = jj[0] + np.searchsorted(s[jj], s[jj] - reach)
        last = jj[0] + np.searchsorted(s[jj], s[jj] + reach, side="right")
        for i, half, a, z in zip(jj, h, first, last):
            # A unique cross-section is undefined at a junction. Use the
            # degree of the *near* endpoint, including non-terminal splits.
            left, right = s[i], L - s[i]
            width = max(r[i], 1.6 * half)
            reliability = 1.0
            if du > 1:
                reliability *= _gate(left / width, 0.65, 1.75)
            if dv > 1:
                reliability *= _gate(right / width, 0.65, 1.75)
            if reliability <= 0.0 or np.dot(t[i], t[i]) < 0.99:
                continue
            sl = slice(ptr[a], ptr[z])
            d = xyz[sl] - p[i]
            ax = np.einsum("ij,j->i", d, t[i])
            lo = max(-half, -left) if du == 1 else -half
            hi = min(half, right) if dv == 1 else half
            mass = _cdf(hi / half) - _cdf(lo / half)
            if mass < 0.4:
                continue
            rr = np.einsum("ij,ij->i", d, d) - ax * ax
            use = (ax >= lo) & (ax <= hi) & (rr <= (2.35 * r[i]) ** 2)
            if np.count_nonzero(use) < 12:
                continue
            x = ax[use]
            w = vol[sl][use] * (1.0 - (x / half) ** 2) ** 2
            total = w.sum()
            if total <= 0.0:
                continue
            # A one-sided truncated kernel at terminal ports is normalized
            # by the retained mass. Do not extrapolate across a junction.
            A = total * (15.0 / 16.0) / (half * mass)
            w /= total
            radial = (d[use] - x[:, None] * t[i]) / r[i]
            offset = np.einsum("i,ij->j", w, radial)
            radial -= offset
            cov = (radial.T * w) @ radial
            tr = np.trace(cov)
            det2 = 0.5 * (tr * tr - np.sum(cov * cov))
            if tr <= 1.0e-8 or det2 <= 1.0e-10:
                continue
            # For a uniform elliptical disk C has eigenvalues a²/4,b²/4.
            # Occupancy far below one flags separate lobes or a partial slab.
            fill = min(1.0, A / (4.0 * np.pi * r[i] ** 2 * np.sqrt(det2)))
            ratio = A / (np.pi * r[i] ** 2)
            reliability *= mass * _gate(1.0 / np.dot(w, w), 12.0, 70.0)
            reliability *= _gate(fill, 0.66, 0.91)
            reliability *= _gate(ratio, 0.28, 0.65) * (1.0 - _gate(ratio, 2.7, 3.7))
            reliability *= 1.0 - _gate(np.linalg.norm(offset), 0.60, 1.0)
            reliability *= 1.0 - _gate(w[rr[use] > (2.15 * r[i]) ** 2].sum(), 0.008, 0.075)
            if reliability <= 0.0:
                continue
            area[i] = A
            confidence[i] = reliability
            center[i] = offset
            shape[i] = 2.0 * cov / tr - (np.eye(3) - np.outer(t[i], t[i]))
            ecc[i] = np.sqrt(max(0.0, 1.0 - 4.0 * det2 / (tr * tr)))
            deficit[i] = 1.0 - fill
    return area, confidence, center, shape, ecc, deficit, r, t, b, s, pieces


def _changes(area, weight, r, s, pieces, flow_sign):
    """Within-branch local regression and two flank estimates in units of R."""
    slope = np.zeros_like(area)
    minus, plus = np.zeros_like(area), np.zeros_like(area)
    for ii in pieces:
        if len(ii) < 2:
            continue
        ds = (s[ii][None, :] - s[ii][:, None]) / r[ii, None]
        log_area = np.log(area[ii][None, :] / (np.pi * r[ii, None] ** 2))
        kernel = np.exp(-0.5 * (ds / 0.85) ** 2) * weight[ii]
        avg = (kernel * ds).sum(1) / kernel.sum(1).clip(min=1.0e-9)
        dx = ds - avg[:, None]
        slope[ii] = (kernel * dx * log_area).sum(1) / (kernel * dx**2).sum(1).clip(min=0.10)
        for side, result in ((-1.0, minus), (1.0, plus)):
            flank = np.exp(-0.5 * ((ds - side * 2.5) / 0.85) ** 2) * (ds * side > 0.45)
            result[ii] = (
                (flank * weight[ii] * log_area).sum(1)
                / flank.sum(1).clip(min=1.0e-6)
                * flank.max(1)
            )
    avg = 0.5 * (plus + minus)
    delta = 0.5 * (plus - minus) * flow_sign
    return slope.clip(-1.5, 1.5), (avg - delta).clip(-2.0, 2.0), (avg + delta).clip(-2.0, 2.0)


def prepare(hyd, mesh, state):
    """Build one small tensor table, sorted by (branch, resistance fraction).

    All distances are in m, areas in m² and branch flows in m³/s. No wall
    labels, CFD values or anatomical scoring flags participate. area_m2 is
    the unweighted estimate, falling back to pi R² if support is zero.
    order maps each table row to the original hyd centreline point index.
    """
    branch = np.asarray(hyd["pt_branch"], dtype=np.int64)
    xi = np.asarray(hyd["xi_res_pt"], dtype=np.float64)
    order = np.lexsort((np.asarray(hyd["s_frac_pt"]), xi, branch))
    A, c, off, E, ecc, deficit, r, t, b, s, pieces = _measure(hyd, mesh, order)
    Q = torch.as_tensor(state["Q"]).detach().to(device="cpu", dtype=torch.float64).numpy()
    if Q.shape != (40, len(hyd["arc_len_b"])) or not np.isfinite(Q).all():
        raise ValueError("expected finite 40-phase PhysCal Q [40, branches]")
    circ = np.pi * r**2
    mean_q = Q.mean(0)[b]
    u, u0 = mean_q / A, mean_q / circ
    sign = np.tanh(u0 / 0.025)
    slope, upstream, downstream = _changes(A, c, r, s, pieces, sign)
    sc = np.column_stack(
        (
            c,
            c * np.log(A / circ),
            c * (circ / A - 1.0),
            c * np.log(1.0e3 * np.sqrt(A / np.pi)),
            c * ecc,
            c * np.linalg.norm(off, axis=1),
            c * deficit,
            c * np.tanh(abs(u) / _U),
            c * sign * slope,
            c * abs(slope),
            upstream,
            downstream,
        )
    )
    # World-frame polar vectors and a traceless symmetric transverse tensor.
    adj = t * (c * np.tanh((u - u0) / _U))[:, None]
    data = np.column_stack((sc, off * c[:, None], E.reshape(-1, 9) * c[:, None], adj))
    if not np.isfinite(data).all():
        raise ValueError("nonfinite section table")
    # Match geometry.py's float32 xi_res_m instead of treating the pressure
    # fraction as a physical arc fraction. Gaps separate adjacent branches.
    key = 2.0 * b + xi[order].astype(np.float32).astype(np.float64)
    return {
        "data": torch.from_numpy(data.astype(np.float32)),
        "cuts": torch.from_numpy(0.5 * (key[1:] + key[:-1])),
        "area_m2": torch.from_numpy(A.astype(np.float32)),
        "order": torch.from_numpy(order),
    }


def features(q, table):
    """Return [N,16] invariant scalars and [N,4,3] world polar vectors."""
    F = q["frame"].float()
    cuts = table["cuts"].to(device=F.device)
    data = table["data"].to(device=F.device)
    ix = torch.searchsorted(cuts, 2.0 * q["b_m"].double() + q["xi_res_m"].double())
    z = (data[ix] * q["alpha_m"].float().unsqueeze(-1)).sum(1)
    c, E = z[:, 12:15], z[:, 15:24].reshape(-1, 3, 3)
    rw = torch.stack((q["r_perp_loc"], q["g_wall_loc"]), dim=1).float()
    rw = torch.bmm(rw, F)
    rw = rw / rw.norm(dim=-1, keepdim=True).clamp_min(1.5) * 1.5
    er = torch.bmm(rw, E)
    s = torch.cat((z[:, :12], (rw * c[:, None]).sum(-1), (rw * er).sum(-1)), dim=1)
    v = torch.cat((c[:, None], er, z[:, None, 24:27]), dim=1)
    return s, v
