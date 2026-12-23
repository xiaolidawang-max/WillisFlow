"""Flow-oriented grids for a vessel graph. No field or model prediction is read.

Locations, radii and query positions are in metres. Local xyz are row vectors.
For a window j, world = loc[j] + r[j] * grid @ mat[j]. The xyz components
of grid are in units of r[j] and its flat index is ((d*H)+h)*W+w.
Pass memberships' coord directly to 5-D grid_sample with align_corners=False.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

D, H, W = 24, 20, 20
A = D * H * W
_PITCH = np.array([0.20, 0.20, 0.32])
_OFFSET = np.array([0.0, 0.0, -0.80])
_SHAPE = np.array([W, H, D])
_HALF = 0.5 * _PITCH * _SHAPE
# Stay inside the interpolation centres, even after a float32 cast.
_SAFE = (0.5 * (_SHAPE - 1) * _PITCH) * (1.0 - 2.0e-6)
grid = np.ascontiguousarray(
    (np.indices((D, H, W)).reshape(3, -1).T[:, ::-1] - 0.5 * (_SHAPE - 1)) * _PITCH + _OFFSET
)
_MAX = 512
_CHUNK = 16384
_K = 8
_WORKERS = 2


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-12)


def _frames(z, x):
    """Rows x, y, z with positive determinant, independent of flow magnitude."""
    z = _unit(z)
    y = np.cross(z, x)
    bad = np.linalg.norm(y, axis=1) < 1.0e-8
    if np.any(bad):
        y[bad] = np.cross(z[bad], np.eye(3)[np.argmin(abs(z[bad]), axis=1)])
    y = _unit(y)
    return np.stack((_unit(np.cross(y, z)), y, z), axis=1)


def _direction(q, p, centre):
    mean = q.mean()
    if mean != 0.0:
        return 1 if mean > 0.0 else -1
    # Zero cycle mean has no preferred direction. Use the strongest phase.
    strongest = q[np.argmax(abs(q))]
    if strongest != 0.0:
        return 1 if strongest > 0.0 else -1
    # Even an entirely stationary vessel is independent of endpoint numbering.
    d = np.linalg.norm(p[[0, -1]] - centre, axis=-1)
    return 1 if (d[0], *p[0]) <= (d[1], *p[-1]) else -1


def _axes(t, start, centre, points):
    """Seed at the physical inflow end and parallel-transport along the curve."""
    seed = centre - start
    seed -= (seed @ t[0]) * t[0]
    if np.linalg.norm(seed) < 1.0e-8:
        d = points - start
        proj = d - np.einsum("ij,j->i", d, t[0])[:, None] * t[0]
        seed = proj[np.argmax(np.linalg.norm(proj, axis=1))]
    x = np.empty_like(t)
    x[0] = _frames(t[:1], seed[None, :])[0, 0]
    for i in range(1, len(t)):
        # The shortest rotation taking a to b maps u orthogonal to a to
        # u - (u.b)(a+b)/(1+a.b). At a cusp retain the previous transverse axis.
        a, b = t[i - 1], t[i]
        den = 1.0 + a @ b
        u = x[i - 1]
        x[i] = u - ((u @ b) / den) * (a + b) if den > 1.0e-8 else u - (u @ b) * b
    return _unit(x)


def _base(h, Q):
    p, r, t, b, s = [
        np.asarray(h[k], dtype=d)
        for k, d in (
            ("points_m", float),
            ("radius_m", float),
            ("tangents", float),
            ("pt_branch", np.int64),
            ("s_frac_pt", float),
        )
    ]
    n = int(h["n_branches"])
    if (
        not 0 < n <= _MAX
        or p.shape != (len(r), 3)
        or t.shape != p.shape
        or b.shape != r.shape
        or s.shape != r.shape
        or Q.shape != (40, n)
        or not all(np.isfinite(x).all() for x in (p, r, t, s, Q))
        or np.any(r <= 0.0)
        or np.any(np.linalg.norm(t, axis=1) < 1.0e-8)
        or np.any((b < 0) | (b >= n))
    ):
        raise ValueError("malformed centreline or Q[40, n_branches]")
    centre = p.mean(0)
    frames = np.empty((len(r), 3, 3))
    curves = []
    for j in range(n):
        ix = np.flatnonzero(b == j)
        if not len(ix):
            raise ValueError("empty branch")
        ix = ix[np.argsort(s[ix], kind="stable")]
        sign = _direction(Q[:, j], p[ix], centre)
        ix = ix[::sign]
        z = _unit(t[ix] * sign)
        x = _axes(z, p[ix[0]], centre, p)
        frames[ix] = _frames(z, x)
        # Dimensionless arclength approximates integral(ds/R). The step size
        # follows the local taper, including narrow communicating segments.
        ds = np.linalg.norm(np.diff(p[ix], axis=0), axis=1)
        u = np.r_[0.0, np.cumsum(ds * 2.0 / (r[ix[:-1]] + r[ix[1:]]))]
        keep = np.r_[True, np.diff(u) > 1.0e-10]
        curves.append((j, ix[keep], u[keep]))
    # Keep at least one centre per branch. Reserve completion space on very
    # long trees. Normal subjects use the nominal spacing of 1.35 radii.
    length = np.array([u[-1] for _, _, u in curves])
    step = 1.35
    budget = max(n, _MAX - 32)
    while True:
        count = np.maximum(1, np.ceil(length / step).astype(int))
        if count.sum() <= budget:
            break
        step *= max(1.01, count.sum() / budget)
    segments = []
    for (j, ix, u), m in zip(curves, count):
        target = (np.arange(m) + 0.5) * (u[-1] / m)
        f = np.interp(target, u, np.arange(len(ix)))
        lo = ix[np.floor(f).astype(int)]
        hi = ix[np.ceil(f).astype(int)]
        w = (f - np.floor(f))[:, None]
        station = ix[np.rint(f).astype(int)]
        loc = p[lo] * (1.0 - w) + p[hi] * w
        radius = np.interp(target, u, r[ix])
        axis = frames[lo] * (1.0 - w[..., None]) + frames[hi] * w[..., None]
        bad = np.linalg.norm(axis[:, 2], axis=1) < 1.0e-6
        axis[bad] = frames[station[bad]]
        mat = _frames(axis[:, 2], axis[:, 0])
        segments.append((loc, radius, mat, b[station], station))
    return [np.concatenate(x) for x in zip(*segments)], frames


def _coords(xyz, tree, loc, r, mat):
    d, ids = tree.query(xyz, k=list(range(1, min(_K, len(loc)) + 1)), workers=_WORKERS)
    delta = xyz[:, None, :] - loc[ids]
    local = np.einsum("nkij,nkj->nki", mat[ids], delta) / r[ids, None]
    inside = (np.abs(local - _OFFSET) / _SAFE).max(2)
    return d, ids, local, inside


def _missing(xyz, layout):
    """Exact nearest-centre certificate, then check the few ambiguous cells."""
    loc, r, mat = layout[:3]
    tree = cKDTree(loc)
    d, j = tree.query(xyz, workers=_WORKERS)
    possible = np.flatnonzero(d > 1.55 * r[j])
    if not len(possible):
        return possible
    blocks = []
    for start in range(0, len(possible), _CHUNK):
        ix = possible[start : start + _CHUNK]
        inside = _coords(xyz[ix], tree, loc, r, mat)[-1]
        blocks.append(ix[inside.min(1) > 0.94])
    return np.concatenate(blocks)


def prepare(hyd, mesh, state):
    """Return NumPy loc[J,3], r[J], mat[J,3,3], branch[J], station[J].

    station is the nearest discrete index along the corresponding branch, not
    necessarily unique. The mask defines the domain for guaranteed coverage.
    Q is signed with respect to the centreline's u-to-v orientation, in m^3/s.
    """
    q = state["Q"]
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    layout, frames = _base(hyd, np.asarray(q, dtype=float))
    mask = np.asarray(mesh["anat_cell"], dtype=bool)
    xyz = np.ascontiguousarray(np.asarray(mesh["cell_xyz_m"])[mask], dtype=float)
    if not len(xyz) or xyz.shape != (mask.sum(), 3) or not np.isfinite(xyz).all():
        raise ValueError("invalid anatomical mesh")
    missing = _missing(xyz, layout)
    if len(missing):
        # Select the deepest uncovered cells first, excluding a guaranteed
        # interior ball around each new centre. No reference velocity is used.
        dw = np.asarray(mesh["cell_dw_m"])[mask][missing].astype(float)
        if not np.isfinite(dw).all():
            raise ValueError("non-finite wall distances")
        pts = xyz[missing]
        station = cKDTree(hyd["points_m"]).query(pts, workers=_WORKERS)[1]
        rad = np.maximum(np.asarray(hyd["radius_m"])[station], 1.15 * dw)
        occupied = np.zeros(len(pts), dtype=bool)
        nearby = cKDTree(pts)
        chosen = []
        for k in np.argsort(-dw, kind="stable"):
            if len(chosen) + len(layout[0]) >= _MAX:
                break
            if not occupied[k]:
                chosen.append(k)
                occupied[nearby.query_ball_point(pts[k], 1.55 * rad[k])] = True
        ix = station[chosen]
        extra = (pts[chosen], rad[chosen], frames[ix], np.asarray(hyd["pt_branch"])[ix], ix)
        layout = [np.concatenate(pair) for pair in zip(layout, extra)]
        # A supplemental centre can displace a valid eighth neighbour. Correct
        # a residual gap by enlarging its nearest grid. Increasing r cannot
        # remove any valid point and does not change the candidate lists.
        residual = _missing(xyz, layout)
        if len(residual):
            d, j = cKDTree(layout[0]).query(xyz[residual], workers=_WORKERS)
            np.maximum.at(layout[1], j, d / 1.55)
    loc, r, mat, b, station = layout
    if (
        len(loc) > _MAX
        or not np.isfinite(r).all()
        or np.any(r <= 0.0)
        or not np.allclose(mat @ mat.transpose(0, 2, 1), np.eye(3), rtol=0.0, atol=1.0e-8)
        or not np.all(np.linalg.det(mat) > 0.999999)
    ):
        raise ValueError("invalid tube frame")
    return dict(loc=loc, r=r, mat=mat, branch=b.astype(np.int64), station=station.astype(np.int64))


def memberships(xyz, layout):
    """Three-window blend. Return ids[N,3], coord[N,3,3] and weight[N,3].

    Coordinates are xyz in grid_sample units. Padded slots have zero weight.
    Reject points outside all candidate grids rather than silently projecting
    off-domain requests onto the closest voxel.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("expected finite query xyz[N,3]")
    loc, r, mat = (np.asarray(layout[k], dtype=float) for k in ("loc", "r", "mat"))
    if not len(loc):
        raise ValueError("no tube windows")
    tree = cKDTree(loc)
    n = len(xyz)
    ids = np.zeros((n, 3), dtype=np.int32)
    coord = np.zeros((n, 3, 3), dtype=np.float32)
    weight = np.zeros((n, 3), dtype=np.float32)
    k = min(3, len(loc))
    for start in range(0, n, _CHUNK):
        sl = slice(start, start + _CHUNK)
        d, it, u, a = _coords(xyz[sl], tree, loc, r, mat)
        # Prefer the centre, suppress distant parallel tubes and taper at the
        # outer grid centres to keep interpolation off zero-padding voxels.
        taper = np.clip((1.0 - a) * 4.0, 0.0, 1.0)
        gap = np.minimum((d - d[:, :1]) / r[it[:, :1]], 3.0)
        cost = 0.6 * (u[:, :, 0] ** 2 + u[:, :, 1] ** 2) + 0.8 * u[:, :, 2] ** 2 + gap**2
        score = np.exp(-cost) * taper
        ii = np.arange(len(it))[:, None]
        jj = np.argsort(-score, axis=1, kind="stable")[:, :k]
        w = score[ii, jj]
        total = w.sum(1, keepdims=True)
        if np.any(total <= 0.0) or not np.isfinite(total).all():
            raise ValueError("query outside usable tube layout")
        ids[sl, :k] = it[ii, jj]
        mapped = (u[ii, jj] - _OFFSET) / _HALF
        coord[sl, :k] = np.where((w > 0.0)[..., None], mapped, 0.0)
        weight[sl, :k] = w / total
    return ids, coord, weight
