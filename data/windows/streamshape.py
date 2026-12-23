"""Upstream bend and calibre over disjoint bands of centreline arc length.

prepare(hyd, state) uses the offline 40-frame branch fluxes (m^3/s) and the
geometry returned by physics.geometry.build_hydraulics. Reuse its table
for every query chunk and anchor layout of the same person. No clinical labels,
network, fluid integration or update to an input object.

features(q, table) returns [N,20] scalar invariants and [N,4,3] world-space
polar vectors. Each band contributes five adjacent scalars: covered fraction,
log upstream-to-local area ratio, accumulated turning, net deflection magnitude,
and net deflection dotted with the dimensionless radial vector. It contributes
one transported outward bend vector. No orientation-dependent pseudoscalar.
"""

from __future__ import annotations

import numpy as np
import torch

BANDS = (0.0, 1.5, 3.0, 6.0, 10.0)
NV = len(BANDS) - 1
NS = 5 * NV
_SPEED_FLOOR = 0.02  # m/s, damp a stationary collateral without deciding a direction
_CHUNK = 65536


def _integrals(x, f):
    """Antiderivative of the piecewise linear samples of all four channels."""
    dx = np.diff(x)
    slope = np.diff(f, axis=0) / dx[:, None]
    increments = (f[1:] + f[:-1]) * (0.5 * dx)[:, None]
    base = np.vstack((np.zeros((1, f.shape[1])), np.cumsum(increments, axis=0)))

    def at(s):
        j = np.clip(np.searchsorted(x, s, side="right") - 1, 0, len(x) - 2)
        u = (s - x[j])[..., None]
        return base[j] + u * (f[j] + 0.5 * u * slope[j])

    return at


def _branch(x, r, kappa, rot, q):
    """All lengths are in metres. rot[i] carries an end-frame vector to i."""
    # The relative map rot[i] rot[j]^T is independent of which endpoint is
    # named u. Integrate in the common end frame before transport back to i.
    # Flux momentum varies as Q^2/A, so its upstream/local ratio is r_i^2/r_j^2.
    outer = -np.einsum("nji,nj->ni", rot, kappa)
    intensity = np.linalg.norm(outer, axis=1, keepdims=True)
    integ = _integrals(x, np.concatenate((outer, intensity), axis=1) / (r * r)[:, None])
    distance = r[:, None] * np.asarray(BANDS)[None, :]
    nominal = np.diff(distance, axis=1)
    pos = np.mean(np.maximum(q, 0.0) ** 2)
    neg = np.mean(np.minimum(q, 0.0) ** 2)
    denom = pos + neg + (_SPEED_FLOOR * np.pi * r * r) ** 2
    vec = np.zeros((len(r), NV, 3), dtype=np.float64)
    scal = np.zeros_like(vec)
    for sign, power in ((1.0, pos), (-1.0, neg)):
        if power == 0.0:
            continue
        edge = np.clip(x[:, None] - sign * distance, x[0], x[-1])
        ds = np.abs(np.diff(edge, axis=1))
        covered = ds / nominal
        r_mid = np.interp(0.5 * (edge[:, :-1] + edge[:, 1:]), x, r)
        area_log = 2.0 * np.log(r_mid / r[:, None])
        # Both integration directions are positive in path length.
        moment = -sign * np.diff(integ(edge), axis=1) * (r * r)[:, None, None]
        w = (power / denom)[:, None]
        scal[..., 0] += w * covered
        scal[..., 1] += w * covered * (2.0 * np.tanh(0.5 * area_log))
        scal[..., 2] += w * np.log1p(np.maximum(moment[..., 3], 0.0))
        turn = moment[..., :3]
        turn = turn / np.sqrt(1.0 + (turn * turn).sum(-1, keepdims=True))
        vec += w[..., None] * np.einsum("nij,nkj->nki", rot, turn)
    return np.concatenate((scal, vec), axis=-1).reshape(len(r), 6 * NV)


@torch.no_grad()
def prepare(hyd, state):
    """Once per geometry and condition. Return a pair of tensors in a dict.

    The centreline computation is in CPU float64. The compact result is placed
    on state['Q'].device, or on CPU for an ndarray. Move this dict once if q
    will use another device. Only state['Q'] is required.
    """
    Q = state["Q"]
    if torch.is_tensor(Q):
        device = Q.device
        Q = Q.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        device = torch.device("cpu")
        Q = np.asarray(Q, dtype=np.float64)
    n = int(hyd["n_branches"])
    if n < 1 or Q.shape != (40, n) or not np.isfinite(Q).all():
        raise ValueError("Q must be finite and have shape (40,n_branches)")
    branch = np.asarray(hyd["pt_branch"], dtype=np.int64)
    s, r, curv, rot, length = [
        np.asarray(hyd[k], dtype=np.float64)
        for k in ("s_frac_pt", "radius_m", "curv_vec", "P_from_u", "arc_len_b")
    ]
    m = len(branch)
    if (
        s.shape != (m,)
        or r.shape != (m,)
        or curv.shape != (m, 3)
        or rot.shape != (m, 3, 3)
        or length.shape != (n,)
        or not m
        or not all(np.isfinite(a).all() for a in (s, r, curv, rot, length))
        or r.min() <= 0.0
        or length.min() <= 0.0
        or branch.min() < 0
        or branch.max() >= n
        or s.min() < -1.0e-9
        or s.max() > 1.0 + 1.0e-9
    ):
        raise ValueError("invalid discrete centreline")
    data, cuts = [], []
    for b in range(n):
        ix = np.flatnonzero(branch == b)
        if len(ix) == 0:
            raise ValueError("empty branch")
        ix = ix[np.argsort(s[ix], kind="stable")]
        ix = ix[np.r_[True, np.diff(s[ix]) > 1.0e-12]]
        sf = s[ix]
        if b:
            cuts.append(np.array([b - 0.25]))  # gap between branch keys
        if len(ix) == 1:
            data.append(np.zeros((1, 6 * NV)))
            continue
        # The standard query holds the values at a discrete centreline sample.
        # Midpoints in b + s/(2L) map it back there, without a second spatial KNN.
        cuts.append(b + 0.25 * (sf[1:] + sf[:-1]))
        data.append(_branch(sf * length[b], r[ix], curv[ix], rot[ix], Q[:, b]))
    values = np.vstack(data).astype("f4")
    boundaries = (np.concatenate(cuts) if cuts else np.empty(0)).astype("f4")
    if (
        not np.isfinite(values).all()
        or len(boundaries) + 1 != len(values)
        or np.any(np.diff(boundaries) <= 0)
    ):
        raise ArithmeticError("invalid or unresolved centreline stations")
    return dict(
        cuts=torch.from_numpy(boundaries).to(device), values=torch.from_numpy(values).to(device)
    )


def _features(q, sl, cut, data):
    b = q["b_m"][sl]
    a = q["alpha_m"][sl].float()
    # geometry.py uses wu=exp(-s/(5 r_mean)), wv=exp(-(L-s)/(5 r_mean)).
    # Recover the original fractional arclength, not the resistance fraction xi.
    lu = -torch.log(q["w_from_u_m"][sl].float().clamp(1.0e-36, 1.0))
    lv = -torch.log(q["w_from_v_m"][sl].float().clamp(1.0e-36, 1.0))
    key = b.float() + 0.5 * lu / (lu + lv).clamp_min(1.0e-12)
    idx = torch.bucketize(key.contiguous(), cut)
    z = data.index_select(0, idx.reshape(-1)).reshape(*idx.shape, 6 * NV)
    z = (z * a[..., None]).sum(1).reshape(-1, NV, 6)
    v = z[:, :, 3:].contiguous()
    # F has world-to-local rows. Undo the local frame; no cross product here.
    radial = (q["r_perp_loc"][sl].float()[:, :, None] * q["frame"][sl].float()).sum(1)
    radial = radial / torch.linalg.vector_norm(radial, dim=-1, keepdim=True).clamp_min(1.0)
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    dot = (v * radial[:, None, :]).sum(-1, keepdim=True)
    s = torch.cat((z[:, :, :3], norm, dot), dim=-1).reshape(-1, NS)
    return s, v


@torch.no_grad()
def features(q, table):
    """Accept an anchor's anc_geom or the same query tensors as inputs.nodes.

    Use full-precision geometry before the compact fp16 conversion. Outputs are
    float32 on the query device. No input is mutated.
    """
    a = q["alpha_m"]
    if a.ndim != 2 or q["b_m"].shape != a.shape:
        raise ValueError("inconsistent branch assignments")
    n = len(a)
    cut = table["cuts"].to(a.device)
    data = table["values"].to(a.device)
    if not n:
        return data.new_empty((0, NS)), data.new_empty((0, NV, 3))
    if n <= _CHUNK:
        return _features(q, slice(None), cut, data)
    s, v = data.new_empty((n, NS)), data.new_empty((n, NV, 3))
    for start in range(0, n, _CHUNK):
        sl = slice(start, start + _CHUNK)
        s[sl], v[sl] = _features(q, sl, cut, data)
    return s, v
