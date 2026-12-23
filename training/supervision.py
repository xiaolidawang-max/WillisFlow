"""CPU training targets. Input velocity is [40, all mesh cells, 3] in m/s."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from data.windows import tl


def _basis(d, velocity):
    if velocity.shape != (40, len(d.xyz), 3) or d.B.shape != (40, 12):
        raise ValueError("Expected 40 full-mesh velocity frames and a [40,12] basis")
    return d.B.detach().cpu().float()


def native_labels(d, velocity, ids):
    """Project a sampled set of anatomical cells, preserving order and repeats."""
    B = _basis(d, velocity)
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not ids.size
        or ids.min() < 0
        or ids.max() >= len(d.xyz)
        or not d.mesh["anat_cell"][ids].all()
    ):
        raise ValueError("Expected absolute anatomical cell indices")
    y = torch.from_numpy(np.ascontiguousarray(velocity[:, ids], dtype=np.float32))
    coeff = torch.einsum("tk,tnd->nkd", B / 40.0, y).contiguous()
    total = y.square().sum(-1).mean(0)
    residual = y - torch.einsum("tk,nkd->tnd", B, coeff)
    tail = residual.square().sum(-1).mean(0)
    if not total.mean() > 0 or not torch.allclose(
        tail, total - coeff.square().sum((1, 2)), atol=5e-6, rtol=1e-4
    ):
        raise ValueError("Invalid velocity or temporal projection")
    return dict(coeff=coeff, energy=total.mean().reshape(1), tail=tail)


def _project(d, velocity):
    # Read a memmap sequentially in eight-frame groups. Only the first
    # three coefficients supervise the local grid.
    op = np.ascontiguousarray(_basis(d, velocity).numpy().T / 40.0)
    out = np.zeros((len(d.ids), 3, 3), dtype="f4")
    block = np.empty((8, len(d.ids), 3), dtype="f4")
    for t in range(0, 40, 8):
        for k in range(8):
            block[k] = velocity[t + k, d.ids]
        if not np.isfinite(block).all():
            raise ValueError("Non-finite anatomical velocity")
        for i in range(0, len(d.ids), 32768):
            sl = slice(i, i + 32768)
            y = np.ascontiguousarray(block[:, sl]).reshape(8, -1)
            part = op[:, t : t + 8] @ y
            out[sl] += part[:3].reshape(3, -1, 3).transpose(1, 0, 2)
    return out


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _normal(d, i):
    n = np.asarray(d.grad[i], dtype="f8")
    return n / np.maximum(1.0, np.linalg.norm(n, axis=-1, keepdims=True))


def _stencil(d, tree, size, p, z, first, n0):
    # Exclude neighbours across a wall. Prefer cells at a similar wall depth.
    dist, ix = tree.query(p, k=8, workers=2)
    j = d.ids[ix]
    h0 = size[first]
    h = 0.5 * (size[j] + h0[:, None])
    dx = d.xyz[j] - p[:, None]
    link = d.xyz[j] - d.xyz[first, None]
    n = _normal(d, j)
    dw = d.wall
    dz = dw[j] - z[:, None]
    ok = (dist <= 2.45 * h) & (dw[j] - _dot(n, dx) >= -0.08 * h)
    ok &= (dw[j] - _dot(n, link) >= -0.12 * h) & (
        dw[first, None] + _dot(n0[:, None], link) >= -0.12 * h
    )
    ok &= ~((dw[j] < 1.2 * h) & (dw[first, None] < 1.2 * h) & (_dot(n0[:, None], n) < -0.10))
    near = np.clip(1.0 - z / (2.0 * h0), 0.0, 1.0)
    a = ok / (dist**2 + (0.10 * h) ** 2)
    a /= 1.0 + near[:, None] * (dz / (0.5 * h + 0.25 * z[:, None])) ** 2
    a /= np.maximum(a.sum(1, keepdims=True), 1.0e-30)

    # Correct first moments without extrapolating beyond the cell values.
    rel = dx / h0[:, None, None]
    mu = np.einsum("nk,nki->ni", a, rel)
    f = rel - mu[:, None]
    cov = (f.transpose(0, 2, 1) * a[:, None]) @ f
    correction = np.linalg.solve(cov + 0.008 * np.eye(3), mu[:, :, None])
    a *= np.maximum(0.0, 1.0 - (f @ correction)[:, :, 0])
    a /= np.maximum(a.sum(1, keepdims=True), 1.0e-30)
    exact = dist[:, 0] < 1.0e-7 * h0
    a[exact] = 0.0
    a[exact, 0] = 1.0
    offset = np.linalg.norm(np.einsum("nk,nki->ni", a, rel), axis=1)
    depth = abs((a * dz).sum(1)) / (z + 0.25 * h0)
    confidence = np.clip((ok.sum(1) - 2.0) / 4.0, 0.0, 1.0) * np.clip(
        (1.30 - dist[:, 0] / h0) / 0.60, 0.0, 1.0
    )
    confidence /= (1.0 + (offset / 0.42) ** 2) * (1.0 + near * (depth / 0.42) ** 2)
    confidence[exact] = 1.0
    return ix, a.astype("f4"), confidence.astype("f2")


def grid_labels(d, velocity):
    """Return float16 [windows, slots, 10] confidence and three world xyz modes."""
    if len(d.ids) < 8:
        raise ValueError("Grid supervision needs at least eight anatomical cells")
    coeff = _project(d, velocity)
    tree = cKDTree(d.xyz[d.ids])
    size = np.cbrt(d.mesh["cell_vol_m3"])
    idx = d.grid["idx"].numpy()
    pos, _, nearest = d.local_sites()
    out = np.zeros((len(d.mat) * tl.A, 10), dtype="f2")
    for i in range(0, len(idx), 16384):
        sl = slice(i, i + 16384)
        p, first = pos[sl], nearest[sl]
        n = _normal(d, first)
        # Restore signed wall depth before the input grid's clipping and rounding.
        z = d.wall[first] + _dot(p - d.xyz[first], n)
        use = d.mesh["anat_cell"][first] & (z > 0.0)
        if not use.any():
            continue
        ix, a, weight = _stencil(d, tree, size, p[use], z[use], first[use], n[use])
        keep = weight > 0
        rows = idx[sl][use][keep]
        out[rows, 0] = weight[keep]
        out[rows, 1:] = np.einsum("nk,nktd->ntd", a[keep], coeff[ix[keep]]).reshape(-1, 9)
    if not np.isfinite(out).all() or not out[:, 0].any():
        raise ValueError("Invalid or empty grid supervision")
    return torch.from_numpy(out.reshape(len(d.mat), tl.A, 10))
