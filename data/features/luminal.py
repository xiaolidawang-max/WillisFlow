"""Four scales of Gaussian lumen volume moments at native cell centres."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

SIGMA_MM = (0.38, 0.73, 1.40, 2.70)
WIDTH = 1.5

# S, sigma * grad S, sigma**2 * Hessian S ordered xx, yy, zz, xy, xz, yz.
_COLUMN = {
    (0, 0, 0): 0,
    (1, 0, 0): 1,
    (0, 1, 0): 2,
    (0, 0, 1): 3,
    (2, 0, 0): 4,
    (0, 2, 0): 5,
    (0, 0, 2): 6,
    (1, 1, 0): 7,
    (1, 0, 1): 8,
    (0, 1, 1): 9,
}


def single_scale(x, v, sigma_mm):
    """Scatter cell volumes to the quadrature grid and sample its derivatives."""
    delta = sigma_mm * 1.0e-3 / WIDTH
    pos = (x - x.min(0)) / delta + 2.0
    size = tuple(np.ceil(pos.max(0)).astype(int) + 4)
    if np.prod(size) >= 140_000_000:
        raise ValueError("Lumen quadrature grid too large. Check mesh units and extent.")
    i = pos.astype("i4")
    z = (pos - i).astype("f4")
    ip = np.ravel_multi_index(i.T, size)
    vox = np.zeros(size, "f4")
    flat = vox.ravel()
    value = (v / delta**3).astype("f4")
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = value * (z[:, 0] if a else 1.0 - z[:, 0])
                w *= z[:, 1] if b else 1.0 - z[:, 1]
                w *= z[:, 2] if c else 1.0 - z[:, 2]
                j = (a * size[1] + b) * size[2] + c
                np.add.at(flat, ip + j, w)
    if abs(vox.sum(dtype="f8") / value.sum(dtype="f8") - 1.0) >= 1.0e-5:
        raise ArithmeticError("Cell volume was lost during lumen quadrature")
    pos = np.ascontiguousarray(pos.T)
    del i, z, ip, value, w, flat
    dst = np.empty((10, len(v)), dtype="f4")

    def filt(grid, axis, order):
        return gaussian_filter1d(
            grid, WIDTH, axis=axis, order=order, mode="constant", cval=0.0, truncate=4.0
        )

    for c in range(3):
        tmp = filt(vox, 2, c)
        for b in range(3 - c):
            mid = filt(tmp, 1, b)
            for a in range(3 - b - c):
                g = filt(mid, 0, a)
                idx = _COLUMN[a, b, c]
                map_coordinates(g, pos, order=1, prefilter=False, mode="constant", output=dst[idx])
                dst[idx] *= WIDTH ** (a + b + c)
                del g
            del mid
        del tmp
    return dst.T


def lumen_values(mesh):
    """Return float16 [N,4,10] moments in full native mesh order, including extensions.

    The inputs are cell_xyz_m [N,3] in metres and cell_vol_m3 [N] in m³.
    Gather query and anchor rows by their original zero-based cell indices.
    """
    x = np.asarray(mesh["cell_xyz_m"])
    v = np.asarray(mesh["cell_vol_m3"])
    if v.ndim != 1 or not v.size or x.shape != (len(v), 3):
        raise ValueError("Expected cell centres [N,3] and cell volumes [N]")
    if not np.isfinite(x).all() or not np.isfinite(v).all() or v.min() <= 0.0:
        raise ValueError("Mesh geometry must be finite with positive cell volumes")
    y = np.empty((len(x), len(SIGMA_MM), 10), dtype="f2")
    for j, sigma in enumerate(SIGMA_MM):
        y[:, j] = single_scale(x, v, sigma)
    if not np.isfinite(y).all() or y[:, :, 0].min() < 0.0 or np.max(np.abs(y)) >= 5.0:
        raise ArithmeticError("Invalid lumen moments")
    return y
