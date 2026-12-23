"""Peak-aligned temporal coordinates for a 40-frame cycle."""

import numpy as np
import torch

T = 40
K = 12


def _columns(z, phase):
    yield np.roll(z, -1) - np.roll(z, 1)
    for freq in range(1, T // 2 + 1):
        yield np.cos(freq * phase)
        if freq < T // 2:
            yield np.sin(freq * phase)


def basis(flow, k=K):
    """Return the float64 basis B[40,k], with B.T @ B / 40 = I.

    Supply the total signed flow entering the three inlets in phase order.
    The first columns are one, standardized flow, and its centered periodic
    difference. Peak-aligned Fourier terms complete the independent columns.
    """
    q = np.asarray(flow)
    if q.shape != (T,) or q.dtype.kind not in "fiu":
        raise ValueError("expected a real length-40 inlet flow in phase order")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 1 <= k <= T:
        raise ValueError("k must be an integer in [1, 40]")
    q = np.array(q, dtype=np.float64, copy=True)
    if not np.isfinite(q).all():
        raise ValueError("flow contains non-finite values")
    B = np.empty((T, k), dtype=np.float64)
    B[:, 0] = 1.0
    if k == 1:
        return B
    peak = int(np.argmax(q))
    peak_abs = float(np.max(np.abs(q)))
    if peak_abs == 0.0:
        raise ValueError("constant inlet flow has no standardized pulsatile column")
    z = q / peak_abs
    z -= z.mean()
    z -= z.mean()
    std = np.sqrt(np.mean(z * z))
    if std < 128.0 * np.finfo(float).eps:
        raise ValueError("inlet flow must have a resolvable nonzero standard deviation")
    z /= std
    B[:, 1] = z
    if k == 2:
        return B
    phase = (np.arange(T, dtype=np.int64) - peak) % T * (2.0 * np.pi / T)
    j = 2
    for x in _columns(z, phase):
        # Twice-reorthogonalized Gram-Schmidt. Prefixes are shared across all k.
        x = x.copy()
        size = np.linalg.norm(x)
        if size < 1.0e-12:
            continue
        for _ in range(2):
            x -= B[:, :j] @ (B[:, :j].T @ x / T)
        size2 = np.linalg.norm(x)
        if size2 < 1.0e-9 * size:
            continue
        B[:, j] = x * (np.sqrt(T) / size2)
        j += 1
        if j == k:
            break
    if j != k or not np.allclose(B.T @ B / T, np.eye(k), rtol=0.0, atol=5.0e-12):
        raise ArithmeticError("unstable temporal basis")
    return B


def temporal_data(state):
    """Convert the pre-solve PhysCal state into the CPU graph inputs.

    Preserve the inlet waveform in float64 until after orthogonalization.
    The temporal basis and the four dynamic channels are float32 tensors.
    """
    flux = torch.as_tensor(state["q_tgt9_64"]).detach().cpu().numpy()
    if flux.shape != (T, 9):
        raise ValueError("Expected the signed flows of nine ports at 40 phases")
    B = basis(flux[:, :3].sum(axis=1))
    dynamic = {
        key: torch.as_tensor(state[key]).detach().to(device="cpu", dtype=torch.float32)
        for key in ("Q", "dQdt", "P", "dP_b")
    }
    return torch.tensor(B, dtype=torch.float32), dynamic
