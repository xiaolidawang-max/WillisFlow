"""D4 parameter sharing for the transverse plane of a vessel-aligned 3D grid."""

from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D, H, W = 24, 20, 20
A = D * H * W


def make_traces():
    maps = []
    Ts = []
    n = H
    i = np.indices((D, n, n)).reshape(3, -1)
    new = np.stack([i[2] - (n - 1.0) / 2, i[1] - (n - 1.0) / 2, i[0]], 1)
    for refl in (1, -1):
        R = np.diag([refl, 1, 1])
        for _ in range(4):
            old = new @ R
            y, x, z = (
                (old[:, 1] + (n - 1.0) / 2).astype("i8"),
                (old[:, 0] + (n - 1.0) / 2).astype("i8"),
                old[:, 2].astype("i8"),
            )
            perm = z * n * n + y * n + x
            assert np.array_equal(np.sort(perm), np.arange(A))
            maps.append(perm)
            Ts.append(R.copy())
            R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ R
    return torch.tensor(np.stack(maps), dtype=torch.long), torch.tensor(
        np.stack(Ts), dtype=torch.float32
    )


DIRECTIONS = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
TRANSFORM = make_traces()[1].numpy().astype("i8")


def representation(n, s, action):
    """Rows of rho(T). s=-1 means groups of four compass directions, else s scalars then triples."""
    if s < 0:
        assert n % 4 == 0
        j = np.argmax(DIRECTIONS @ action @ DIRECTIONS.T, axis=1)
        return (np.arange(0, n, 4)[:, None] + j[None, :]).reshape(-1), np.ones(n, dtype="i8")
    assert 0 <= s <= n and (n - s) % 3 == 0
    idx = np.arange(n)
    sign = np.ones(n, dtype="i8")
    if n > s:
        p = np.argmax(np.abs(action), axis=1)
        q = action[np.arange(3), p]
        idx[s:] = (np.arange(s, n, 3)[:, None] + p[None]).reshape(-1)
        sign[s:] = np.tile(q, (n - s) // 3)
    return idx, sign


@lru_cache(None)
def orbits(nin, nout, k, si, so):
    d = np.arange(nout * k**3 * nin, dtype="i4").reshape(nout, k**3, nin)
    centre = (k - 1) / 2
    node = np.indices((k, k, k)).reshape(3, -1).T[:, ::-1] - centre
    rep = d.copy()
    sg = np.ones_like(d, dtype="i1")
    zero = np.zeros_like(d, dtype=bool)
    for r in TRANSFORM:
        b, y = representation(nout, so, r)
        a, x = representation(nin, si, r)
        mapped = np.rint(node @ r + centre).astype("i8")
        z = mapped[:, 0] + k * mapped[:, 1] + k * k * mapped[:, 2]
        ids = d[b[:, None, None], z[None, :, None], a[None, None, :]]
        sign = (y[:, None, None] * x[None, None, :]).astype("i1")
        smaller = ids < rep
        zero |= (ids == rep) & (sg != sign)
        sg = np.where(smaller, sign, sg)
        rep = np.minimum(ids, rep)
    valid = ~zero
    # Stabilizer sign may be discovered at any representative of the orbit.
    if zero.any():
        good = np.ones(rep.size, dtype=bool)
        good[rep[zero]] = False
        valid = good[rep]
    assert valid.any()
    uni, inv = np.unique(rep[valid], return_inverse=True)
    ids = np.zeros_like(rep, dtype="i4")
    ids[valid] = inv.ravel()
    sign = (sg * valid).astype("f4")
    return torch.from_numpy(ids.ravel()), torch.from_numpy(sign.ravel()), len(uni)


class TiedConv(nn.Module):
    def __init__(self, i, o, k=3, stride=1, si=-1, so=-1):
        super().__init__()
        assert k in (1, 2, 3, 5)
        ix, sg, n = orbits(i, o, k, si, so)
        self.register_buffer("ix", ix, persistent=False)
        self.register_buffer("sign", sg, persistent=False)
        self.i = i
        self.o = o
        self.k = k
        self.stride = stride
        self.w = nn.Parameter(torch.empty(n, 1))
        bound = 1.0 / math.sqrt(i * k**3)
        nn.init.uniform_(self.w, -bound, bound)

    def kernel(self):
        w = torch.index_select(self.w[:, 0], 0, self.ix) * self.sign
        return w.view(self.o, self.k, self.k, self.k, self.i).permute(0, 4, 1, 2, 3)

    def forward(self, x):
        return F.conv3d(x, self.kernel(), stride=self.stride, padding=(self.k - 1) // 2)


class Norm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(4, c, affine=False)
        self.scale = nn.Parameter(torch.ones(c // 4))
        self.bias = nn.Parameter(torch.zeros(c // 4))

    def forward(self, x):
        y = self.n(x)
        s = self.scale.repeat_interleave(4)[None, :, None, None, None]
        a = self.bias.repeat_interleave(4)[None, :, None, None, None]
        return F.silu(y * s + a)


class Update(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.layer = nn.Sequential(Norm(h), TiedConv(h, h), Norm(h), TiedConv(h, h))

    def forward(self, x):
        return x + 0.5 * self.layer(x)


def kernels():
    # Invariant central differences in the normalized lattice, axis order x,y,z.
    # For an unoccupied neighbor we use the zero padded velocity feature.
    k = torch.zeros(4, 1, 3, 3, 3)
    for axis, w in enumerate([1.0, 1.0, 0.20 / 0.32]):
        f = k[axis, 0]
        l = k[3, 0]
        f.select(2 - axis, 0)[1, 1] = -0.5 * w
        f.select(2 - axis, 2)[1, 1] = 0.5 * w
        l.select(2 - axis, 0)[1, 1] = w * w
        l.select(2 - axis, 2)[1, 1] = w * w
        l[1, 1, 1] -= 2.0 * w * w
    return k


def dot(a, b):
    return (a * b).sum(1, keepdim=True)


def mag(a):
    return (dot(a, a) + 1.0e-6).sqrt()


def directional(du, u):
    return du[0] * u[:, 0:1] + du[1] * u[:, 1:2] + du[2] * u[:, 2:3]


def trace(du):
    return du[0][:, 0:1] + du[1][:, 1:2] + du[2][:, 2:3]


def derive(d, k):
    # All velocities in local axes, divided by a learned-velocity window RMS.
    u = d[:, 24:27]
    v = (d[:, 27:30] - 0.40 * u) * 4.0
    a = d[:, 30:33] * 6.0
    diff = d[:, 33:36] * 4.0
    da = d[:, 36:39] * 6.0
    db = d[:, 39:42] * 12.0
    m = d[:, :1]
    rms = d[:, 42:43]
    known = d[:, 6:24]
    b = len(u)
    z = F.conv3d(torch.cat([u, v], 1).reshape(6 * b, 1, D, H, W), k, padding=1)
    dz = z.view(b, 6, 4, D, H, W)
    p = dz[:, :3].unbind(2)
    q = dz[:, 3:].unbind(2)
    acc = directional(p, u)
    change = directional(p, v) + directional(q, u)
    head = torch.cat([dot(p[i], u) for i in range(3)], 1)
    w = torch.cat(
        [
            torch.log(rms / 0.3),
            mag(u),
            dot(u, d[:, 6:9]),
            mag(v),
            mag(diff),
            dot(u, d[:, 18:21]),
            dot(u, d[:, 21:24]),
            4.0 * trace(p),
            4.0 * trace(q),
            torch.sqrt(sum(dot(f, f) for f in p[:3]) + 1.0e-7),
        ],
        1,
    )
    # 16 scalar and 16 vector channels, no handedness-sensitive pseudoscalars.
    vec = torch.cat((known, u, v, a, diff, da, db, 2.0 * acc, 2.0 * change, 2.0 * head, p[3]), 1)
    return (
        torch.cat([d[:, :6], w, vec], 1)
        .clamp(-5.0, 5.0)
        .mul_(m)
        .contiguous(memory_format=torch.channels_last_3d)
    )


NU_M2_S = 0.0035 / 1050.0


def gram(B: torch.Tensor) -> torch.Tensor:
    """Periodic derivative Gram matrix in s^-2, float32 [3,3] on B.device."""
    cols = B[:, :3].float()
    D = (cols.roll(-1, 0) - cols.roll(1, 0)) / 0.04
    # Pointwise products keep the small reduction in FP32 under autocast.
    return (D[:, :, None] * D[:, None, :]).mean(0)


def _magnitude(q):
    # The unselected sqrt branch also needs a finite derivative at zero.
    return torch.where(q > 0.0, q.clamp_min(1.0e-30).sqrt(), 0.0)


def invariants(d: torch.Tensor, filters: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Return float32 [N,4,D,H,W]. No host reads, variable-size indexing or RNG.

    d is [N,43,D,H,W] after frame rotation/reflection. G has shape [N,3,3].
    Recompute from the current normalized modes each time they are updated.
    The occupancy channel is geometric. It is deliberately non-differentiable.
    """
    with torch.autocast(device_type=d.device.type, enabled=False):
        n, _, depth, height, width = d.shape
        f = filters.float()
        # The Laplacian has exactly seven nonzero weights. Outside the window
        # padding contributes zero. Neither labels nor confidence fields enter.
        occupancy = (d[:, :1] > 0.5).float()
        support = F.conv3d(occupancy, (f[3:4] != 0.0).float(), padding=1)
        valid = support > 6.5
        # [window, time mode, spatial component, filter, z, y, x].
        # Coefficients here are raw: no .40 pulse subtraction or 4x / 6x gain.
        u = d[:, 24:33].float()
        z = F.conv3d(u.reshape(9 * n, 1, depth, height, width), f, padding=1)
        z = z.reshape(n, 3, 3, 4, depth, height, width)
        c = torch.stack(
            (
                z[:, :, 2, 1] - z[:, :, 1, 2],
                z[:, :, 0, 2] - z[:, :, 2, 0],
                z[:, :, 1, 0] - z[:, :, 0, 1],
            ),
            dim=2,
        )
        # c_k = h/U curl(u_k). The D4 sign change of axial vectors disappears
        # in all scalar products, including the off-diagonal Gram entries.
        gc = torch.bmm(G.float(), c.flatten(2)).reshape_as(c)
        dt = _magnitude((c * gc).sum((1, 2))).unsqueeze(1)
        steady = _magnitude(c[:, 0].square().sum(1, keepdim=True))
        speed = d[:, 42:43].float().clamp_min(1.0e-6)
        # h=.20*R_window, R=R_window*exp(d3), d4=log(R_window in mm).
        h = 2.0e-4 * d[:, 4:5].float().exp()
        radius_over_h = 5.0 * d[:, 3:4].float().exp()
        # z[mode=0,filter=3] = h²/U times the Laplacian of mean velocity.
        # The denominator floor is 1e-14 (m/s)^2 in physical coordinates.
        a = z[:, 0, :, 3]
        v = u[:, :3]
        v2 = v.square().sum(1, keepdim=True)
        den = torch.maximum(v2, 1.0e-14 / speed.square())
        transverse = a - v * ((a * v).sum(1, keepdim=True) / den)
        visc = _magnitude(transverse.square().sum(1, keepdim=True))
        values = torch.cat(
            (
                dt * (h * radius_over_h.square() / speed),
                visc * (NU_M2_S * radius_over_h / (h * speed)),
                steady * radius_over_h,
            ),
            dim=1,
        )
        return torch.cat((valid.float(), torch.where(valid, values, 0.0)), dim=1)
