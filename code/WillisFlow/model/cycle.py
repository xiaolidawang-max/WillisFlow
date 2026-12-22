"""Directed graph encoding and continuous query decoding into 12 velocity modes.

Each point has 132 scalar features and 36 three-dimensional polar vectors.
The same model layout is used for both frozen upstream checkpoints.
"""

import math

import torch
from torch import nn

NS, NV, K = 132, 36, 12


def vdot(a, b):
    return (a * b).sum(-1)


def norm(a):
    return (vdot(a, a) + 1.0e-5).sqrt()


def vrms(x):
    return x * torch.rsqrt(x.square().sum(-1).mean(-1, keepdim=True) + 1.0e-4).unsqueeze(-1)


def unit(a):
    return a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1.0e-4)


def linv(m, v):
    return m(v.transpose(1, 2)).transpose(1, 2).contiguous()


def mlp(i, j, k, drop=0.0):
    return nn.Sequential(nn.Linear(i, j), nn.SiLU(), nn.Dropout(drop), nn.Linear(j, k))


def flat(d, i):
    return d.index_select(0, i.flatten()).view(len(i), i.shape[1], *d.shape[1:])


class Stem(nn.Module):
    def __init__(self, h, v):
        super().__init__()
        self.ht = mlp(NS + 4 * NV, h, h)
        self.vt = nn.Linear(NV, v, bias=False)

    def forward(self, s, u):
        inv = torch.cat(
            [s, norm(u), vdot(u, u[:, 32:33]), vdot(u, u[:, 2:3]), vdot(u, u[:, 8:9])], -1
        )
        return self.ht(inv), vrms(linv(self.vt, u))


class Transport(nn.Module):
    """Learned edge kernels. Only relative distances and contractions enter scalar weights."""

    def __init__(self, h, v, heads, width, p, query=False):
        super().__init__()
        self.q = query
        self.H = heads
        self.v = v
        assert h % heads == v % heads == 0
        w = 16
        self.sh = nn.LayerNorm(h)
        self.key = nn.Linear(h, w)
        self.val = nn.Linear(h, h)
        self.dst = nn.Linear(h, w)
        self.vl = nn.Linear(v, v, bias=False)
        self.edge = mlp(2 * w + 3 * v + 8, width, heads + 2 * v)
        self.mix = nn.Sequential(
            nn.Linear(h * 2 + 4 * v, 2 * h), nn.SiLU(), nn.Dropout(p), nn.Linear(2 * h, h + 2 * v)
        )
        self.vmix = nn.Linear(v * 2, v, bias=False)
        self.a = nn.Parameter(torch.full((h,), 0.36))
        self.b = nn.Parameter(torch.full((v, 1), 0.4))

    def forward(self, ref, local, edges):
        rh, rv = ref
        h, v = local
        idx, geo, d, prior = edges
        x = self.sh(rh)
        y = self.sh(h) if self.q else x
        vk = vrms(rv)
        vj = flat(vk, idx)
        vi = (vrms(v) if self.q else vk)[:, None]
        a = self.dst(y)[:, None].expand(-1, idx.shape[1], -1)
        feat = torch.cat(
            (a, flat(self.key(x), idx), geo, vdot(vj, d), vdot(vi, d), vdot(vj, vi)), -1
        )
        logits, w, z = self.edge(feat).split([self.H, self.v, self.v], -1)
        att = torch.softmax(logits + prior, dim=1)

        def aggregate(u):
            shape = u.shape
            return (att[..., None] * u.reshape(*att.shape, -1)).sum(1).reshape(shape[0], *shape[2:])

        sm = aggregate(flat(self.val(x), idx))
        vv = flat(linv(self.vl, vk), idx)
        vm = aggregate(vv * (1.0 + torch.tanh(w)).unsqueeze(-1) + torch.tanh(z).unsqueeze(-1) * d)
        inc = torch.cat(
            (y, sm, norm(v), norm(vm), vdot(vi[:, 0], vm), vdot(vi[:, 0], vrms(vm))), -1
        )
        dh, a, b = self.mix(inc).split([h.shape[-1], self.v, self.v], -1)
        msg = torch.cat((vm * (1.0 + a.tanh()).unsqueeze(-1), vi[:, 0] * b.tanh().unsqueeze(-1)), 1)
        return h + dh * self.a, v + linv(self.vmix, msg) * self.b


class Residual(nn.Module):
    def __init__(self, h, p):
        super().__init__()
        self.m = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, 2 * h), nn.SiLU(), nn.Dropout(p), nn.Linear(2 * h, h)
        )
        self.g = nn.Parameter(torch.full((h,), 0.4))

    def forward(self, x):
        return x + self.g * self.m(x)


class CycleNet(nn.Module):
    """Encode the shared anchor graph once, then decode arbitrary-sized query slices."""

    def __init__(self):
        h, v, layers, heads, ew, dec, blocks, drop = 128, 12, 4, 4, 64, 192, 3, 0.09
        omit = (32, 127)
        self.wall = 0.105
        super().__init__()
        self.register_buffer("center", torch.zeros(NS))
        self.register_buffer("scale", torch.ones(NS))
        self.register_buffer("vscale", torch.ones(NV, 1))
        mask = torch.ones(NS)
        mask[list(omit)] = 0.0
        self.register_buffer("keep", mask)
        self.register_buffer(
            "harmonic",
            torch.tensor(
                [0.42, 0.23, 0.105, 0.063, 0.065, 0.055, 0.055, 0.05, 0.045, 0.04, 0.035, 0.032]
            )[:, None],
        )
        self.ah = Stem(h, v)
        self.qh = Stem(h, v)
        self.layers = nn.ModuleList([Transport(h, v, heads, ew, drop) for _ in range(layers)])
        self.cross = Transport(h, v, heads, ew, drop, True)
        self.readout = nn.Sequential(
            nn.Linear(h + 5 * v + NS, dec),
            nn.SiLU(),
            *[Residual(dec, drop) for _ in range(blocks)],
            nn.LayerNorm(dec)
        )
        self.out = nn.Linear(dec, K * (NV + v + 1))
        nn.init.normal_(self.out.weight, 0.0, 0.012 / math.sqrt(dec))
        with torch.no_grad():
            self.out.bias.zero_()
            self.out.bias.view(K, -1)[:, -1].fill_(0.88)
        self.noise = 0.018

    @torch.no_grad()
    def calibrate(self, stats):
        """Use moments of the training patients in this fold only."""
        self.center.copy_(stats["mean"])
        self.scale.copy_(1.0 / stats["std"].clamp_min(0.027))
        self.vscale.copy_(1.0 / stats["rms"].clamp_min(0.055).unsqueeze(-1))

    def features(self, z):
        s = ((z["s"].float() - self.center) * self.scale).clamp(-4.0, 4.0)
        if self.training and self.noise > 0:
            s = s + self.noise * torch.randn_like(s)
        u = z["v"].float() * self.vscale
        u = u * (3.0 / norm(u).clamp_min(3.0)).unsqueeze(-1)
        return s * self.keep, u

    def edges(self, e):
        a = e["ef"].float()
        dx = a[:, :, :3]
        dr = norm(dx)
        geo = torch.cat([a[:, :, 3:9], dr[..., None], (1.0 / (0.3 + dr))[..., None]], -1)
        prior = -0.55 * a[:, :, 3:4] + 1.5 * (a[:, :, 6:7] - 1.0)
        if a.shape[-1] == 10:
            prior = prior + 0.5 * (0.02 + a[:, :, 9:10]).log()
        return e["nei"].long(), geo, unit(dx).unsqueeze(-2), prior

    def encode(self, g):
        e = self.edges(g)
        u = self.ah(*self.features(g))
        for m in self.layers:
            u = m(u, u, e)
        return u

    def decode(self, enc, q, e):
        s, r = self.features(q)
        hh, vv = self.qh(s, r)
        h, v = self.cross(enc, (hh, vv), self.edges(e))
        w = vrms(v)
        aux = torch.cat(
            [
                h,
                s,
                norm(v),
                vdot(w, r[:, 32:33]),
                vdot(w, r[:, 2:3]),
                vdot(w, r[:, 8:9]),
                vdot(w, vv),
            ],
            -1,
        )
        out = self.out(self.readout(aux)).reshape(len(h), K, -1)
        vectors = torch.cat((r, w), 1)
        p = torch.bmm(out[:, :, :-1], vectors) * self.harmonic
        wall = (q["wall"].float().clamp_min(0.0) / self.wall).tanh()
        return q["scale"].float()[:, :, None] * (
            out[:, :, -1:] * q["basisvec"].float() + p * wall[:, :, None]
        )

    def forward(self, g, q, e):
        return self.decode(self.encode(g), q, e)
