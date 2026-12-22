"""Rotor01 inference. Two tied 3D convolution passes share a vessel graph context.

A window stores six scalar channels, twelve local vectors and an RMS speed.
The output is a residual over the 12 world-coordinate modes of the CycleNet pair.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .cycle import K, Transport, norm, vdot, vrms, linv, unit
from .windows import (
    A,
    D,
    H,
    W,
    Norm,
    TiedConv,
    Update,
    make_traces,
    kernels,
    gram,
    invariants,
    mag,
    derive,
)

GS, GV = 168, 44
SC, CHANNELS = 6, 43


def add_gram(data):
    """Attach the temporal derivative Gram matrix to the CPU window graph in-place."""
    B = data["B"]
    assert B.device.type == "cpu" and B.shape == (40, K)
    G = gram(B)
    assert G.shape == (3, 3) and G.dtype == torch.float32 and torch.isfinite(G).all()
    assert "dgram" not in data["g"]
    data["g"] = dict(data["g"], dgram=G.expand(len(data["mat"]), -1, -1).contiguous())
    return data


class Normalize(nn.Module):
    def __init__(self, s, v):
        super().__init__()
        self.register_buffer("s0", torch.zeros(s))
        self.register_buffer("scale", torch.ones(s))
        self.register_buffer("vscale", torch.ones(v, 1))

    def forward(self, a):
        s = (a["s"].float() - self.s0) * self.scale
        u = a["v"].float() * self.vscale
        return s.clamp(-4.0, 4.0), u * (3.0 / norm(u).clamp_min(3.0)).unsqueeze(-1)


class BranchGraph(nn.Module):
    def __init__(self, h=64, v=8, layers=1):
        super().__init__()
        self.norm = Normalize(GS, GV)
        weight = torch.ones(GS)
        weight[[32, 127] + list(range(116, 126))] = 0.0
        self.register_buffer("mask", weight)
        self.hs = nn.Sequential(nn.Linear(GS + 2 * GV, h), nn.SiLU(), nn.Linear(h, h))
        self.vs = nn.Linear(GV, v, bias=False)
        self.layers = nn.ModuleList([Transport(h, v, 4, 48, 0.12) for _ in range(layers)])
        self.v_out = nn.Linear(v, 4, bias=False)
        self.s_out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 20), nn.Tanh())

    def forward(self, g):
        s, r = self.norm(g)
        x = self.hs(torch.cat((s * self.mask, norm(r), vdot(r, r[:, 32:33])), -1))
        v = vrms(linv(self.vs, r))
        a = g["ef"].float()
        dx = a[:, :, :3]
        dr = norm(dx)
        geo = torch.cat((a[:, :, 3:9], dr[..., None] * 0.25, (1.0 / (0.3 + dr))[..., None]), -1)
        prior = -0.95 * a[:, :, 3:4] + 3.0 * (a[:, :, 6:7] - 1.0)
        edges = g["nei"].long(), geo, unit(dx).unsqueeze(-2), prior
        for layer in self.layers:
            x, v = layer((x, v), (x, v), edges)
        return self.s_out(x), linv(self.v_out, vrms(v)), g["dgram"]


class CoupledBlock(nn.Module):
    """Tied local encoder/decoder with carry between the two residual passes."""

    def __init__(self, w):
        super().__init__()
        assert w % 16 == 0
        self.start = nn.Sequential(TiedConv(64, w, si=16), Update(w))
        self.shrink = nn.Sequential(Norm(w), TiedConv(w, 2 * w, 2, 2), Update(2 * w))
        self.pool = nn.Sequential(Norm(2 * w), TiedConv(2 * w, 3 * w, 2, 2), Update(3 * w))
        self.global_map = TiedConv(32, 3 * w, 1, si=20)
        self.lift = nn.Sequential(Update(3 * w), Norm(3 * w), TiedConv(3 * w, 2 * w, 1))
        self.restore = nn.Sequential(Update(2 * w), Norm(2 * w), TiedConv(2 * w, w, 1))
        self.refine = nn.Sequential(Update(w), Norm(w))
        self.increment = TiedConv(w, 3 * K, 1, so=0)
        nn.init.zeros_(self.increment.w)
        self.modes = TiedConv(16, w, si=7)
        self.carry = TiedConv(w, w, 1)

    def forward(self, ft, extra, c, memory):
        if len(ft) == 8 and ft.is_cuda:
            head = self.start[0](torch.cat((ft, torch.zeros_like(ft)), 0))[: len(ft)]
        else:
            head = self.start[0](ft)
        head = head + 0.55 * self.modes(extra)
        if memory is not None:
            head = head + 0.32 * self.carry(memory)
        x = self.start[1](head)
        y = self.shrink(x)
        z = self.pool(y)
        z = self.lift(z + 0.10 * self.global_map(c[:, :, None, None, None]))
        y = self.restore(y + F.interpolate(z, scale_factor=2.0, mode="nearest"))
        h = self.refine(x + F.interpolate(y, scale_factor=2.0, mode="nearest"))
        return self.increment(h), h


class RotorNet(nn.Module):
    """Call embed once per subject and predict for each chunk of anatomical queries."""

    def __init__(self, amp=True):
        w, layers, wall = 32, 1, 0.105
        nn.Module.__init__(self)
        self.bg = BranchGraph(layers=layers)
        self.core = CoupledBlock(w)
        self.amp = bool(amp)
        self.wall = wall
        self.register_buffer(
            "coefscale",
            torch.tensor(
                [0.22, 0.11, 0.055, 0.042, 0.042, 0.036, 0.032, 0.030, 0.028, 0.026, 0.024, 0.022]
            ).repeat_interleave(3)[None, :, None, None, None],
        )
        self.register_buffer("filters", kernels())
        p, t = make_traces()
        self.register_buffer("perm", p)
        self.register_buffer("tr", t)

    def initialize(self, stats):
        """Calibrate the branch graph with the downstream training cohort."""
        self.bg.norm.load_state_dict(stats["g"], strict=True)

    def features(self, initial, now, gram, stage):
        phys = invariants(now, self.filters, gram)
        # Only dimensionless features are supplied. The three scales were
        # fixed using training-only OOF diagnostics, never the validation set.
        mask = now[:, :1]
        scalars = torch.cat(
            [
                phys[:, :1],
                torch.asinh(phys[:, 1:2] / 0.03),
                torch.asinh(phys[:, 2:3] / 0.02),
                torch.asinh(phys[:, 3:4]),
                now[:, 3:4],
                mag(now[:, 24:27]) - mag(initial[:, 24:27]),
                mask * stage,
            ],
            1,
        )
        delta = (now[:, 24:33] - initial[:, 24:33]) / self.coefscale[:, :9]
        z = torch.cat((scalars, delta), 1).clamp(-5.0, 5.0) * mask
        return derive(now, self.filters), z.contiguous(memory_format=torch.channels_last_3d)

    def passes(self, ctx, j, x, mat, sym):
        n = len(x)
        action = self.tr.index_select(0, sym)
        idx = self.perm.index_select(0, sym)
        frame = action @ mat
        d = x.gather(1, idx[:, :, None].expand(-1, -1, CHANNELS)).float()
        v = d[:, :, SC:-1].reshape(n, -1, 3)
        v = torch.bmm(v, action.transpose(1, 2)).view(n, A, -1)
        d = (
            torch.cat((d[:, :, :SC], v, d[:, :, -1:]), -1)
            .reshape(n, D, H, W, -1)
            .permute(0, 4, 1, 2, 3)
        )
        cs, cv, G = ctx
        gram = G.index_select(0, j)
        c = torch.cat(
            [
                cs.index_select(0, j),
                torch.bmm(cv.index_select(0, j), frame.transpose(1, 2)).flatten(1),
            ],
            1,
        )
        rms = d[:, 42:43]
        gate = (d[:, 2:3].clamp_min(0.0) / self.wall).tanh() * d[:, :1]
        steps = []
        memory = None
        now = d
        z = None
        for stage, weight in enumerate((1.0, 0.65)):
            ft, extra = self.features(d, now, gram, stage)
            with torch.autocast(
                "cuda", enabled=self.amp and d.is_cuda, dtype=torch.bfloat16, cache_enabled=False
            ):
                u, memory = self.core(ft, extra, c, memory)
            piece = u.float() * self.coefscale
            z = piece if z is None else z + weight * piece
            steps.append(z * rms)
            if stage == 0:
                now = torch.cat((d[:, :24], d[:, 24:33] + gate * z[:, :9], d[:, 33:]), 1)
        return steps, frame, action, d

    def propagate(self, ctx, j, x, mat, sym):
        z, frame, action, d = self.passes(ctx, j, x, mat, sym)
        return z[-1], frame, action, d

    def windows(self, ctx, j, x, mat, sym):
        return self.propagate(ctx, j, x, mat, sym)[:3]

    def readout(self, z, frame, q):
        delta = z.unflatten(-1, (K, 3)) @ frame
        gate = torch.tanh(q["wall"].float().clamp_min(0.0) / self.wall)
        return q["prior"].float() + delta * gate.unsqueeze(-1)

    def supervise(self, b):
        """Both native readouts and the last dense three-mode prediction in window axes."""
        steps, frame, action, d = self.passes(
            self.bg(b["g"]), b["j"], b["x"], b["mat"], b["sym"]
        )
        p = torch.bmm(b["pos"], action.transpose(1, 2))
        native = []
        for delta in steps:
            z = F.grid_sample(
                delta, p[:, None, None], mode="bilinear", padding_mode="border", align_corners=False
            )
            native.append(self.readout(z[:, :, 0, 0].transpose(1, 2), frame[:, None], b["q"]))
        gate = (d[:, 2:3].clamp_min(0.0) / self.wall).tanh()
        dense = steps[-1][:, :9] * gate + d[:, 24:33] * d[:, 42:43]
        return native, dense.permute(0, 2, 3, 4, 1).unflatten(-1, (3, 3))

    def forward(self, b):
        ctx = self.bg(b["g"])
        latent, frame, T = self.windows(ctx, b["j"], b["x"], b["mat"], b["sym"])
        p = torch.bmm(b["pos"], T.transpose(1, 2))
        z = F.grid_sample(
            latent, p[:, None, None], mode="bilinear", padding_mode="border", align_corners=False
        )
        return self.readout(z[:, :, 0, 0].transpose(1, 2), frame[:, None], b["q"])

    def embed(self, a, sym=0, chunk=16):
        ctx = self.bg(a["g"])
        fields = []
        frames = []
        actions = []
        for x, m in zip(a["x"].split(chunk), a["mat"].split(chunk), strict=True):
            start = len(fields) * chunk
            j = torch.arange(start, start + len(m), device=m.device)
            f, t, u = self.windows(ctx, j, x, m, torch.full_like(j, sym))
            fields.append(f)
            frames.append(t)
            actions.append(u)
        return torch.cat(fields), torch.cat(frames), torch.cat(actions)

    def predict(self, prepared, p):
        """Trilinear readout using j, pos, w and q containing wall and prior.

        For N points, j and w have shape [N,3], pos [N,3,3], wall [N,1]
        and prior [N,12,3]. Only the residuals are blended across windows.
        """
        latent, frame, action = prepared
        n = len(p["w"])
        j = p["j"].flatten()
        u = action.index_select(0, j)
        r = torch.bmm(u, p["pos"].reshape(-1, 3, 1)).squeeze(-1)
        dims = r.new_tensor([W, H, D])
        xyz = ((r + 1.0) * 0.5 * dims - 0.5).clamp_min(0.0).minimum(dims - 1.0)
        ii = xyz.floor().long()
        frac = xyz - ii
        mem = latent.permute(0, 2, 3, 4, 1).reshape(-1, latent.shape[1])
        z = mem.new_zeros(len(j), mem.shape[1])
        for x in [0, 1]:
            for y in [0, 1]:
                for i in [0, 1]:
                    col = (ii[:, 0] + x).clamp_max(W - 1)
                    row = (ii[:, 1] + y).clamp_max(H - 1)
                    depth = (ii[:, 2] + i).clamp_max(D - 1)
                    idx = j * A + depth * (W * H) + row * W + col
                    w = (
                        (frac[:, 0] if x else 1.0 - frac[:, 0])
                        * (frac[:, 1] if y else 1.0 - frac[:, 1])
                        * (frac[:, 2] if i else 1.0 - frac[:, 2])
                    )
                    z.addcmul_(mem.index_select(0, idx), w[:, None])

        q = p["q"]
        zero = torch.zeros_like(q["prior"])
        local_q = dict(
            wall=q["wall"][:, None].expand(n, 3, 1), prior=zero[:, None].expand(n, 3, K, 3)
        )
        y = self.readout(z.reshape(n, 3, -1), frame.index_select(0, j).view(n, 3, 3, 3), local_q)
        return q["prior"].float() + (y * p["w"][:, :, None, None]).sum(1)
