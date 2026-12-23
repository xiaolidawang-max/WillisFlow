"""Pre-solve node, query-edge and anchor features in world coordinates."""

import torch

from ..physics.gnn import build_dynamic_features
from . import junction
from .temporal import K, T

AN = 4096
NS = 46 + junction.NS + 11 * 4 + K + 6
NV = 12 + junction.NV + 3 * 4 + 4


def fmt_cpu(d):
    """Pack floating features in float16 and preserve integer and boolean tensors."""
    if isinstance(d, dict):
        return {k: fmt_cpu(v) for k, v in d.items()}
    if not torch.is_tensor(d):
        return d
    if d.is_floating_point():
        y = d.to(dtype=torch.float16, device="cpu").contiguous()
        if not torch.isfinite(y).all():
            raise ValueError("A feature is non-finite or exceeds float16 range")
        return y
    return d.cpu().contiguous()


def _lumen(z, t, r, w):
    """Contract lumen derivatives with tangent, radial and wall directions."""
    z = z.float()
    s = z[:, :, 0]
    g = z[:, :, 1:4]
    xx, yy, zz, xy, xz, yz = z[:, :, 4:].unbind(-1)
    H = torch.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], dim=-1).reshape(len(z), 4, 3, 3)
    tr = xx + yy + zz

    def dot(v, x):
        return (v * x[:, None]).sum(-1)

    ht = torch.einsum("nsij,nj->nsi", H, t)
    hr = torch.einsum("nsij,nj->nsi", H, r)
    a = torch.stack(
        (
            s,
            tr,
            dot(ht, t),
            dot(hr, r),
            dot(ht, r),
            g.norm(dim=-1),
            dot(g, t),
            dot(g, r),
            dot(g, w),
            dot(ht, w),
            dot(hr, w),
        ),
        -1,
    )
    return a.flatten(1), torch.cat((g, ht, hr), 1)


@torch.no_grad()
def nodes(q, state, arc, B, hyd, z):
    """Encode anchors or queries. Supply graph-wide geometry keys in q.

    z contains the corresponding rows of lumen_values(mesh) as a tensor.
    The output vectors and temporal velocity coefficients use world axes.
    """
    frame = q["frame"]
    n = len(frame)
    if z.shape != (n, 4, 10) or B.shape != (T, K):
        raise ValueError("Expected [N,4,10] lumen moments and a [40,12] basis")
    means = [state[k].mean(0) for k in ("Q", "dQdt", "P", "dP_b")]
    sf, v, *_ = build_dynamic_features(q, *means, arc)
    sj, vj = junction.features(q, state, hyd)
    a = q["alpha_m"]
    bid = q["b_m"]
    area = q["A_m"].clamp_min(1.0e-12)
    phi = q["phi2_m"]
    vw = torch.bmm(v, frame)
    bq = B.T @ state["Q"] / float(T)
    speeds = bq[:, bid].permute(1, 2, 0) / area[..., None]
    scale2 = speeds.square().sum(-1)
    scale = (
        ((a * scale2).sum(1) + 0.28 * (q["prox_m"].square() * scale2).sum(1) + 0.0016)
        .sqrt()
        .clamp(max=2.5)
    )
    tangents = q["t_m_world"]
    t = (tangents * (a * speeds[:, :, 0].tanh())[..., None]).sum(1)
    t = t / (t.norm(dim=-1).unsqueeze(-1) + 0.012)
    sv, vv = _lumen(z, t, vw[:, 2], vw[:, 8])
    qcoeff = torch.einsum("nm,nmk,nmi->nki", a * phi, speeds, tangents) / scale[:, None, None]
    qcoeff = qcoeff * (3.5 / qcoeff.norm(dim=-1, keepdim=True).clamp_min(3.5))
    tok = (
        torch.einsum("nm,nmk->nk", a * torch.tanh(speeds[:, :, 0] / 0.03), speeds) / scale[:, None]
    )
    pulse = speeds[:, :, 1] / (0.05 + speeds[:, :, 0].abs())
    features = torch.stack(
        (
            scale.log(),
            (a * torch.tanh(pulse)).sum(1),
            q["eta_eff"],
            1.0 / (0.4 + q["R0"] * 1000.0),
            (t * vw[:, 2]).sum(-1),
            (t * vw[:, 8]).sum(-1),
        ),
        -1,
    )
    s = torch.cat([sf, sj, sv, tok, features], -1).clamp(-12.0, 12.0)
    vectors = torch.cat([vw, torch.bmm(vj, frame), vv, t[:, None], qcoeff[:, 1:4]], 1)
    vectors = vectors * (3.0 / vectors.norm(dim=-1, keepdim=True).clamp_min(3.0))
    if s.shape != (n, NS) or vectors.shape != (n, NV, 3):
        raise ValueError("Unexpected scalar or vector feature count")
    return dict(
        s=s,
        v=vectors,
        scale=scale[:, None],
        basisvec=qcoeff,
        wall=q["eta_eff"][:, None],
        bif=q["static_feats"][:, 14:15] > 0.35,
    )


def edge(q, frame):
    """Encode the 12 anchor neighbours of each native query point."""
    idx = q["q_anc_idx"]
    if idx.shape != (len(frame), 12) or (
        idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= AN)
    ):
        raise ValueError("Invalid query-to-anchor neighbours")
    dx = torch.bmm(q["q_dx_loc"], frame)
    f = torch.cat([dx, q["q_edge_attr"], q["q_w_prior"][..., None]], -1)
    return dict(nei=idx.short(), ef=f)


def anchor(g, state, arc, B, hyd, z):
    """Encode the directed 16-neighbour graph of 4096 anchors."""
    geom = g["anc_geom"]
    x = nodes(geom, state, arc, B, hyd, z)
    src, dst = g["edge_index"].long()
    nc = 16
    if not torch.equal(dst, torch.arange(AN, device=dst.device).repeat_interleave(nc)):
        raise ValueError("Expected 16 incoming edges per anchor in destination order")
    dx = torch.bmm(g["edge_dx_loc"].reshape(AN, nc, 3), geom["frame"])
    return dict(
        s=x["s"],
        v=x["v"],
        nei=src.reshape(AN, nc).short(),
        ef=torch.cat([dx, g["edge_attr"].reshape(AN, nc, 6)], -1),
    )
