"""Build the local CNN grids and interpolate their overlapping outputs."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from ..physics import geometry
from ..features import NS, NV, K, nodes, fmt_cpu
from . import streamshape as us, sections as sect, tube_layout as tl

SC = 6
VC = 6
NC = SC + VC * 3
MAXC = 512
NE = 12
GS = NS + us.NS + sect.NS
GV = NV + us.NV + sect.NV


def make_tables(hyd, m, state):
    return dict(section=sect.prepare(hyd, m, state), stream=us.prepare(hyd, state))


def augmented(q, state, arc, B, hyd, z, tables):
    x = nodes(q, state, arc, B, hyd, z)
    a, b = us.features(q, tables["stream"])
    u, v = sect.features(q, tables["section"])
    x["s"] = torch.cat((x["s"], a, u), 1)
    x["v"] = torch.cat((x["v"], b, v), 1)
    assert x["v"].shape == (len(a), GV, 3) and x["s"].shape == (len(a), GS)
    return x


def effective(hyd, state, B, table):
    # Confidence controls smooth reversion to the pre-solve area where a slice is ill-defined.
    base = np.pi * np.square(hyd["radius_m"])
    section = table["section"]
    idx = section["order"].numpy()
    area = section["area_m2"].numpy()
    conf = section["data"][:, 0].numpy()
    z = np.zeros_like(base)
    z[idx] = base[idx] + conf * (area - base[idx])
    assert z.min() > 0 and np.isfinite(z).all()
    b = hyd["pt_branch"]
    sig = (state["Q"].numpy().T.astype("f8") @ B.numpy().astype("f8")) / 40.0
    speeds = sig[b] / z[:, None]
    return z, speeds


def inter_edges(layout, h):
    loc = layout["loc"]
    r = layout["r"]
    t = layout["mat"][:, 2]
    b = layout["branch"]
    n = len(loc)
    assert NE < n <= MAXC
    delta = loc[None, :, :] - loc[:, None, :]
    dist = np.linalg.norm(delta, axis=2) / np.sqrt(r[:, None] * r[None, :])
    same = b[:, None] == b[None, :]
    link = np.logical_or(same, h["branch_adj"][b[:, None], b[None, :]] > 0)
    rank = dist * (1.0 + 0.38 * (~same) + 1.65 * (~link)) + np.eye(n) * 1.0e4
    j = rank.argsort(axis=1, kind="stable")[:, :NE]
    i = np.arange(n)[:, None]
    d = delta[i, j] / r[:, None, None]
    f = np.stack(
        [
            np.log1p(dist[i, j]),
            (d * t[:, None]).sum(2).clip(-4.0, 4.0) * 0.25,
            same[i, j],
            link[i, j],
            np.log(r[j] / r[:, None]).clip(-2.0, 2.0),
            (t[j] * t[:, None]).sum(2),
        ],
        2,
    )
    edge = np.concatenate((d, f), 2)
    return dict(ef=torch.tensor(edge, dtype=torch.float32), nei=torch.tensor(j, dtype=torch.int16))


def make_grid(m, wall_norm, tree, layout, h, B, state, tables):
    # Grid pitch is fractional radius. Geometry is traced to native cells.
    n = len(layout["r"])
    loc = layout["loc"]
    rad = layout["r"]
    frame = layout["mat"]
    vsize = np.cbrt(m["cell_vol_m3"])
    dw = m["cell_dw_m"]
    xyz = m["cell_xyz_m"]
    htree = cKDTree(h["points_m"])
    area, speeds = effective(h, state, B, tables)
    span = np.sqrt(np.square(speeds).sum(1) + 0.075**2).clip(0.075, 2.0)
    uref = span[layout["station"]]
    density = np.sqrt(area / np.pi)
    out = []
    dest = []
    for a in range(0, n, 12):
        b = min(a + 12, n)
        pos = (loc[a:b, None] + rad[a:b, None, None] * (tl.grid[None] @ frame[a:b])).reshape(-1, 3)
        ds, j = tree.query(pos, distance_upper_bound=0.00040, workers=1)
        keep = np.flatnonzero(j < len(dw))
        keep = keep[ds[keep] < np.clip(1.40 * vsize[j[keep]], 0.000075, 0.00038)]
        cell = j[keep]
        normal = np.asarray(wall_norm[cell], dtype="f8")
        normal = normal / np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1.0)
        wd = dw[cell] + np.sum((pos[keep] - xyz[cell]) * normal, 1)
        good = (wd > -0.15 * vsize[cell]) | (ds[keep] < 0.54 * vsize[cell])
        keep = keep[good]
        normal = normal[good]
        wd = wd[good].clip(min=0.0)
        row = (keep // tl.A) + a
        p = pos[keep]
        _, ix = htree.query(p, k=1, workers=1)
        t = h["tangents"][ix]
        d = p - h["points_m"][ix]
        d = d - t * (d * t).sum(1)[:, None]
        rr = density[ix]
        local = rad[row]
        eta = (wd / rr).clip(0.0, 1.0)
        phi = 2.0 * eta * (2.0 - eta)
        q = speeds[ix, :3] / uref[row, None]
        v0 = q[:, 0, None] * t
        v1 = (q[:, 1] - 0.4 * q[:, 0])[:, None] * t
        v2 = q[:, 2, None] * t
        sc = np.stack(
            (
                np.ones_like(wd),
                wd / local,
                eta,
                np.log(rr / local),
                np.log(local * 1.0e3),
                np.log(uref[row] / 0.3),
            ),
            1,
        )
        vs = np.stack((v0, v0 * phi[:, None], 4.0 * v1, 6.0 * v2, normal, d / rr[:, None]), 1)
        vt = (vs @ frame[row].transpose(0, 2, 1)).reshape(len(wd), 3 * VC)
        features = np.concatenate((sc, vt), 1)
        assert np.isfinite(features).all()
        out.append(torch.tensor(np.clip(features, -6.0, 6.0), dtype=torch.float16))
        dest.append(torch.tensor(keep + a * tl.A, dtype=torch.int32))
    p = torch.cat(dest)
    x = torch.cat(out)
    counts = torch.bincount(p.long() // tl.A, minlength=n)
    assert p.numel() > 0 and counts.min() > 0 and p.max() < n * tl.A
    ptr = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    return dict(idx=p, x=x, ptr=ptr, ref=torch.from_numpy(uref.astype("f4")))


def points(hyd, m, idx, wall_norm, z, state, arc, B, tables, point_xyz=None):
    pos = m["cell_xyz_m"][idx] if point_xyz is None else point_xyz
    g = geometry.precompute_point_geom(hyd, pos, m["cell_dw_m"][idx], g_wall_world=wall_norm[idx])
    raw = geometry.dict_to_device(g, "cpu")
    return augmented(raw, state, arc, B, hyd, torch.from_numpy(z[idx].astype("f4")), tables)


QS = [0, 1, 3, 4, 6, 7, 8, 9, 12, 17, 20, 24, 29, 37, 38, 39, 126]
QV = [0, 2, 3, 8, 9, 10, 32, 33, 34]


def compact_q(q):
    return dict(
        s=q["s"][:, QS].contiguous(),
        v=q["v"][:, QV].contiguous(),
        scale=q["scale"],
        wall=q["wall"],
        basisvec=q["basisvec"],
    )


def compact_q_cpu(q):
    return fmt_cpu(compact_q(q))


def queries(q, xyz, layout):
    ids, x, w = tl.memberships(xyz, layout)
    assert len(q["s"]) == len(x) and x.shape == (len(xyz), 3, 3)
    assert (
        np.isfinite(x).all()
        and np.isfinite(w).all()
        and (w >= 0).all()
        and np.max(np.abs(x)) <= 1.0
    )
    assert (
        np.max(abs(w.sum(1) - 1.0)) < 1.0e-5 and ids.max() < len(layout["loc"]) and ids.min() >= 0
    )
    return dict(
        q=compact_q_cpu(q),
        j=torch.from_numpy(ids.astype("i8")),
        pos=torch.from_numpy(x),
        w=torch.from_numpy(w),
    )


LATE = 0.5
NL = 3
EXTRA = 2 * NL * 3 + 1


def baseline(x):
    # A single fixed upstream rule for all subjects, no case-adaptive blending.
    return torch.lerp(x[:, 0].float(), x[:, 1].float(), LATE)


def aggregate(x, idx, mat):
    """World velocity -> local normalized velocity. Store local RMS with each window."""
    count = len(mat)
    j = idx.long() // tl.A
    assert x.shape == (len(idx), 2, K, 3)
    assert len(torch.unique_consecutive(j)) == count and (j[1:] >= j[:-1]).all()
    ker = torch.tensor(np.exp(-np.sum(tl.grid**2, 1) / 0.9), dtype=torch.float32)
    w = ker.index_select(0, idx.long() % tl.A)

    def sums(v):
        return torch.zeros(count).index_add_(0, j, v * w)

    u = baseline(x)
    scale = (
        sums(u.square().sum((1, 2))) / sums(torch.ones_like(w)).clamp_min(1.0e-6) + 0.12**2
    ).sqrt()
    rise = x[:, 1, :NL].float() - x[:, 0, :NL].float()
    a = torch.cat([u[:, :NL], rise], 1)
    local = torch.bmm(a, mat.index_select(0, j).transpose(1, 2))
    norm = local / scale.index_select(0, j)[:, None, None]
    assert norm.abs().max() < 150.0 and 0.119 < scale.min() and scale.max() < 10.0
    return dict(scale=scale, coef=norm.flatten(1).half())


def lift(x, idx, addon):
    # Use in the actual network and in deployment. x[local node, :24] stores the known inputs.
    n = len(x)
    z = torch.empty((n, tl.A, EXTRA), device=x.device, dtype=x.dtype)
    z.zero_()
    z.view(n * tl.A, EXTRA)[:, :-1].index_copy_(
        0, idx.long().to(x.device), addon["coef"].to(x.device)
    )
    z[:, :, -1] = addon["scale"].to(x.device)[:, None]
    return z
