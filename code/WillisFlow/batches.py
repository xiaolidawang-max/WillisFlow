"""Training only. Prepare a patient's tensors once, then sample small CPU batches."""

import hashlib
import json

import numpy as np
import torch

from . import features, windows
from .case import WEIGHTS
from .physics import geometry
from .predict import move, pair, upstream_precision, window_inputs
from .supervision import native_labels, grid_labels
from .training import CYCLE, ROTOR

RECIPE = json.loads((WEIGHTS / "recipe.json").read_bytes())
TRAIN = tuple(RECIPE["split"]["train"])
HOLDOUTS = RECIPE["rotor_training_holdouts"]


def _sites(d):
    if d.name not in TRAIN or d.geometry_id != RECIPE["split"]["people"][d.name]:
        raise ValueError("Only the original training subjects can provide labels")

    def rng(key):
        key = hashlib.sha256((d.name + ":gnnv4-" + key).encode()).digest()
        return np.random.default_rng(int.from_bytes(key[:4], "little"))

    v = d.mesh["cell_vol_m3"][d.ids].astype("f8")
    ids = rng("sites").choice(d.ids, 32768, replace=False, p=v / v.sum())
    return ids[rng("perm").permutation(len(ids))]


def _rows(data, ix):
    return {k: v[ix] if k != "energy" else v for k, v in data.items()}


class CyclePool:
    """Four fixed anchor sets. The graph used at inference is kept separate."""

    def __init__(self, d, velocity):
        ids = _sites(d)
        self.y = native_labels(d, velocity, ids)
        self.banks = []
        for i in range(4):
            a = geometry.build_anchor_graph(d.h, d.xyz, d.wall, d.mesh["anat_cell"],
                                            seed=20261209013 + 17 * i, ref_tree=d.tree)
            z = torch.from_numpy(d.lumen[a["anc_ids"]].astype("f4"))
            g = features.anchor(geometry.dict_to_device(a, "cpu"), d.state, d.arc, d.B, d.h, z)
            self.q, e = d.inputs(d.xyz[ids], d.wall[ids], ids, anchors=a)
            self.banks.append((features.fmt_cpu(g), e))

    def sample(self, seed, bank):
        g, e = self.banks[bank]
        ix = torch.randperm(len(self.y["tail"]), generator=torch.Generator().manual_seed(seed))
        ix = ix[:CYCLE.points]
        return dict(g=g, q=_rows(self.q, ix), e=_rows(e, ix), y=_rows(self.y, ix))


class RotorPool:
    """Supply frozen EMA networks on CUDA for this patient's held-out group only."""

    @torch.no_grad()
    def __init__(self, d, velocity, nets, fitted_on):
        ids = _sites(d)
        held = next(group for group in HOLDOUTS if d.name in group)
        if set(fitted_on) != set(TRAIN).difference(held):
            raise ValueError("The upstream fit must exclude the whole held-out group")
        if len(nets) != 2 or any(m.training for m in nets):
            raise ValueError("Provide the two evaluation-mode CycleNet snapshots at 400 and 1600")
        with upstream_precision():
            graph = move(d.graph)
            encoded = [(net, net.encode(graph)) for net in nets]
        a = window_inputs(d, encoded)
        self.x, self.g, self.mat = a["x"].cpu(), {k: v.cpu() for k, v in a["g"].items()}, d.mat
        xyz = d.xyz[ids]
        q, e = d.inputs(xyz, d.wall[ids], ids)
        p = windows.queries(q, xyz, d.layout)
        self.q = p["q"]
        self.q["prior"] = windows.baseline(pair(encoded, q, e))
        self.pos = p["pos"].reshape(-1, 3)
        self.y = native_labels(d, velocity, ids)
        self.grid_y = grid_labels(d, velocity)
        # Sample a window proportional to its mass, then cells using the blend weights.
        w = p["w"].numpy().flatten().astype("f8")
        j = p["j"].numpy().flatten()
        ix = np.flatnonzero(w > 0.)
        self.order = ix[np.argsort(j[ix], kind="stable")]
        self.cdf = np.cumsum(w[self.order])
        per_window = np.bincount(j[self.order], minlength=len(self.mat))
        self.edges = np.r_[0., self.cdf][np.r_[0, per_window.cumsum()]]

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        j = np.searchsorted(self.edges, rng.random(ROTOR.windows) * self.edges[-1], "right") - 1
        lo, hi = self.edges[j, None], self.edges[j + 1, None]
        pick = lo + (hi - lo) * rng.random((ROTOR.windows, ROTOR.points))
        k = torch.from_numpy(self.order[np.searchsorted(self.cdf, pick, "right")])
        j = torch.from_numpy(j)
        sym = torch.from_numpy(rng.integers(0, 8, ROTOR.windows))
        return dict(g=self.g, x=self.x[j], mat=self.mat[j], j=j, sym=sym, pos=self.pos[k],
                    q=_rows(self.q, k // 3), y=_rows(self.y, k // 3), grid_y=self.grid_y[j])
