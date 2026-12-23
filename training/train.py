"""One optimizer update for Cycle01 or Rotor01, using externally prepared tensors.

Pass one dictionary per training patient on the model's device. Sample locations
by anatomical volume. The patient dictionaries contain y = {coeff, tail, energy}.
coeff[...,12,3] = B.T @ velocity / 40 for B.T @ B = 40 I. tail[...] is the mean
residual squared speed after reconstructing those modes. energy is one fixed
patient mean squared speed over the whole training point pool, including tail.

Cycle inputs are g, q, e as for CycleNet.forward. Use 4,096 queries per person.
For Rotor use g (including dgram), x[8,9600,43], mat[8,3,3], j and sym[8],
pos[8,192,3], q with wall[8,192,1] and prior[8,192,12,3]. grid_y[8,9600,10]
stores a support weight followed by three 3D world-space velocity modes.
The window order in grid_y matches x before applying the sampled D4 symmetry.

Both Rotor training priors (x and q) must come from Cycle checkpoints fitted
without that patient. The original 46 training subjects used three disjoint
held-out folds and fold-local statistics. Only monitoring and deployment used
the 400/1600 EMA pair fitted on all 46. Validation patients never enter these
updates. See batches.py for sampling. The caller manages scheduling and checkpoints.
"""

from copy import deepcopy
from dataclasses import dataclass
import math

import torch

from model import CycleNet, RotorNet
from model.layers import D, H, W


@dataclass(frozen=True)
class Recipe:
    stage: str
    seed: int
    steps: int
    warm: int
    peak: float
    ema: float
    beta2: float
    decay: float
    clip: float
    points: int
    checkpoints: tuple[int, ...]
    batch: int = 4
    ending: float = 0.000045
    windows: int = 0
    aux: float = 0.0
    aux_grad: float = 0.0

    def rate(self, step):
        if not 1 <= step <= self.steps:
            raise ValueError("The step index starts at 1 and cannot exceed the schedule length")
        if step <= self.warm:
            return self.peak * (0.1 + 0.9 * step / self.warm)
        phase = math.pi * (step - self.warm) / (self.steps - self.warm)
        return self.ending + 0.5 * (1.0 + math.cos(phase)) * (self.peak - self.ending)


# Checkpoint numbers refer to EMA snapshots. Keep the longer LR horizons.
CYCLE = Recipe("cycle", 202612221, 4600, 160, 0.00093, 0.982, 0.98, 0.065, 0.8, 4096, (400, 1600))
ROTOR = Recipe(
    "rotor",
    202612225,
    10000,
    350,
    0.0016,
    0.992,
    0.985,
    0.035,
    1.0,
    192,
    (5200,),
    windows=8,
    aux=0.045,
    aux_grad=0.082,
)


@torch.no_grad()
def normalization(cfg, feature_rows):
    """Supply one full q (Cycle) or window graph g (Rotor) per training patient."""
    moments = []
    for row in feature_rows:
        s, v = row["s"].double(), row["v"].double()
        moments.append((s.mean(0), s.square().mean(0), v.square().sum(-1).mean(0)))
    if not moments:
        raise ValueError("At least one training patient is required")
    mu, sq, v2 = (torch.stack(x).mean(0) for x in zip(*moments))
    std = (sq - mu.square()).clamp_min(0).sqrt()
    rms = v2.sqrt()
    if cfg.stage == "cycle":
        return dict(mean=mu.float(), std=std.float(), rms=rms.float())
    if cfg.stage == "rotor":
        return dict(
            g=dict(
                s0=mu.float(),
                scale=1.0 / std.clamp_min(0.036).float(),
                vscale=1.0 / rms.clamp_min(0.11).float()[:, None],
            )
        )
    raise ValueError(cfg.stage)


def setup(cfg, stats, device="cpu"):
    """Construct fresh trainable weights, AdamW and an independent frozen EMA copy."""
    torch.manual_seed(cfg.seed)
    if cfg.stage == "cycle":
        model = CycleNet()
        model.calibrate(stats)
        offset = 97
    elif cfg.stage == "rotor":
        model = RotorNet()
        model.initialize(stats)
        model.to(memory_format=torch.channels_last_3d)
        offset = 316
    else:
        raise ValueError(cfg.stage)
    model.to(device).train()
    ema = deepcopy(model).eval().requires_grad_(False)
    groups = [
        dict(
            params=[p for p in model.parameters() if (p.ndim >= 2) == use_decay],
            weight_decay=cfg.decay if use_decay else 0.0,
        )
        for use_decay in (True, False)
    ]
    opt = torch.optim.AdamW(
        groups, lr=cfg.peak, betas=(0.9, cfg.beta2), fused=torch.device(device).type == "cuda"
    )
    torch.manual_seed(cfg.seed + offset)
    return model, opt, ema


def _energy(y):
    scale = y["energy"].reshape(())
    if not (scale.isfinite() & (scale > 0)):
        raise ValueError("The patient energy must be positive and finite")
    return scale


def cycle_loss(model, b):
    """Relative vector RMS for a single patient."""
    y = b["y"]
    pred = model(b["g"], b["q"], b["e"])
    diff = (pred - y["coeff"]).square().sum(-1).mean(0)
    return ((diff.sum() + y["tail"].mean()) / _energy(y) + 1e-12).sqrt()


def _grid_error(model, b, dense):
    # Rotate and permute only the targets here. Inputs have already passed through the network.
    idx = model.perm.index_select(0, b["sym"])
    z = b["grid_y"].gather(1, idx[:, :, None].expand(-1, -1, 10)).float()
    mat = model.tr.index_select(0, b["sym"]) @ b["mat"]
    w = z[:, :, 0].view(len(z), D, H, W)
    local = z[:, :, 1:].reshape(len(z), -1, 3) @ mat.transpose(1, 2)
    error = (dense - local.view_as(dense)).flatten(-2)
    base = (w * error.square().sum(-1)).sum() / w.sum().clamp_min(1)
    slope = base.new_zeros(())
    for axis in (1, 2, 3):
        n = w.shape[axis] - 1
        pair = torch.minimum(w.narrow(axis, 0, n), w.narrow(axis, 1, n))
        grad = error.narrow(axis, 0, n) - error.narrow(axis, 1, n)
        slope = slope + (pair * grad.square().sum(-1)).sum() / pair.sum().clamp_min(1)
    return base, slope / 3.0


def rotor_loss(model, b, cfg=ROTOR):
    """Patient-normalized squared errors after both updates, plus dense auxiliary terms."""
    (first, last), dense = model.supervise(b)
    base, slope = _grid_error(model, b, dense)
    y = b["y"]
    energy = _energy(y)

    def relative(pred):
        d = (pred - y["coeff"]).square().sum(-1).mean((0, 1))
        return (d.sum() + y["tail"].mean()) / energy

    return (
        0.22 * relative(first)
        + 0.78 * relative(last)
        + (cfg.aux * base + cfg.aux_grad * slope) / energy
    )


def train_step(model, opt, ema, patients, step, cfg=None):
    """One patient-balanced update. Supply four distinct patients for the original recipe."""
    if cfg is None:
        cfg = CYCLE if isinstance(model, CycleNet) else ROTOR
    if not len(patients):
        raise ValueError("Empty patient batch")
    if ema is model or ema.training or any(p.requires_grad for p in ema.parameters()):
        raise ValueError("Use the separate frozen EMA returned by setup")
    model.train()
    lr = cfg.rate(step)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    values = []
    for b in patients:
        loss = cycle_loss(model, b) if cfg.stage == "cycle" else rotor_loss(model, b, cfg)
        (loss / len(patients)).backward()
        values.append(loss.detach())
    params = list(model.parameters())
    grad = torch.nn.utils.clip_grad_norm_(params, cfg.clip, error_if_nonfinite=True)
    mean = torch.stack(values).mean()
    if not mean.isfinite():
        raise ArithmeticError("Nonfinite training loss")
    opt.step()
    decay = min(cfg.ema, (2.0 + step) / (16.0 + step))
    with torch.no_grad():
        for shadow, live in zip(ema.parameters(), params, strict=True):
            shadow.lerp_(live, 1.0 - decay)
    return {"loss": float(mean), "lr": lr, "grad_norm": float(grad)}
