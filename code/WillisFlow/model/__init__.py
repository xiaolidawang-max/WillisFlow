"""Load the frozen CycleNet pair and the shared two-pass Rotor01 window network."""

import hashlib
import io
from pathlib import Path

import torch

from ..case import HASHES
from .cycle import CycleNet
from .rotor import RotorNet, add_gram
from .windows import gram

__all__ = ["load_models", "CycleNet", "RotorNet", "add_gram", "gram"]


def load_models(weights_dir, device="cuda"):
    """Load the original, unmodified PyTorch state dictionaries in deployment order.

    Return ([cycle_400, cycle_1600], rotor). Every module is in evaluation mode.
    Use device="cpu" for a fully CPU-based forward pass.
    """
    root = Path(weights_dir)

    def load(model, name):
        blob = (root / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != HASHES[name]:
            raise ValueError(f"Unexpected Rotor01 checkpoint bytes in {name}")
        state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        if not all(v.isfinite().all() for v in state.values()):
            raise ValueError(f"Nonfinite model state in {name}")
        return model.eval().requires_grad_(False).to(device)

    upstream = [load(CycleNet(), name) for name in ("cycle_400.pt", "cycle_1600.pt")]
    rotor = load(RotorNet(), "rotor.pt").to(memory_format=torch.channels_last_3d)
    return upstream, rotor
