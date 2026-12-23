"""Load the frozen CycleNet pair and the shared two-pass Rotor01 window network."""

import hashlib
import io
import os
from pathlib import Path

import torch

from data.case import verify
from .cycle import CycleNet
from .rotor import RotorNet

WEIGHTS = Path(__file__).resolve().parent / "weights"
# Reuse the locked workstation files without copying private training metadata.
if os.name == "nt" and not WEIGHTS.exists():
    original = Path("Z:/willis/code/WillisFlow/weights")
    if original.is_dir():
        WEIGHTS = original
HASHES = {
    "cycle_400.pt": "406e198690c2607e5a0d6bfe557f773ba1f92fa6da2e347b51c45547f5d7fe5f",
    "cycle_1600.pt": "a2b6ba4035690560f2c9d55afa8da88533f6fecea66c0cf67f4d6bdcc0f6218d",
    "rotor.pt": "00f122a7089491132d60fb921cbd758ab2ae10cec566243b896618e9449bf56d",
}


def verify_weights(weights_dir=WEIGHTS):
    for name, digest in HASHES.items():
        verify(Path(weights_dir) / name, digest)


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
