"""Residual policy — EDITABLE BY ENGINE.

Tier-3 lever, OFF by default. When `RESIDUAL_ENABLED = True`, the
harness will add the output of `predict_residual()` to the GGCNN-anchor
grasp before sending it to the arm:

  Δ = (Δx_mm, Δy_mm, Δz_mm, Δyaw_deg, Δwidth_mm)
  clipped to RESIDUAL_CLIP

The engine trains this residual via Cross-Entropy Method or PPO on the
replay buffer. Until that's wired, this stub returns zeros and is a
no-op.
"""

from __future__ import annotations

import numpy as np

RESIDUAL_ENABLED: bool = False
RESIDUAL_CLIP = {
    "dx_mm": 10.0,
    "dy_mm": 10.0,
    "dz_mm": 5.0,
    "dyaw_deg": 5.0,
    "dwidth_mm": 5.0,
}


def predict_residual(depth_crop: np.ndarray, ggcnn_anchor: dict) -> dict:
    """Return a dict of clamped deltas. Default = all zeros (no-op)."""
    if not RESIDUAL_ENABLED:
        return {k: 0.0 for k in RESIDUAL_CLIP}
    raise NotImplementedError(
        "Residual policy not yet trained. Set RESIDUAL_ENABLED=False or "
        "implement training in training/finetune.py."
    )
