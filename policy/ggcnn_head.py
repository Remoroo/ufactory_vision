"""GGCNN policy wrapper — EDITABLE BY ENGINE.

This is the engine's primary lever. The locked harness asks for one
fresh `GGCNNPolicy` per trial via `load_policy()`, so re-running
`python run.py` picks up any code change here automatically.

Tier-1 hypotheses (try these first):

  - depth normalisation: clip → log → z-score? (currently: clip-to-[200, 1000] mm)
  - input crop size: 300 vs 500 vs 700 px square
  - output NMS radius and quality threshold
  - multi-frame averaging (median over last K frames)

The 4-head GGCNN architecture itself lives in
`ggcnn_grasping_demo/ggcnn/models/ggcnn.py` and is not edited here;
the engine should fine-tune it via `training/finetune.py`.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

_HERE = Path(__file__).parent
_DEMO_ROOT = _HERE.parent / "ggcnn_grasping_demo"
if str(_DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEMO_ROOT))

# ---------------------------------------------------------------------------
# Editable knobs
# ---------------------------------------------------------------------------

# Path to the model weights to load. The engine's fine-tune step writes
# new weights to `data/finetuned/latest.pt`; this path is the resolution
# order: finetuned latest first, fall back to Cornell pretrained.
MODEL_PATHS = [
    Path(__file__).parent.parent / "data" / "finetuned" / "latest.pt",
    _DEMO_ROOT / "models" / "ggcnn_epoch_23_cornell",
]

# Reject grasps below this confidence. Higher = stricter, fewer ghost
# detections; too high = drops valid grasps. Engine may tune.
QUALITY_THRESHOLD: float = 0.50

# Depth pre-processing. Engine may swap in log/z-score if it helps.
DEPTH_CLIP_MIN_MM: float = 200.0
DEPTH_CLIP_MAX_MM: float = 1000.0

# Optional multi-frame median over the last K depth frames before inference.
DEPTH_TEMPORAL_K: int = 1

# Output post-processing: NMS suppression radius (in heatmap pixels).
NMS_RADIUS_PX: int = 4


# ---------------------------------------------------------------------------
# Dataclass returned by `load_policy()`
# ---------------------------------------------------------------------------

@dataclass
class GGCNNPolicy:
    """Bundle of (path, post-processing knobs) the harness consumes.

    The harness uses `model_path` to construct `TorchGGCNN` — i.e. the
    actual model is owned by the demo lib. This wrapper just controls
    which weights are loaded and what thresholds are used.
    """

    model_path: str
    quality_threshold: float
    depth_clip_min_mm: float
    depth_clip_max_mm: float
    depth_temporal_k: int
    nms_radius_px: int


def _resolve_model_path() -> str:
    for p in MODEL_PATHS:
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        "no GGCNN weights found; expected one of: "
        + ", ".join(str(p) for p in MODEL_PATHS)
    )


def load_policy() -> GGCNNPolicy:
    return GGCNNPolicy(
        model_path=_resolve_model_path(),
        quality_threshold=QUALITY_THRESHOLD,
        depth_clip_min_mm=DEPTH_CLIP_MIN_MM,
        depth_clip_max_mm=DEPTH_CLIP_MAX_MM,
        depth_temporal_k=DEPTH_TEMPORAL_K,
        nms_radius_px=NMS_RADIUS_PX,
    )


def normalise_depth(depth_mm: np.ndarray) -> np.ndarray:
    """Same depth pre-processing the demo lib applies. Engine may swap
    this for log-depth, z-score per scene, etc.
    """
    d = np.asarray(depth_mm, dtype=np.float32)
    d = np.clip(d, DEPTH_CLIP_MIN_MM, DEPTH_CLIP_MAX_MM)
    d = (d - DEPTH_CLIP_MIN_MM) / (DEPTH_CLIP_MAX_MM - DEPTH_CLIP_MIN_MM)
    return d


def temporal_median(depth_frames: list[np.ndarray]) -> np.ndarray:
    """Median over a stack of recent depth frames; useful when the ZED
    confidence-mask leaves intermittent NaN holes.
    """
    if not depth_frames:
        raise ValueError("empty depth_frames")
    arr = np.stack(depth_frames, axis=0)
    return np.nanmedian(arr, axis=0)
