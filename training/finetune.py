"""Heads-only fine-tune of GGCNN — EDITABLE BY ENGINE.

Loads weights from `policy/ggcnn_head.py::MODEL_PATHS` (the most recent
that exists), trains the four output heads on samples from the replay
buffer, and writes the new state-dict to
`data/finetuned/latest.pt` so the next `python run.py` picks it up.

Tier-1 hypotheses (where 80 % of the gain lives):

  - SUCCESS-MARGIN LOSS: the published GGCNN loss is regression-only on
    positives. Failures are an unused signal. Add a margin term:

        loss = ‖heatmap_pred − heatmap_succ‖²                  (positives)
             + α · max(0, m − (heatmap_pred[succ_xy] − heatmap_pred[fail_xy]))²
                                                                (failures)

  - lr / freeze depth (currently 1e-4 on the 4 heads, conv stack frozen)
  - epochs (currently 5)
  - batch size (currently 32)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

_HERE = Path(__file__).parent
_DEMO_ROOT = _HERE.parent / "ggcnn_grasping_demo"
if str(_DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEMO_ROOT))

from ggcnn.models.ggcnn import GGCNN  # noqa: E402

from training.replay_buffer import sample_batch  # noqa: E402

# Editable knobs
LR = 1e-4
EPOCHS = 5
BATCH_SIZE = 32
SAMPLES_PER_EPOCH = 256
FREEZE_CONV_STACK = True
MARGIN_LOSS_ALPHA = 0.0  # 0 = regression only (matches published GGCNN)
                          # try 0.1, 0.5, 1.0 to add the margin term.

OUTPUT_PATH = Path(__file__).parent.parent / "data" / "finetuned" / "latest.pt"


def _load_starting_weights() -> GGCNN:
    """Load the latest-best GGCNN: prefer fine-tuned, fall back to Cornell."""
    model = GGCNN(input_channels=1)
    candidates = [
        OUTPUT_PATH,
        _DEMO_ROOT / "models" / "ggcnn_epoch_23_cornell",
    ]
    for p in candidates:
        if p.exists():
            try:
                sd = torch.load(str(p), map_location="cpu")
                if hasattr(sd, "state_dict"):
                    sd = sd.state_dict()
                model.load_state_dict(sd, strict=False)
                print(f"[finetune] loaded weights from {p.name}")
                return model
            except Exception as e:  # noqa: BLE001
                print(f"[finetune] failed to load {p}: {e!r}; trying next")
    print("[finetune] no weights found; starting from random init")
    return model


def _freeze_conv_stack(model: GGCNN) -> None:
    if not FREEZE_CONV_STACK:
        return
    for name, p in model.named_parameters():
        if any(name.startswith(prefix) for prefix in (
            "conv1", "conv2", "conv3", "convt1", "convt2", "convt3"
        )):
            p.requires_grad = False


class _BufferDataset(Dataset):
    def __init__(self, n: int) -> None:
        self.n = n
        self.rng = np.random.default_rng(0)
        self.rows = sample_batch(n, self.rng)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        depth = torch.from_numpy(row.depth_crop).float().unsqueeze(0)  # (1, H, W)
        # Resize to 300×300 if buffer rows are smaller (placeholder shape).
        if depth.shape[-1] < 300 or depth.shape[-2] < 300:
            depth = torch.nn.functional.pad(
                depth, (0, max(0, 300 - depth.shape[-1]), 0, max(0, 300 - depth.shape[-2])),
            )
        grasp_yx = torch.tensor(row.grasp_px_yx, dtype=torch.float32)
        angle = torch.tensor([row.grasp_angle_rad], dtype=torch.float32)
        width = torch.tensor([row.grasp_width_px / 150.0], dtype=torch.float32)
        success = torch.tensor([1.0 if row.success else 0.0], dtype=torch.float32)
        return depth, grasp_yx, angle, width, success


def _make_targets(
    grasp_yx: torch.Tensor,
    angle: torch.Tensor,
    width: torch.Tensor,
    success: torch.Tensor,
    out_h: int,
    out_w: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build dense GGCNN targets from collected grasp pixels.

    Success rows get a Gaussian positive heatmap at the executed grasp.
    Failure rows get an all-zero heatmap at the attempted point, so the
    quality head learns to suppress bad camera/pose examples.
    """
    b = grasp_yx.shape[0]
    yy = torch.arange(out_h, device=device, dtype=torch.float32).view(1, out_h, 1)
    xx = torch.arange(out_w, device=device, dtype=torch.float32).view(1, 1, out_w)
    gy = (grasp_yx[:, 0].to(device) / 300.0 * out_h).view(b, 1, 1)
    gx = (grasp_yx[:, 1].to(device) / 300.0 * out_w).view(b, 1, 1)
    valid = torch.isfinite(gy) & torch.isfinite(gx)
    gy = torch.where(valid, gy, torch.zeros_like(gy))
    gx = torch.where(valid, gx, torch.zeros_like(gx))
    sigma = max(out_h, out_w) * 0.035
    heat = torch.exp(-((yy - gy) ** 2 + (xx - gx) ** 2) / (2 * sigma ** 2))
    heat = heat.unsqueeze(1)
    success_mask = success.to(device).view(b, 1, 1, 1)
    valid_mask = valid.view(b, 1, 1, 1).float()
    pos_target = heat * success_mask * valid_mask

    ang = angle.to(device).view(b, 1, 1, 1)
    cos_target = torch.cos(2 * ang).expand(b, 1, out_h, out_w)
    sin_target = torch.sin(2 * ang).expand(b, 1, out_h, out_w)
    width_target = width.to(device).view(b, 1, 1, 1).clamp(0, 1).expand(b, 1, out_h, out_w)
    return pos_target, cos_target, sin_target, width_target, success_mask * valid_mask


def finetune() -> None:
    if not OUTPUT_PATH.parent.exists():
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_starting_weights().to(device)
    _freeze_conv_stack(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        print("[finetune] no trainable params — bailing")
        return

    optim = torch.optim.Adam(trainable, lr=LR)

    for epoch in range(EPOCHS):
        ds = _BufferDataset(n=SAMPLES_PER_EPOCH)
        if len(ds) == 0:
            print("[finetune] replay buffer empty — skipping fine-tune")
            return
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

        epoch_loss = 0.0
        n_batches = 0
        for depth, grasp_yx, angle, width, success in loader:
            depth = depth.to(device)
            pos_pred, cos_pred, sin_pred, width_pred = model(depth)
            target_pos, target_cos, target_sin, target_width, mask = _make_targets(
                grasp_yx, angle, width, success,
                pos_pred.shape[-2], pos_pred.shape[-1], device,
            )

            # Quality learns both positives and negatives; angle/width train
            # only where the grasp actually succeeded.
            pos_loss = ((pos_pred - target_pos) ** 2).mean()
            head_den = mask.sum().clamp_min(1.0)
            cos_loss = (((cos_pred - target_cos) ** 2) * mask).sum() / head_den
            sin_loss = (((sin_pred - target_sin) ** 2) * mask).sum() / head_den
            width_loss = (((width_pred - target_width) ** 2) * mask).sum() / head_den
            reg = pos_loss + 0.25 * (cos_loss + sin_loss + width_loss)

            # Margin term — placeholder; engine should fill in once
            # depth crops are properly captured by the harness.
            margin = torch.tensor(0.0, device=device)

            loss = reg + MARGIN_LOSS_ALPHA * margin
            optim.zero_grad()
            loss.backward()
            optim.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        print(f"[finetune] epoch {epoch + 1}/{EPOCHS}  loss={epoch_loss / max(n_batches, 1):.4f}")

    torch.save(model, str(OUTPUT_PATH))
    print(f"[finetune] saved model → {OUTPUT_PATH}")
