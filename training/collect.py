"""Collection driver — EDITABLE BY ENGINE.

Runs N jittered training trials via the harness, writing each trial as
a `BufferRow` into the replay buffer.

Tier-1 hypotheses for the engine:

  - jitter envelope (currently ±50 mm xy, ±35° yaw via poses.collect_stream)
  - depth-crop size and centring (currently 300 px around predicted grasp)
  - whether to also save *failed* attempts (currently: yes — they're the
    margin-loss negatives)
  - whether to retry on failure within the same trial (currently: no)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from harness import TrialHarness
from poses import collect_stream
from training.replay_buffer import BufferRow, append

# Editable knobs
DEPTH_CROP_PX: int = 300
SAVE_FAILED_TRIALS: bool = True
COLLECT_SEED: int = 1


def collect(harness: TrialHarness, n_trials: int) -> None:
    rng_stream = collect_stream(seed=COLLECT_SEED)
    rows: list[BufferRow] = []
    t0 = time.monotonic()
    n_succ = 0
    for _ in range(n_trials):
        trial_pose = next(rng_stream)
        result = harness.run_trial(trial_pose)
        if result.success:
            n_succ += 1
        if not result.success and not SAVE_FAILED_TRIALS:
            continue
        log = result.sensor_log
        depth_crop = (
            np.asarray(log.depth_crop, dtype=np.float32)
            if log and log.depth_crop is not None
            else np.zeros((DEPTH_CROP_PX, DEPTH_CROP_PX), dtype=np.float32)
        )
        grasp_px_yx = (
            list(map(float, log.grasp_px_yx))
            if log and log.grasp_px_yx is not None
            else [float("nan"), float("nan")]
        )
        crop_origin_yx = (
            list(map(int, log.grasp_crop_origin_yx))
            if log and log.grasp_crop_origin_yx is not None
            else [0, 0]
        )
        exec_pose = [
            float(trial_pose.pickup_xyz_mm[0]),
            float(trial_pose.pickup_xyz_mm[1]),
            float(trial_pose.pickup_xyz_mm[2]),
            float(trial_pose.pickup_yaw_deg),
            float(log.grasp_width_px) if (log and log.grasp_width_px is not None) else float("nan"),
        ]
        anchor = "LEFT" if float(trial_pose.pickup_xyz_mm[1]) >= 0 else "RIGHT"
        # Positive data means the verification camera saw an object held
        # after lift. Pickup/drop scene motion is not a training label.
        train_success = result.success
        rows.append(BufferRow(
            trial_idx=trial_pose.trial_idx,
            timestamp=time.time(),
            depth_crop=depth_crop,
            grasp_px_yx=grasp_px_yx,
            grasp_angle_rad=float(log.grasp_angle_rad) if (log and log.grasp_angle_rad is not None) else float("nan"),
            grasp_width_px=float(log.grasp_width_px) if (log and log.grasp_width_px is not None) else float("nan"),
            crop_label=str(log.grasp_crop_label) if (log and log.grasp_crop_label is not None) else "none",
            crop_origin_yx=crop_origin_yx,
            exec_pose=exec_pose,
            success=train_success,
            fail_mode=result.fail_mode,
            ttp_s=result.time_to_pick_s if result.time_to_pick_s is not None else float("nan"),
            pose_resid_mm=result.pose_resid_xy_mm if result.pose_resid_xy_mm is not None else float("nan"),
            width_resid_mm=result.width_resid_mm if result.width_resid_mm is not None else float("nan"),
            grip_force_mA=result.grip_force_mean_mA if result.grip_force_mean_mA is not None else float("nan"),
            pickup_anchor=anchor,
        ))
        # Flush every 50 trials so progress survives an interruption.
        if len(rows) >= 50:
            append(rows)
            rows = []
    if rows:
        append(rows)

    elapsed = time.monotonic() - t0
    rate = (n_succ / max(n_trials, 1))
    print(f"[collect] {n_trials} trials in {elapsed:.0f}s  succ={n_succ}  rate={rate:.2f}")
