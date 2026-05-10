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
from poses import LEFT_ANCHOR_MM, collect_stream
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
        # Build a depth-crop placeholder. The harness doesn't currently
        # expose the depth crop directly; we record a tiny synthetic
        # 1×1 placeholder when missing so the buffer schema stays valid.
        # Engine: extend the harness sensor log to capture the actual
        # 300×300 crop when needed.
        depth_crop = np.zeros((DEPTH_CROP_PX, DEPTH_CROP_PX), dtype=np.float32)

        log = result.sensor_log
        exec_pose = [
            float(trial_pose.pickup_xyz_mm[0]),
            float(trial_pose.pickup_xyz_mm[1]),
            float(trial_pose.pickup_xyz_mm[2]),
            float(trial_pose.pickup_yaw_deg),
            float(log.predicted_grasp_width_mm) if (log and log.predicted_grasp_width_mm is not None) else float("nan"),
        ]
        anchor = "LEFT" if np.allclose(
            trial_pose.pickup_xyz_mm[1], LEFT_ANCHOR_MM[1], atol=1e-3
        ) else "RIGHT"
        rows.append(BufferRow(
            trial_idx=trial_pose.trial_idx,
            timestamp=time.time(),
            depth_crop=depth_crop,
            exec_pose=exec_pose,
            success=result.success,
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
