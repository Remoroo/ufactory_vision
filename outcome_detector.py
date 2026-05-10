"""Locked outcome detector for the ufactory_vision benchmark.

Multi-modal voting across three independent signals:

  1. Gripper jaw width trajectory     (always available)
  2. Gripper current draw at lift     (port-30000 stream, optional)
  3. ZED depth diff in pickup zone    (always available)

A trial is declared SUCCESS only when (1) and (3) both agree the object
left the bin AND was held during the 50 mm lift. Current-draw evidence
is recorded for the engine but does NOT change the gate — it would tie
the metric to firmware features that may not be present on every rig.

Failure-mode taxonomy (single label per trial):

  ok        : success
  miss      : jaws fully closed (≈ 0 mm) — gripped nothing
  pinch     : closed on something but width collapsed during lift
  slip      : held during lift, but pickup-zone wasn't emptied
  phantom   : ZED says nothing moved despite jaw-width signal
  collision : SDK reported a motion error mid-trial
  timeout   : the trial did not finish within the per-trial budget
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Thresholds (locked — these define what success means)
# ---------------------------------------------------------------------------
WIDTH_HELD_MIN_MM = 5.0           # jaw width below this at lift = "miss"
WIDTH_HELD_MAX_MM = 84.0          # G2 stroke ceiling
WIDTH_STD_HELD_MAX_MM = 2.0       # higher std during lift settle = "slip"
ZED_PICKUP_DELTA_PIXELS = 200     # below this = pickup zone unchanged
ZED_PLACE_DELTA_PIXELS = 200      # below this = place zone empty after drop
PER_TRIAL_BUDGET_S = 30.0         # exceeding = "timeout"


@dataclass
class SensorLog:
    """Everything one trial records about its physical execution.

    Used both to decide outcome AND to be persisted to the replay buffer
    for downstream training. The engine MAY read this off-disk; it must
    NOT modify how it's populated.
    """

    # Timing
    scene_ready_t: float
    grasp_predicted_t: Optional[float] = None
    contact_t: Optional[float] = None
    lift_complete_t: Optional[float] = None
    trial_end_t: Optional[float] = None

    # Gripper trajectory
    jaw_width_pre_close_mm: Optional[float] = None
    jaw_width_post_close_mm: Optional[float] = None
    jaw_width_at_lift_settle_mm: Optional[float] = None
    jaw_width_std_during_lift_mm: Optional[float] = None

    # Current draw (optional — None if port-30000 unavailable)
    current_at_close_mean_mA: Optional[float] = None
    current_at_lift_mean_mA: Optional[float] = None
    current_at_lift_max_mA: Optional[float] = None

    # ZED depth diffs
    zed_pickup_delta_pixels: Optional[int] = None
    zed_place_delta_pixels: Optional[int] = None

    # Predicted vs measured
    predicted_grasp_xy_mm: Optional[tuple[float, float]] = None
    settled_object_xy_mm: Optional[tuple[float, float]] = None
    predicted_grasp_width_mm: Optional[float] = None
    predicted_grasp_quality: Optional[float] = None

    # Counters
    grasp_attempts: int = 0  # incl. retries within one trial

    # Errors
    sdk_error: Optional[str] = None  # populated on collision / timeout

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=_json_default, indent=None)


def _json_default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"unserialisable type {type(o)}")


@dataclass
class TrialResult:
    success: bool
    fail_mode: str
    time_to_pick_s: Optional[float]
    pose_resid_xy_mm: Optional[float]
    width_resid_mm: Optional[float]
    grip_force_mean_mA: Optional[float]
    sensor_log: SensorLog = field(default_factory=lambda: None)  # type: ignore

    def to_dict(self) -> dict:
        d = {
            "success": self.success,
            "fail_mode": self.fail_mode,
            "time_to_pick_s": self.time_to_pick_s,
            "pose_resid_xy_mm": self.pose_resid_xy_mm,
            "width_resid_mm": self.width_resid_mm,
            "grip_force_mean_mA": self.grip_force_mean_mA,
        }
        if self.sensor_log is not None:
            d["sensor_log"] = json.loads(self.sensor_log.to_json())
        return d


def detect_outcome(log: SensorLog) -> TrialResult:
    """Apply the locked decision rule.

    Order of checks matters: hard errors short-circuit before metric checks
    so we don't report e.g. "miss" when the SDK actually faulted.
    """
    # --- hard errors -------------------------------------------------------
    if log.sdk_error:
        return _failed_result("collision", log)

    if log.trial_end_t is not None and log.scene_ready_t is not None:
        wall = log.trial_end_t - log.scene_ready_t
        if wall > PER_TRIAL_BUDGET_S:
            return _failed_result("timeout", log)

    # --- jaw-width-based primary signal ------------------------------------
    w = log.jaw_width_at_lift_settle_mm
    width_evidence = (
        w is not None
        and w >= WIDTH_HELD_MIN_MM
        and w <= WIDTH_HELD_MAX_MM
        and (log.jaw_width_std_during_lift_mm or 0.0) <= WIDTH_STD_HELD_MAX_MM
    )

    # --- ZED secondary signal (pickup zone emptied) ------------------------
    zed_pickup_evidence = (
        log.zed_pickup_delta_pixels is not None
        and log.zed_pickup_delta_pixels >= ZED_PICKUP_DELTA_PIXELS
    )

    # --- Failure-mode classification ---------------------------------------
    if not width_evidence:
        if w is None or w < WIDTH_HELD_MIN_MM:
            return _failed_result("miss", log)
        # Width was nonzero but the lift trace went bad.
        return _failed_result("pinch", log)

    if not zed_pickup_evidence:
        # We held something but the pickup zone is unchanged → we may have
        # bumped a different object or the depth diff is below threshold.
        return _failed_result("phantom", log)

    # ZED tertiary check (place success). If place zone never gained
    # pixels, we held all the way through transit but dropped before /
    # after the place zone — call that 'slip' for accounting.
    if (
        log.zed_place_delta_pixels is not None
        and log.zed_place_delta_pixels < ZED_PLACE_DELTA_PIXELS
    ):
        return _failed_result("slip", log)

    # --- success path ------------------------------------------------------
    return TrialResult(
        success=True,
        fail_mode="ok",
        time_to_pick_s=_time_to_pick(log),
        pose_resid_xy_mm=_pose_resid(log),
        width_resid_mm=_width_resid(log),
        grip_force_mean_mA=log.current_at_lift_mean_mA,
        sensor_log=log,
    )


def _failed_result(mode: str, log: SensorLog) -> TrialResult:
    return TrialResult(
        success=False,
        fail_mode=mode,
        time_to_pick_s=None,  # only meaningful on success
        pose_resid_xy_mm=_pose_resid(log),  # always reported when computable
        width_resid_mm=_width_resid(log),
        grip_force_mean_mA=log.current_at_lift_mean_mA,
        sensor_log=log,
    )


def _time_to_pick(log: SensorLog) -> Optional[float]:
    if log.lift_complete_t is None or log.scene_ready_t is None:
        return None
    return float(log.lift_complete_t - log.scene_ready_t)


def _pose_resid(log: SensorLog) -> Optional[float]:
    if log.predicted_grasp_xy_mm is None or log.settled_object_xy_mm is None:
        return None
    px, py = log.predicted_grasp_xy_mm
    sx, sy = log.settled_object_xy_mm
    return float(((px - sx) ** 2 + (py - sy) ** 2) ** 0.5)


def _width_resid(log: SensorLog) -> Optional[float]:
    if log.predicted_grasp_width_mm is None or log.jaw_width_post_close_mm is None:
        return None
    return float(log.predicted_grasp_width_mm - log.jaw_width_post_close_mm)


# ---------------------------------------------------------------------------
# Aggregation across many trials (used by eval.py)
# ---------------------------------------------------------------------------


def aggregate(results: list[TrialResult]) -> dict:
    """Reduce a list of trial results to one results.tsv row."""
    if not results:
        raise ValueError("aggregate() called with empty results")

    n = len(results)
    n_success = sum(1 for r in results if r.success)
    success_rate = n_success / n

    successful_ttp = [r.time_to_pick_s for r in results if r.success and r.time_to_pick_s is not None]
    mean_ttp_s = float(sum(successful_ttp) / len(successful_ttp)) if successful_ttp else None

    total_attempts = sum(r.sensor_log.grasp_attempts if r.sensor_log else 1 for r in results)
    attempts_per_success = (total_attempts / n_success) if n_success else None

    pose_resids = [r.pose_resid_xy_mm for r in results if r.pose_resid_xy_mm is not None]
    pose_resid_mean = float(sum(pose_resids) / len(pose_resids)) if pose_resids else None

    width_resids = [r.width_resid_mm for r in results if r.width_resid_mm is not None]
    width_resid_mean = float(sum(width_resids) / len(width_resids)) if width_resids else None

    forces = [r.grip_force_mean_mA for r in results if r.grip_force_mean_mA is not None]
    force_mean = float(sum(forces) / len(forces)) if forces else None

    # Fail-mode histogram
    modes = ["ok", "miss", "pinch", "slip", "phantom", "collision", "timeout"]
    histogram = {m: 0 for m in modes}
    for r in results:
        histogram[r.fail_mode] = histogram.get(r.fail_mode, 0) + 1

    return {
        "success_rate": success_rate,
        "mean_ttp_s": mean_ttp_s,
        "attempts_per_success": attempts_per_success,
        "pose_resid_xy_mm": pose_resid_mean,
        "width_resid_mm": width_resid_mean,
        "grip_force_mean_mA": force_mean,
        "fail_modes_json": json.dumps(histogram, separators=(",", ":")),
        "n_trials": n,
    }
