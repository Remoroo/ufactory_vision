"""Locked eval driver: deterministic panel → one results.tsv row.

Trial count = `N_OBJECTS * N_POSES_PER_OBJECT` from `poses.py`. Currently
20 (5 objects × 4 poses) for fast engine iteration; the official panel is
100 (5 × 20) and is restored by bumping `N_POSES_PER_OBJECT` back to 20.

Invoked by `run.py --mode eval`. Engine must not edit.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from harness import TrialHarness
from outcome_detector import TrialResult, aggregate
from poses import N_OBJECTS, N_POSES_PER_OBJECT, PANEL_REV, eval_panel

RESULTS_TSV_PATH = Path(__file__).parent / "results.tsv"
EVAL_LOG_DIR = Path(__file__).parent / "data" / "eval_log"


# results.tsv schema (must match the header written by run.py)
RESULTS_TSV_FIELDS = [
    "commit",
    "success_rate",
    "mean_ttp_s",
    "attempts_per_success",
    "pose_resid_xy_mm",
    "width_resid_mm",
    "grip_force_mean_mA",
    "fail_modes_json",
    "panel_rev",
    "status",
    "description",
]


def short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=Path(__file__).parent, stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:  # noqa: BLE001
        return "0000000000"


def run_eval(
    harness: TrialHarness,
    description: str,
    panel_rev: int = PANEL_REV,
    n_objects: int = N_OBJECTS,
    n_poses: int = N_POSES_PER_OBJECT,  # 4 → 20 trials per eval (was 20 → 100)
    on_trial=None,
) -> dict:
    """Run the locked panel, write one row to results.tsv, return aggregate dict.

    `on_trial(idx, total, result)` is called after every trial (UI hook).
    """
    EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    commit = short_commit()
    run_dir = EVAL_LOG_DIR / commit / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    panel = eval_panel(panel_rev=panel_rev, n_objects=n_objects, n_poses=n_poses)
    total = len(panel)
    print(f"[eval] commit={commit}  panel_rev={panel_rev}  trials={total}")

    results: list[TrialResult] = []
    t0 = time.monotonic()
    for trial_pose in panel:
        try:
            r = harness.run_trial(trial_pose)
        except KeyboardInterrupt:
            print("[eval] interrupted by user")
            break
        except Exception as e:  # noqa: BLE001
            print(f"[eval] trial {trial_pose.trial_idx} crashed: {e!r}")
            from outcome_detector import SensorLog, detect_outcome
            log = SensorLog(scene_ready_t=time.monotonic(),
                            sdk_error=f"harness: {e!r}",
                            trial_end_t=time.monotonic())
            r = detect_outcome(log)
        results.append(r)
        # Per-trial JSON for off-line analysis.
        (run_dir / f"trial_{trial_pose.trial_idx:04d}.json").write_text(
            json.dumps(
                {
                    "trial_idx": trial_pose.trial_idx,
                    "object_idx": trial_pose.object_idx,
                    "pose_idx": trial_pose.pose_idx,
                    "pickup_xyz_mm": list(map(float, trial_pose.pickup_xyz_mm)),
                    "dropoff_xyz_mm": list(map(float, trial_pose.dropoff_xyz_mm)),
                    "pickup_yaw_deg": trial_pose.pickup_yaw_deg,
                    "dropoff_yaw_deg": trial_pose.dropoff_yaw_deg,
                    "result": r.to_dict(),
                },
                default=str,
            )
        )
        if on_trial is not None:
            on_trial(trial_pose.trial_idx, total, r)
        else:
            mark = "✓" if r.success else "✗"
            print(
                f"[eval] {trial_pose.trial_idx + 1:3d}/{total}  {mark}  "
                f"{r.fail_mode:9s}  ttp={r.time_to_pick_s if r.time_to_pick_s else float('nan'):.2f}s"
            )

    elapsed = time.monotonic() - t0
    agg = aggregate(results) if results else {
        "success_rate": 0.0, "mean_ttp_s": None, "attempts_per_success": None,
        "pose_resid_xy_mm": None, "width_resid_mm": None,
        "grip_force_mean_mA": None, "fail_modes_json": "{}", "n_trials": 0,
    }

    status = _decide_status(agg)
    row = _format_row(commit=commit, agg=agg, panel_rev=panel_rev,
                      status=status, description=description)
    _append_results_tsv(row)
    print(f"[eval] done in {elapsed:.1f}s  status={status}")
    print(f"[eval] success_rate={agg['success_rate']:.3f}  "
          f"mean_ttp_s={agg['mean_ttp_s'] if agg['mean_ttp_s'] is not None else float('nan'):.2f}  "
          f"fail_modes={agg['fail_modes_json']}")
    return {"agg": agg, "status": status, "commit": commit, "panel_rev": panel_rev}


def _decide_status(agg: dict) -> str:
    """Compare against the best prior 'keep' row at the same panel_rev.
    Returns one of: keep | regress | neutral | crash.
    """
    if agg["n_trials"] == 0:
        return "crash"
    prior_best = _best_prior(panel_rev=PANEL_REV)
    if prior_best is None:
        return "keep"  # first row at this panel_rev
    sr_now = agg["success_rate"]
    sr_prev = prior_best["success_rate"]
    ttp_now = agg["mean_ttp_s"]
    ttp_prev = prior_best.get("mean_ttp_s")

    NOISE_SR = 0.02
    NOISE_TTP = 0.3

    sr_better = sr_now >= sr_prev + NOISE_SR
    sr_worse = sr_now <= sr_prev - NOISE_SR
    if ttp_now is None or ttp_prev is None:
        ttp_better = ttp_worse = False
    else:
        ttp_better = ttp_now <= ttp_prev - NOISE_TTP
        ttp_worse = ttp_now >= ttp_prev + NOISE_TTP

    if sr_worse or ttp_worse:
        return "regress"
    if sr_better and (ttp_better or ttp_now is None or ttp_prev is None or ttp_now <= ttp_prev + NOISE_TTP):
        return "keep"
    if sr_now >= sr_prev - NOISE_SR and (ttp_now is None or ttp_prev is None or ttp_now <= ttp_prev + NOISE_TTP):
        return "neutral"
    return "regress"


def _best_prior(panel_rev: int) -> Optional[dict]:
    if not RESULTS_TSV_PATH.exists():
        return None
    best = None
    with RESULTS_TSV_PATH.open() as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            cells = line.rstrip("\n").split("\t")
            if len(cells) != len(header):
                continue
            row = dict(zip(header, cells))
            if row.get("status") != "keep":
                continue
            if int(row.get("panel_rev") or -1) != panel_rev:
                continue
            try:
                sr = float(row["success_rate"])
            except (KeyError, ValueError):
                continue
            ttp = None
            try:
                ttp = float(row["mean_ttp_s"]) if row["mean_ttp_s"] not in ("", "None") else None
            except ValueError:
                ttp = None
            cand = {"success_rate": sr, "mean_ttp_s": ttp}
            if best is None or sr > best["success_rate"]:
                best = cand
    return best


def _format_row(commit: str, agg: dict, panel_rev: int,
                status: str, description: str) -> str:
    def f(v, fmt: str = "{:.4f}") -> str:
        return "" if v is None else fmt.format(v)

    fields = [
        commit,
        f(agg["success_rate"]),
        f(agg["mean_ttp_s"], "{:.2f}"),
        f(agg["attempts_per_success"], "{:.2f}"),
        f(agg["pose_resid_xy_mm"], "{:.2f}"),
        f(agg["width_resid_mm"], "{:.2f}"),
        f(agg["grip_force_mean_mA"], "{:.1f}"),
        agg["fail_modes_json"],
        str(panel_rev),
        status,
        description.replace("\t", " ").replace("\n", " "),
    ]
    return "\t".join(fields) + "\n"


def _append_results_tsv(row: str) -> None:
    if not RESULTS_TSV_PATH.exists():
        RESULTS_TSV_PATH.write_text("\t".join(RESULTS_TSV_FIELDS) + "\n")
    with RESULTS_TSV_PATH.open("a") as f:
        f.write(row)
