# ufactory_vision — Closed-Loop Tabletop Grasping Workflow

> **Status:** iterating · harness locked. The starting policy is the
> Cornell-pretrained `ggcnn_epoch_23_cornell` model that ships with the
> `ggcnn_grasping_demo/` library. On the live xArm 6 + ZED X Mini + G2
> gripper rig, the open-loop demo (`example/zed/run_zed_grasp.py`)
> measures roughly **50 % success** on a tabletop pick-and-place.
>
> *Goal: jointly clear `success_rate ≥ 0.85` and `mean_time_to_pick ≤ 6.0 s`
> on a locked panel of 5 objects × 20 jittered alternating-bin trials
> (100 trials per eval), running fully autonomously on a Jetson Orin
> next to the arm.*

## Hardware contract (do not edit unless physically changed)

| Component | Value |
|---|---|
| Arm | xArm 6, IP `192.168.10.214`, default reach |
| Camera | ZED X Mini, eye-in-hand, SN `51737264` |
| End effector | UFACTORY Gripper G2 (84 mm stroke, 10–50 N, position + current feedback) |
| Compute | NVIDIA Jetson Orin (arm-side) |
| Calibration | hand-eye extrinsics from `eye-in-hand-calibration` workflow (committed in `example/zed/run_zed_grasp.py`) |

## Single entry point

```
python run.py --mode {iterate|collect|finetune|eval|demo} [--n-trials N]
```

`run.py` invokes `harness.py` (single-trial wrapper around `RobotGrasp`)
and `eval.py` (deterministic 100-trial locked panel). Default `--mode
iterate` runs one full engine iteration:

1. **collect** — N=200 jittered training trials → append `(depth_crop,
   executed_pose, outcome, sensor_traces)` to `data/replay_buffer.parquet`
2. **finetune** — heads-only Adam fine-tune of GGCNN on the replay buffer
3. **eval** — 100 deterministic trials on the locked panel; aggregated
   row appended to `results.tsv`; on-disk model and code reverted to the
   prior best if the gate fails

A full iteration finishes in ≤ 90 minutes wall-clock on the Jetson.

## Headline metrics (jointly enforced)

```
success_rate     >= 0.85   on locked panel (100 trials)
mean_time_to_pick <= 6.0 s  averaged over successful trials only
```

Stretch goal: `success_rate >= 0.92` AND `mean_time_to_pick <= 4.5 s`.

`time_to_pick` is measured from `scene_ready_t` (set the moment the
harness commits to a pickup-anchor pose) to `lift_complete_t` (the
moment the gripper jaw width has been sustained for 1.0 s above the
50 mm lift height). It includes vision, planning, motion, grasp and
lift — i.e. the full perception-to-action pipeline. **Do not** measure
only from `ggcnn.predict()` onwards; that lets the engine game the
metric by skimping on perception quality.

## The locked panel

- 5 physical objects, fixed for the duration of a `panel_rev` (bumped
  manually in `poses.py` if the inventory changes; rows in `results.tsv`
  with different `panel_rev` are not directly comparable).
- 100 trials per eval. Each trial alternates the pickup anchor between
  `[300, +250, 400]` (LEFT) and `[300, -250, 400]` (RIGHT). The
  drop-off anchor is whichever bin the trial did not pick from.
- Around each anchor the eval samples a deterministic jitter:
  `Δx ∈ ±50 mm, Δy ∈ ±50 mm, Δyaw ∈ ±20°` from a fixed-seed RNG
  (`seed = 42 + panel_rev`). The 100-trial sequence is therefore
  **bitwise reproducible** for a given commit and panel revision.

## Anti-gaming rules

- The harness writes `results.tsv` rows itself; the engine must not
  edit it directly.
- The locked files (see "Editable / locked" below) define the
  measurement; modifying them invalidates the row. The harness checks
  their SHAs and refuses to run if they have been touched.
- `time_to_pick` cannot be reduced by skipping vision; the harness
  forces a fresh ZED frame at `scene_ready_t`.
- Object placement between trials is physical (gravity does it). The
  panel's effective per-object pose distribution is therefore
  randomised by the previous trial's drop. This is intentional and
  prevents over-fitting to fixed start poses.

## Results schema (`results.tsv`)

```
commit	success_rate	mean_ttp_s	attempts_per_success	pose_resid_xy_mm	width_resid_mm	grip_force_mean_mA	fail_modes_json	panel_rev	status	description
```

- `attempts_per_success` — total grasp attempts (incl. retries) divided
  by successful trials. Distinguishes "couldn't see" from "couldn't grip".
- `pose_resid_xy_mm` — distance from predicted grasp center to settled
  object centroid (from ZED depth diff before pick). Surfaces calibration
  drift.
- `width_resid_mm` — predicted grasp width minus measured jaw width
  at first contact. Surfaces width-head quality.
- `grip_force_mean_mA` — average gripper current draw during the lift
  phase, mA. Available only if `set_external_device_monitor_params(2, ·)`
  works on the deployed firmware (≥ V2.7.100); otherwise `null`.
- `fail_modes_json` — `{"miss": N, "pinch": N, "slip": N, "phantom": N,
  "collision": N, "timeout": N, "ok": N}`.
- `panel_rev` — bump in `poses.py` when objects are physically swapped.

## Status decision rule

The harness writes one of:

- `keep` — both headline metrics improved over the prior best in `results.tsv`
- `regress` — at least one headline metric got worse
- `neutral` — neither improvement nor regression beyond noise (defined as
  ±2 pp on success_rate or ±0.3 s on mean_ttp_s)
- `crash` — the run terminated abnormally

On `regress`, the engine is responsible for reverting its code change.
On `keep`, the engine commits the change.

## Editable / locked

| File | Lockstate | Why |
|---|---|---|
| `program.md` | locked | this contract |
| `run.py` | locked | dispatcher only |
| `harness.py` | locked | defines what one trial means |
| `eval.py` | locked | defines what one row means |
| `outcome_detector.py` | locked | defines what success means |
| `gripper_monitor.py` | locked | reads sensor truth |
| `poses.py` | locked | defines the panel |
| `ggcnn_grasping_demo/` | locked | the upstream demo lib |
| `policy/ggcnn_head.py` | **editable** | model wrapper, depth norm, post-proc |
| `policy/residual.py` | **editable** | optional residual head (Tier 3) |
| `training/replay_buffer.py` | **editable** | buffer impl, sampling |
| `training/finetune.py` | **editable** | training recipe |
| `training/collect.py` | **editable** | collection params |

Tier-1 hypotheses (where 80 % of the gain lives — exhaust before Tier 2):

- success-margin loss in `training/finetune.py` (penalise heatmap mass at
  failed grasp positions, not just regress to successes)
- replay-buffer sampling ratio of success:failure in
  `training/replay_buffer.py`
- depth normalisation, input crop size, output NMS in
  `policy/ggcnn_head.py`
- jitter magnitude and approach-angle sampling in `training/collect.py`

## Reference numbers (to be filled by first eval on the Jetson)

```
Cornell-pretrained baseline (no fine-tune)   : success_rate ≈ 0.50 (anecdotal)
Tier 1 plateau target                          : success_rate ≈ 0.75
Headline target                                : success_rate ≥ 0.85, mean_ttp ≤ 6.0 s
Stretch                                        : success_rate ≥ 0.92, mean_ttp ≤ 4.5 s
```

## References

- Morrison, Corke, Leitner — *Learning robust, real-time, reactive
  robotic grasping*. The original GGCNN paper this benchmark is built on.
- Mahler et al. — *Dex-Net 2.0*. Methodology for evaluating grasp
  policies on locked panels.
- xArm-Developer/xArm-Python-SDK — `set_gripper_g2_position`,
  `get_gripper_g2_position`, `set_external_device_monitor_params(2, ·)`
  for real-time gripper telemetry on TCP port 30000.
