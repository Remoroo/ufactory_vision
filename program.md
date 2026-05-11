# ufactory_vision — Closed-Loop Tabletop Grasping Workflow

> **Status:** iterating · harness locked. The starting policy is the
> Cornell-pretrained `ggcnn_epoch_23_cornell` model that ships with the
> `ggcnn_grasping_demo/` library. On the live xArm 6 + ZED X Mini + G2
> gripper rig, the open-loop demo (`example/zed/run_zed_grasp.py`)
> measures roughly **50 % success** on a tabletop pick-and-place.
>
> *Goal: jointly clear `success_rate ≥ 0.85` and `mean_time_to_pick ≤ 6.0 s`
> on a locked panel of 5 objects × N jittered alternating-bin trials
> (currently `N_POSES_PER_OBJECT=4` → 20 trials per eval for fast engine
> iteration; the full panel is 5 × 20 = 100 trials and is restored by
> bumping `N_POSES_PER_OBJECT` back to 20 in `poses.py`), running fully
> autonomously on a Jetson Orin next to the arm.*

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
and `eval.py` (deterministic locked panel; trial count = `N_OBJECTS *
N_POSES_PER_OBJECT` from `poses.py`, currently 5 × 4 = 20). Default
`--mode iterate` runs one full engine iteration:

1. **collect** — N=200 jittered training trials → append `(depth_crop,
   executed_pose, outcome, sensor_traces)` to `data/replay_buffer.parquet`
2. **finetune** — heads-only Adam fine-tune of GGCNN on the replay buffer
3. **eval** — `N_OBJECTS * N_POSES_PER_OBJECT` deterministic trials on
   the locked panel; aggregated row appended to `results.tsv`; on-disk
   model and code reverted to the prior best if the gate fails

A full iteration finishes in ≤ 90 minutes wall-clock on the Jetson.

## Headline metrics (jointly enforced)

```
success_rate     >= 0.85   on locked panel (5 × N_POSES_PER_OBJECT trials)
mean_time_to_pick <= 6.0 s  averaged over successful trials only
```

Stretch goal: `success_rate >= 0.92` AND `mean_time_to_pick <= 4.5 s`.

`success_rate` is the percentage of trials where the object is visibly
held after the lift, divided by all trials. Drop-off/place behavior is
cleanup for the next trial and is not part of the success label.

`time_to_pick` is measured from `scene_ready_t` (set the moment the
harness commits to a pickup-anchor pose) to `lift_complete_t` (the
moment the depth-box verification image has been processed after the
50 mm lift). It includes vision, planning, motion, grasp, lift and hold
verification — i.e. the full perception-to-action pipeline. **Do not**
measure only from `ggcnn.predict()` onwards; that lets the engine game
the metric by skimping on perception quality.

Held-object verification is visual and inspectable: after the 50 mm lift,
the harness moves to a fixed inspection pose away from the pickup/drop
bins and inspects a fixed lower-middle image box where the gripper appears.
No detector or SAM mask is used for the label. The verifier counts valid
ZED points inside that box with camera-depth `z < 0.30 m`; enough near-camera
points means HELD, otherwise NOT HELD. Annotated overlays, masks of the
counted depth points and JSON stats are written to `debug_images/`, including
depth percentiles/counts so failed masks are diagnosable.

## The locked panel

- 5 physical objects, fixed for the duration of a `panel_rev` (bumped
  manually in `poses.py` if the inventory **or** the panel envelope —
  anchors / jitter / z heights — changes; rows in `results.tsv` with
  different `panel_rev` are not directly comparable).
- `5 * N_POSES_PER_OBJECT` trials per eval (currently 20; 100 when
  `N_POSES_PER_OBJECT=20`). Each trial alternates the pickup anchor
  between `[300, +150, 250]` (LEFT) and `[300, -150, 250]` (RIGHT) at
  `panel_rev=3`. The drop-off anchor is whichever bin the trial did not
  pick from. The release height itself is overridden in
  `harness.py:DROPOFF_Z_MM = 150 mm` (decoupled from the anchor z) so
  objects fall ~100 mm onto the table at place rather than ~250 mm —
  this keeps the loop's "objects stay pickable" invariant.
- Around each anchor the eval samples a deterministic jitter:
  `Δx ∈ ±80 mm, Δy ∈ ±100 mm, Δyaw ∈ ±30°` (`panel_rev=3`) from a
  fixed-seed RNG (`seed = 42 + panel_rev * 1000`). Because the panel
  iterates `pose_idx` in the outer loop, the first 20 trials of any
  `N_POSES_PER_OBJECT >= 4` panel are bitwise-identical, so a 20-trial
  row is comparable to the head of a future 100-trial row at the same
  `panel_rev`.
- Older `panel_rev` histories (rev 1 anchors at z=400 / jitter ±50/±20°,
  rev 2 anchors at z=300 / jitter ±100/±150 with release tied to anchor
  z) are retained in `poses.py:PANEL_REV_HISTORY` so old `results.tsv`
  rows remain interpretable.

## Anti-gaming rules

- The harness writes `results.tsv` rows itself; the engine must not
  edit it directly.
- The locked files (see "Editable / locked" below) define the
  measurement; modifying them invalidates the row. The harness checks
  their SHAs and refuses to run if they have been touched.
- `time_to_pick` cannot be reduced by skipping vision; the harness
  forces a fresh ZED frame at `scene_ready_t`.
- Object placement between trials is physical cleanup after a verified
  hold. Cleanup is allowed to randomise the next start pose, but it does
  not change the success label for the current trial.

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
| `verification.py` | locked | depth-box held-object oracle and debug artifacts |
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
