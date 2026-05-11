"""Single-trial harness for the ufactory_vision benchmark.

Wraps the existing demo classes (`ZedCamera`, `TorchGGCNN`, `RobotGrasp`)
without modifying them, plus the `GripperMonitor` for telemetry. One
call to `TrialHarness.run_trial(trial_pose)` executes one full
(pick, lift, move, place) cycle and returns a `TrialResult`.

Locked file. Engine must not edit. Editing this file invalidates the
contract for `results.tsv`.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from queue import Queue, Empty
from typing import Optional

import numpy as np

# The existing demo lib lives next door. Add its package root to sys.path
# so its internal relative imports continue to resolve.
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEMO_ROOT = os.path.join(_HERE, "ggcnn_grasping_demo")
if _DEMO_ROOT not in sys.path:
    sys.path.insert(0, _DEMO_ROOT)

# Hardware-side imports (pyzed, xarm SDK) are deferred to `setup()` so this
# module can be loaded on a dev machine without those binary deps installed.
ZedCamera = None  # type: ignore[assignment]
TorchGGCNN = None  # type: ignore[assignment]
RobotGrasp = None  # type: ignore[assignment]
GripperMonitor = None  # type: ignore[assignment]
GripperTrace = None  # type: ignore[assignment]
XArmAPI = None  # type: ignore[assignment]


def _lazy_import_hardware() -> None:
    """Import demo lib + gripper monitor lazily.

    Raises ImportError on machines without the ZED Python SDK installed
    (`pyzed.sl`) — but only when called from `TrialHarness.setup()`.
    """
    global ZedCamera, TorchGGCNN, RobotGrasp, GripperMonitor, GripperTrace, XArmAPI
    if ZedCamera is not None:
        return
    from camera.zed_camera import ZedCamera as _ZedCamera
    from grasp.ggcnn_torch import TorchGGCNN as _TorchGGCNN
    from grasp.robot_grasp import RobotGrasp as _RobotGrasp
    from gripper_monitor import GripperMonitor as _GripperMonitor, GripperTrace as _GripperTrace
    from xarm.wrapper import XArmAPI as _XArmAPI
    ZedCamera = _ZedCamera
    TorchGGCNN = _TorchGGCNN
    RobotGrasp = _RobotGrasp
    GripperMonitor = _GripperMonitor
    GripperTrace = _GripperTrace
    XArmAPI = _XArmAPI


from outcome_detector import (  # noqa: E402
    SensorLog,
    TrialResult,
    detect_outcome,
)
from poses import TrialPose  # noqa: E402
from verification import DepthBoxVerifier, VerificationResult  # noqa: E402

# ---------------------------------------------------------------------------
# Defaults from the existing run_zed_grasp.py — kept identical so the
# baseline behaviour is unchanged when this harness drives it.
# ---------------------------------------------------------------------------
DEFAULT_ROBOT_IP = "192.168.10.214"
DEFAULT_CAMERA_SN = 51737264
DEFAULT_DEPTH_MODE = "NEURAL_PLUS"
DEFAULT_FPS = 30
DEFAULT_CONFIDENCE = 60

DETECT_Z_MM = 250  # observation hover height (matches poses.py panel_rev=3 anchors).
                   # Trial-pose XYZ overrides this at runtime via run_trial,
                   # but the value still feeds _grasp_config() so the FSM's
                   # initial detect pose AND lift_height (detect_z + 50) are
                   # set correctly at __init__ time. Lowered from rev-2's
                   # 300 mm so:
                   #   1. camera is closer to the bin → sharper depth,
                   #      fewer noisy peripheral peaks in the multi-crop;
                   #   2. lift_height drops to 300 mm (from 350) so the
                   #      in-transit altitude isn't wastefully high;
                   #   3. pre-pick descent shortens by ~50 mm → ~1 s saved
                   #      per pick on the success path.
LIFT_OFFSET_Z_MM = 50
GRIPPER_Z_MM = 15
GRASPING_MIN_Z_MM = -10

# Drop-off release height — DECOUPLED from the observation hover. The FSM
# inside robot_grasp.py reads release height from `release_xyz[2]`, which
# we override per-trial in run_trial so that:
#   - the camera-observation step still runs at DETECT_Z_MM (250) for a
#     good top-down view of the bin;
#   - but the gripper releases the object only 150 mm above the table
#     instead of 250 mm — objects fall ~100 mm, bounce minimally, and
#     stay inside the next trial's pickup envelope. With the rev-2
#     setup (release at 300 mm) objects regularly bounced past the
#     GRASPING_RANGE limits and the loop went idle on later trials
#     because the bin was empty (see terminals/1.txt rev-2 eval logs).
# 150 mm comfortably clears any rev-2/3 panel object (≤ 80 mm tall) plus
# the 15 mm gripper offset, so the gripper itself never touches the
# table at release.
DROPOFF_Z_MM = 150
HELD_VERIFY_PAUSE_S = 0.35
VERIFY_POSE_MM = (250.0, 0.0, 350.0)
# OPEN_LOOP_HEIGHT_MM gates which branch ggcnn_torch.py:get_grasp_img runs:
#   robot_z > open_loop_height   -> stateless argmax+threshold (line 282)
#   robot_z <= open_loop_height  -> closed-loop _peak_local_max + prev_mp tracking
# We deliberately want the stateless branch during eval observation because
# the harness's multi-crop scan (`_get_grasp_multi_crop`) calls get_grasp_img
# back-to-back on different sub-windows, and the closed-loop branch's
# `self.prev_mp` would clobber across those calls. With observation
# z = DETECT_Z_MM = 250 mm and threshold = 200 mm, robot_z (0.25 m) >
# open_loop_height (0.20 m) so we always take the stateless path. (Demo
# mode uses its own constants from run_zed_grasp.py and is unaffected.)
OPEN_LOOP_HEIGHT_MM = 200

# GRASPING_RANGE bounds the world-frame xy that RobotGrasp will command in
# response to a GGCNN prediction. We size it to the camera's actual view
# envelope, NOT just the trial-pickup envelope, because the ZED camera is
# offset +87 mm in +x from the flange (HANDEYE_T) → when the EEF hovers at
# pickup_xyz the camera sees ~+450 mm in world-x, and clamping to the bin
# anchor would reject every legitimate prediction for the LEFT/RIGHT bin.
# The kinematic-singularity recovery path (`_ensure_robot_alive`) catches
# the rare corner-of-reach failure that this wider envelope re-admits.
GRASPING_RANGE = [150, 525, -400, 400]

# Reject GGCNN candidates whose camera-frame XY is farther than this from
# the camera principal axis. The bin envelope is 200x200 mm (rev-2 anchor
# + ±100 mm jitter), so anything beyond ~150 mm in either cam-frame axis
# is almost certainly a) the OTHER bin (the bins sit ~300 mm apart in y),
# b) workspace clutter past the table edge, or c) a noise blob from the
# robot base or cables. Empirically (terminals/1.txt:71-141) the
# multi-crop scan was producing predictions at cam.y ≈ -230 mm that
# translated to world targets +300 mm away from the EEF and out of arm
# reach; the FSM dispatched the goal, kinematic IK silently rejected it,
# and the arm sat at hover until the 30 s cycle budget expired.
MAX_CAM_XY_M = 0.15

# Hover-stall fast-timeout: if pre-pick (FSM hasn't entered pick branch)
# AND the arm hasn't moved by more than HOVER_STALL_THRESHOLD_MM in any
# axis for HOVER_STALL_S seconds, declare the trial a fast timeout. This
# catches:
#   - "no in-bin grasp candidate found across all crops" (queue stays
#     empty, FSM never commits, arm idles at hover)
#   - "FSM accepted a goal pose but kinematic IK rejected it"
#     (TARGET IS OVER RANGE) — silent dead-end for the FSM
# In the success path the FSM starts moving the arm within ~1 s of the
# first prediction (set_position → up to z=380 at speed=100, then descent
# at speed=50), so the arm is *continuously* moving through pre-pick and
# `last_moved_t` updates every ~150 ms. A genuine stall therefore only
# happens when the FSM gets no in-range goal at all. 2 s is well below
# any pre-pick motion gap, so this fires only on real dead-ends.
HOVER_STALL_S = 2.0
HOVER_STALL_THRESHOLD_MM = 5.0

# If we do time out after a committed pick/place sequence, wait for the
# FSM to come back idle before returning from run_trial. This prevents the
# next trial from observing while the previous trial is still placing or
# returning, which was the root cause of "stale bin" frames.
FSM_DRAIN_TIMEOUT_S = 16.0


class TrialHarness:
    def __init__(
        self,
        policy_loader,
        robot_ip: str = DEFAULT_ROBOT_IP,
        camera_sn: int = DEFAULT_CAMERA_SN,
        handeye_calib: Optional[dict] = None,
        depth_mode: str = DEFAULT_DEPTH_MODE,
        fps: int = DEFAULT_FPS,
        confidence: int = DEFAULT_CONFIDENCE,
        dry_run: bool = False,
    ) -> None:
        """
        :param policy_loader: zero-arg callable returning a `GGCNNPolicy`
            (see policy/ggcnn_head.py). The harness asks for one fresh
            policy instance per trial so the engine's edits to the
            policy module take effect on a `python run.py` boundary.
        :param handeye_calib: optional dict
            ``{"R": (3,3) ndarray, "t": (3,) ndarray, "direction": str}``
            overriding the demo's bundled calibration. Default = use the
            calibration baked into `example/zed/run_zed_grasp.py`.
        :param dry_run: if True, skip all hardware connections; emit a
            synthetic SensorLog. Lets the engine exercise the plumbing
            on a Jetson with no arm attached.
        """
        self.policy_loader = policy_loader
        self.robot_ip = robot_ip
        self.camera_sn = camera_sn
        self.handeye_calib = handeye_calib
        self.depth_mode = depth_mode
        self.fps = fps
        self.confidence = confidence
        self.dry_run = dry_run

        self.camera: Optional[ZedCamera] = None
        self.ggcnn: Optional[TorchGGCNN] = None
        self.robot: Optional[RobotGrasp] = None
        self.arm = None
        self.gripper: Optional[GripperMonitor] = None
        self.verifier: Optional[DepthBoxVerifier] = None

        self._depth_img_que: Queue = Queue(1)
        self._ggcnn_cmd_que: Queue = Queue(1)
        # Per-trial counter: which scan crop produced each accepted GGCNN
        # candidate. Reset by run_trial. Surfaces in _log_trial_summary so
        # the operator can see where on the image the picks are coming
        # from across the panel ("center=80,e=12,nw=4" etc.).
        self._trial_crop_hits: dict[str, int] = {}
        self._last_grasp_sample: Optional[dict] = None
        # Per-trial counter: how many GGCNN candidates were rejected as
        # off-bin (cam-frame xy outside MAX_CAM_XY_M). High counts are a
        # smoking gun for "the model keeps locking onto the OTHER bin"
        # and the trial fails fast via the hover-stall timeout instead
        # of dispatching unreachable goals to the FSM.
        self._trial_off_bin: int = 0

    # -----------------------------------------------------------------
    # lifecycle
    # -----------------------------------------------------------------

    def setup(self) -> None:
        if self.dry_run:
            return
        _lazy_import_hardware()

        self.camera = ZedCamera(
            serial_number=self.camera_sn,
            fps=self.fps,
            depth_mode=self.depth_mode,
            confidence_threshold=self.confidence,
        )
        color_intrin, depth_intrin = self.camera.get_intrinsics()
        depth_cam_K = np.array([
            [depth_intrin.fx, 0, depth_intrin.ppx],
            [0, depth_intrin.fy, depth_intrin.ppy],
            [0, 0, 1],
        ])
        self._depth_cam_K = depth_cam_K

        ggcnn_config = {
            "MODEL_FILE": self.policy_loader().model_path,
            "OPEN_LOOP_HEIGHT": OPEN_LOOP_HEIGHT_MM,
            "GGCNN_IN_THREAD": False,
            "DEPTH_CAM_K": depth_cam_K,
            "QUALITY_THRESHOLD": self.policy_loader().quality_threshold,
        }
        self.ggcnn = TorchGGCNN(ggcnn_config, self._depth_img_que, self._ggcnn_cmd_que)
        self.verifier = DepthBoxVerifier(debug_dir=Path(_HERE) / "debug_images")
        time.sleep(1.0)

        # Pre-flight: clear any latched errors/warnings on the controller before
        # `RobotGrasp.__init__` runs `motion_enable(True)`. Without this, a
        # Ctrl+C in a previous session leaves the arm in an error state and
        # `motion_enable` returns "not ready", silently disabling motion for
        # the rest of the run (every trial then times out).
        self._preflight_clear_arm()

        # Simple synchronous eval controller. Do not start RobotGrasp: its
        # background FSM/threads made the eval impossible to reason about.
        self._spawn_arm_and_gripper()

    def _grasp_config(self) -> dict:
        return {
            "GRASPING_RANGE": GRASPING_RANGE,
            "DETECT_XYZ": [300, +250, DETECT_Z_MM],
            "RELEASE_XYZ": [300, -250, DETECT_Z_MM],
            "LIFT_OFFSET_Z": LIFT_OFFSET_Z_MM,
            "GRIPPER_Z_MM": GRIPPER_Z_MM,
            "GRASPING_MIN_Z": GRASPING_MIN_Z_MM,
            # Valid rev-3 detections are often 220-260 mm from the depth
            # camera at the 250 mm hover. The old 250 mm gate rejected
            # real detections at 221/242/247 mm, causing RobotGrasp to
            # evaluate an empty pose averager and emit bogus targets like
            # [0, 0, 15]. Keep this below the expected object distance.
            "MIN_RESULT_Z_MM": 150,
            "LOCK_RPY": True,
        }

    def _spawn_arm_and_gripper(self) -> None:
        """Create one direct XArmAPI connection for synchronous eval.

        No RobotGrasp threads, no background FSM, no command queue consumer.
        The harness owns every move and waits for completion before the next
        line of code runs.
        """
        self.arm = XArmAPI(self.robot_ip, report_type="real")
        self.arm.motion_enable(True)
        self.arm.clean_warn()
        self.arm.clean_error()
        self.arm.set_mode(0)
        self.arm.set_state(0)
        self.gripper = GripperMonitor(self.arm, self.robot_ip)
        self.gripper.start()

    def _preflight_clear_arm(self) -> None:
        """Open a transient SDK connection to clear latched errors/warns and
        bring the controller to (mode=0, state=0) before RobotGrasp connects.
        Safe to call repeatedly; logs once on failure but doesn't raise so
        the harness still attempts the run.
        """
        try:
            from xarm.wrapper import XArmAPI
        except Exception as e:  # noqa: BLE001
            print(f"[harness] preflight: cannot import xarm SDK: {e!r}")
            return
        arm = None
        try:
            arm = XArmAPI(self.robot_ip)
            arm.motion_enable(True)
            arm.clean_warn()
            arm.clean_error()
            arm.motion_enable(True)
            arm.set_mode(0)
            arm.set_state(0)
            print("[harness] preflight: arm errors cleared, mode=0, state=0")
        except Exception as e:  # noqa: BLE001
            print(f"[harness] preflight clear failed: {e!r}")
        finally:
            if arm is not None:
                try:
                    arm.disconnect()
                except Exception:  # noqa: BLE001
                    pass
        # Grace period so the controller's previous client slot fully releases
        # before RobotGrasp opens its own connection.
        time.sleep(0.5)

    def _ensure_robot_alive(self) -> None:
        """Verify the direct arm connection has no latched controller error."""
        arm = self.arm
        if arm is not None:
            try:
                err = int(getattr(arm, "error_code", 0) or 0)
                connected = bool(getattr(arm, "connected", True))
            except Exception:  # noqa: BLE001
                err = 0
                connected = False
            if connected and err == 0:
                return
            print(f"[harness] arm not ready (connected={connected}, error={err}); reconnecting")

        # Detach gripper monitor (binds to the old arm reference).
        if self.gripper is not None:
            try:
                self.gripper.stop()
            except Exception:  # noqa: BLE001
                pass
            self.gripper = None

        if self.arm is not None:
            try:
                self.arm.disconnect()
            except Exception:  # noqa: BLE001
                pass
            self.arm = None

        # Drop stale predictions.
        while not self._ggcnn_cmd_que.empty():
            try:
                self._ggcnn_cmd_que.get_nowait()
            except Empty:
                break

        # Clear errors via a transient SDK conn (same path as cold start) and
        # then bring up a fresh direct arm + GripperMonitor.
        self._preflight_clear_arm()
        self._spawn_arm_and_gripper()

    def shutdown(self) -> None:
        if self.gripper is not None:
            self.gripper.stop()
            self.gripper = None
        if self.camera is not None:
            try:
                self.camera.stop()
            finally:
                self.camera = None
        if self.arm is not None:
            try:
                self.arm.disconnect()
            except Exception:  # noqa: BLE001
                pass
            self.arm = None

    # -----------------------------------------------------------------
    # core: run one trial
    # -----------------------------------------------------------------

    def run_trial(self, trial_pose: TrialPose) -> TrialResult:
        if self.dry_run:
            return self._run_trial_dry(trial_pose)

        if self.arm is None or self.camera is None or self.gripper is None:
            raise RuntimeError("TrialHarness.setup() must be called first")

        return self._run_trial_sync(trial_pose)

    def _run_trial_sync(self, trial_pose: TrialPose) -> TrialResult:
        """Dead-simple synchronous eval trial.

        One owner, one thread, one command sequence:
          observe -> predict -> transform -> validate -> pick -> place.
        """
        assert self.arm is not None
        assert self.camera is not None
        assert self.gripper is not None

        # If a prior trial latched a controller error (e.g. error 21 Kinematic
        # Error from a corner-of-reach lift) RobotGrasp's threads have all
        # exited and arm.disconnect() has fired — the rest of the run would
        # be silently dead. Re-spawn the controller stack here so that the
        # 100-trial panel degrades to per-trial timeouts instead.
        self._ensure_robot_alive()
        assert self.arm is not None

        idx = trial_pose.trial_idx
        px, py, pz = (float(v) for v in trial_pose.pickup_xyz_mm)
        dx, dy, dz = (float(v) for v in trial_pose.dropoff_xyz_mm)
        print(
            f"[trial {idx:3d}] START pick_bin=({px:+.0f},{py:+.0f},{pz:.0f}) "
            f"drop_bin=({dx:+.0f},{dy:+.0f},{DROPOFF_Z_MM:.0f})"
        )

        log = SensorLog(scene_ready_t=time.monotonic())
        # Reset per-trial scan-crop hit / off-bin counters.
        self._trial_crop_hits = {}
        self._trial_off_bin = 0
        self._last_grasp_sample = None

        try:
            r = self._execute_sync_trial(trial_pose, log, idx)
        except Exception as e:  # noqa: BLE001
            log.sdk_error = f"sync: {e!r}"
            log.trial_end_t = time.monotonic()
            r = detect_outcome(log)
        self._log_trial_summary(idx, log, r)
        return r

    def _execute_sync_trial(self, trial_pose: TrialPose, log: SensorLog, idx: int) -> TrialResult:
        assert self.arm is not None
        assert self.camera is not None
        assert self.gripper is not None

        px, py, pz = (float(v) for v in trial_pose.pickup_xyz_mm)
        dx, dy, _ = (float(v) for v in trial_pose.dropoff_xyz_mm)
        lift_z = pz + LIFT_OFFSET_Z_MM

        print(f"[trial {idx:3d}] MOVE observe -> ({px:+.0f},{py:+.0f},{pz:.0f})")
        self._arm_ready()
        self._move_xyz(px, py, pz, speed=200)

        print("[trial %3d] OPEN gripper" % idx)
        self.arm.set_gripper_position(800, wait=True)
        log.jaw_width_pre_close_mm = self.gripper.read().position_mm

        verify_baseline_color = None
        verify_baseline_depth = None
        vx, vy, vz = VERIFY_POSE_MM
        try:
            print(f"[trial {idx:3d}] MOVE verify baseline -> ({vx:+.0f},{vy:+.0f},{vz:.0f})")
            self._move_xyz(vx, vy, vz, speed=200)
            verify_baseline_color, verify_baseline_depth = self.camera.get_images()
            print(f"[trial {idx:3d}] RETURN observe -> ({px:+.0f},{py:+.0f},{pz:.0f})")
            self._move_xyz(px, py, pz, speed=200)
        except Exception as e:  # noqa: BLE001
            print(f"[trial {idx:3d}] VERIFY baseline failed: {e!r}")

        log.scene_ready_t = time.monotonic()

        print(f"[trial {idx:3d}] IMAGE capture at observe pose")
        _, depth = self.camera.get_images()
        zed_pre_pickup = self._snapshot_zone(depth, side="pickup", trial_pose=trial_pose)
        zed_pre_place = self._snapshot_zone(depth, side="dropoff", trial_pose=trial_pose)

        intrin = self.camera.get_intrinsics()[1]
        depth_cam_K = np.array([
            [intrin.fx, 0, intrin.ppx],
            [0, intrin.fy, intrin.ppy],
            [0, 0, 1],
        ])
        eef_pose_m = self._get_arm_pose_m()
        result, crop_label = self._get_grasp_multi_crop(depth, depth_cam_K, eef_pose_m[2])
        log.grasp_attempts = 1
        log.grasp_predicted_t = time.monotonic()

        if result is None:
            setattr(log, "harness_reason", f"no object found (off_bin={self._trial_off_bin})")
            print(f"[trial {idx:3d}] NO OBJECT found in allowed crops  rejects={self._trial_off_bin}")
            log.trial_end_t = time.monotonic()
            return detect_outcome(log)

        gx, gy, gz, gang, gwidth, _ = result
        if crop_label:
            self._trial_crop_hits[crop_label] = self._trial_crop_hits.get(crop_label, 0) + 1
        target = self._camera_grasp_to_world(eef_pose_m, result)
        tx, ty, tz, yaw_deg = target
        grasp_z = max(float(tz + GRIPPER_Z_MM), float(GRASPING_MIN_Z_MM))
        log.predicted_grasp_xy_mm = (float(tx), float(ty))
        log.predicted_grasp_width_mm = None
        if self._last_grasp_sample is not None:
            log.depth_crop = self._last_grasp_sample["depth_crop"]
            log.grasp_px_yx = self._last_grasp_sample["grasp_px_yx"]
            log.grasp_angle_rad = float(gang)
            log.grasp_width_px = float(gwidth)
            log.grasp_crop_label = crop_label
            log.grasp_crop_origin_yx = self._last_grasp_sample["crop_origin_yx"]

        print(
            f"[trial {idx:3d}] FOUND object crop={crop_label} "
            f"cam=({gx*1000:+.0f},{gy*1000:+.0f},{gz*1000:.0f})mm "
            f"width={gwidth:.1f}px angle={np.degrees(gang):+.0f}deg"
        )
        print(
            f"[trial {idx:3d}] TARGET world=({tx:+.0f},{ty:+.0f},{grasp_z:.0f}) "
            f"yaw={yaw_deg:+.0f}deg"
        )

        if not (GRASPING_RANGE[0] <= tx <= GRASPING_RANGE[1] and GRASPING_RANGE[2] <= ty <= GRASPING_RANGE[3]):
            setattr(log, "harness_reason", "target unreachable")
            print(
                f"[trial {idx:3d}] SKIP unreachable target "
                f"world=({tx:+.0f},{ty:+.0f}) allowed_x={GRASPING_RANGE[:2]} "
                f"allowed_y={GRASPING_RANGE[2:]}"
            )
            log.trial_end_t = time.monotonic()
            return detect_outcome(log)

        print(f"[trial {idx:3d}] MOVE above target -> ({tx:+.0f},{ty:+.0f},{lift_z:.0f})")
        self._move_xyz(tx, ty, lift_z, speed=200)

        print(f"[trial {idx:3d}] MOVE down to grasp -> ({tx:+.0f},{ty:+.0f},{grasp_z:.0f})")
        self._move_xyz(tx, ty, grasp_z, speed=60)

        print(f"[trial {idx:3d}] CLOSE gripper")
        log.contact_t = time.monotonic()
        self.arm.set_gripper_position(0, wait=True)
        time.sleep(0.2)
        close_w = self._read_gripper_position_direct()
        log.jaw_width_post_close_mm = close_w
        print(f"[trial {idx:3d}] GRIP width_after_close={close_w if close_w is not None else 'read-failed'}")

        print(f"[trial {idx:3d}] LIFT -> z={lift_z:.0f}")
        self._move_xyz(tx, ty, lift_z, speed=150)
        time.sleep(0.3)
        lift_w = self._read_gripper_position_direct()
        if lift_w is not None:
            log.jaw_width_at_lift_settle_mm = lift_w
            log.jaw_width_std_during_lift_mm = 0.0

        print(f"[trial {idx:3d}] MOVE verify pose -> ({vx:+.0f},{vy:+.0f},{vz:.0f})")
        self._move_xyz(vx, vy, vz, speed=200)
        print(f"[trial {idx:3d}] VERIFY held pause/image")
        time.sleep(HELD_VERIFY_PAUSE_S)
        try:
            assert self.verifier is not None
            hold_color, hold_depth = self.camera.get_images()
            verify_pose_m = self._get_arm_pose_m()
            depth_to_base = self._depth_to_base_matrix(verify_pose_m)
            verification = self.verifier.verify(
                color_bgr=hold_color,
                depth_m=hold_depth,
                intrinsics=depth_cam_K,
                trial_idx=idx,
                depth_to_base=depth_to_base,
                tcp_xyz_m=np.asarray(verify_pose_m[:3], dtype=np.float64),
                baseline_color_bgr=verify_baseline_color,
                baseline_depth_m=verify_baseline_depth,
            )
            self._copy_verification_to_log(log, verification)
            selected = verification.selected
            center_s = (
                f"({selected.center_xyz_m[0]:+.3f},"
                f"{selected.center_xyz_m[1]:+.3f},"
                f"{selected.center_xyz_m[2]:+.3f})m"
                if selected is not None
                else "—"
            )
            volume_s = (
                f"{selected.bbox_volume_m3 * 1e6:.1f}cm3"
                if selected is not None
                else "—"
            )
            held_s = "\033[32mHELD\033[0m" if verification.success else "\033[31mNOT HELD\033[0m"
            print(
                f"[trial {idx:3d}] VERIFY {held_s} objects={verification.object_count} "
                f"reason={verification.reason} center={center_s} "
                f"volume={volume_s} debug={verification.overlay_path}"
            )
        except Exception as e:  # noqa: BLE001
            print(f"[trial {idx:3d}] VERIFY image failed: {e!r}")
        log.lift_complete_t = time.monotonic()

        if not detect_outcome(log).success:
            setattr(log, "harness_reason", "not held after lift")
            print(f"[trial {idx:3d}] NOT HELD -> skip drop, open and return observe")
            self.arm.set_gripper_position(800, wait=True)
            self._move_xyz(px, py, pz, speed=200)
            log.trial_end_t = time.monotonic()
            return detect_outcome(log)

        print(f"[trial {idx:3d}] MOVE drop -> ({dx:+.0f},{dy:+.0f},{lift_z:.0f})")
        self._move_xyz(dx, dy, lift_z, speed=200)
        print(f"[trial {idx:3d}] LOWER drop -> ({dx:+.0f},{dy:+.0f},{DROPOFF_Z_MM:.0f})")
        self._move_xyz(dx, dy, DROPOFF_Z_MM, speed=120)
        print(f"[trial {idx:3d}] OPEN release")
        self.arm.set_gripper_position(800, wait=True)

        print(f"[trial {idx:3d}] RETURN observe -> ({px:+.0f},{py:+.0f},{pz:.0f})")
        self._move_xyz(dx, dy, lift_z, speed=150)
        self._move_xyz(px, py, pz, speed=200)

        try:
            _, depth_post = self.camera.get_images()
            log.zed_pickup_delta_pixels = self._diff_pixels(
                zed_pre_pickup,
                self._snapshot_zone(depth_post, side="pickup", trial_pose=trial_pose),
                side="pickup",
                trial_pose=trial_pose,
            )
            log.zed_place_delta_pixels = self._diff_pixels(
                zed_pre_place,
                self._snapshot_zone(depth_post, side="dropoff", trial_pose=trial_pose),
                side="dropoff",
                trial_pose=trial_pose,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[trial {idx:3d}] ZED diff failed: {e!r}")

        log.trial_end_t = time.monotonic()
        return detect_outcome(log)

    def _arm_ready(self) -> None:
        assert self.arm is not None
        self.arm.motion_enable(True)
        self.arm.set_mode(0)
        self.arm.set_state(0)

    def _move_xyz(self, x: float, y: float, z: float, speed: float) -> None:
        assert self.arm is not None
        code = self.arm.set_position(
            x=float(x), y=float(y), z=float(z),
            roll=180, pitch=0, yaw=0,
            speed=float(speed), acc=1000, wait=True,
        )
        if code not in (0, None):
            raise RuntimeError(f"set_position returned {code} for ({x:.1f},{y:.1f},{z:.1f})")

    def _get_arm_pose_m(self) -> list[float]:
        assert self.arm is not None
        ret, p = self.arm.get_position(is_radian=True)
        if ret != 0 or p is None or len(p) < 6:
            raise RuntimeError(f"get_position failed ret={ret} pos={p}")
        return [p[0] * 0.001, p[1] * 0.001, p[2] * 0.001, p[3], p[4], p[5]]

    @staticmethod
    def _copy_verification_to_log(log: SensorLog, verification: VerificationResult) -> None:
        log.verification_object_count = int(verification.object_count)
        log.verification_debug_image = verification.overlay_path
        log.verification_reason = verification.reason
        selected = verification.selected
        if selected is None:
            return
        log.verification_mask_area_px = selected.mask_area_px
        log.verification_valid_points = selected.valid_points
        center_xyz = selected.center_base_xyz_m or selected.center_xyz_m
        size_xyz = selected.size_base_xyz_m or selected.size_xyz_m
        log.verification_center_xyz_m = tuple(float(v) for v in center_xyz)
        log.verification_size_xyz_m = tuple(float(v) for v in size_xyz)
        log.verification_volume_m3 = float(selected.bbox_volume_m3)

    def _depth_to_base_matrix(self, eef_pose_m: list[float]) -> np.ndarray:
        from grasp.helpers.matrix_funcs import euler2mat

        euler_opt = self._build_euler_opt()
        return np.asarray(
            euler2mat(eef_pose_m)
            * euler2mat(euler_opt["EULER_EEF_TO_COLOR_OPT"])
            * euler2mat(euler_opt["EULER_COLOR_TO_DEPTH_OPT"]),
            dtype=np.float64,
        )

    def _camera_grasp_to_world(self, eef_pose_m: list[float], result: list) -> tuple[float, float, float, float]:
        from grasp.helpers.matrix_funcs import convert_pose, euler2mat

        gx, gy, gz, gang, *_ = result
        euler_opt = self._build_euler_opt()
        gp = [float(gx), float(gy), float(gz), 0, 0, -1 * float(gang)]
        mat_depth_in_base = (
            euler2mat(eef_pose_m)
            * euler2mat(euler_opt["EULER_EEF_TO_COLOR_OPT"])
            * euler2mat(euler_opt["EULER_COLOR_TO_DEPTH_OPT"])
        )
        gp_base = convert_pose(gp, mat_depth_in_base)
        yaw = gp_base[5]
        if yaw < -np.pi:
            yaw += np.pi
        elif yaw > 0:
            yaw -= np.pi
        return (
            float(gp_base[0] * 1000),
            float(gp_base[1] * 1000),
            float(gp_base[2] * 1000),
            float(np.degrees(yaw - np.pi / 2)),
        )

    def _read_gripper_position_direct(self) -> Optional[float]:
        assert self.arm is not None
        try:
            if hasattr(self.arm, "get_gripper_g2_position"):
                ret = self.arm.get_gripper_g2_position()
            else:
                ret = self.arm.get_gripper_position()
        except Exception:  # noqa: BLE001
            return None
        if isinstance(ret, tuple):
            if ret[0] != 0 or ret[1] is None:
                return None
            return float(ret[1])
        if ret is None:
            return None
        return float(ret)

        # Switch the RobotGrasp anchor poses for this trial.
        # detect_xyz: trial's pickup pose verbatim (camera observation point).
        # release_xyz: trial's dropoff XY but with z forced to DROPOFF_Z_MM
        #   so the gripper opens 150 mm above the table instead of at the
        #   anchor altitude. Decouples release height from the panel's
        #   anchor z and is independent of panel_rev.
        self.robot.detect_xyz = list(trial_pose.pickup_xyz_mm)
        self.robot.release_xyz = [
            float(trial_pose.dropoff_xyz_mm[0]),
            float(trial_pose.dropoff_xyz_mm[1]),
            float(DROPOFF_Z_MM),
        ]

        # CRITICAL sequencing: between trials the arm is wherever the
        # previous trial's cycle left it (the FSM ends each cycle by
        # returning to the *previous* detect_xyz). If we read a ZED frame
        # now, the camera is still observing the previous trial's bin and
        # GGCNN locks onto an object there — we'd descend in the wrong
        # bin. Force the FSM's [STOP] recovery to relocate the arm to
        # this trial's pickup before observing.
        if not self._relocate_to_pickup(trial_pose, idx):
            setattr(log, "harness_reason", "relocate failed")
            log.trial_end_t = time.monotonic()
            r = detect_outcome(log)
            self._log_trial_summary(idx, log, r)
            return r

        # Start the per-trial FSM state clean. GOAL_POS is a class-level
        # default in RobotGrasp and can otherwise leak the previous trial's
        # accepted target into logs / _check() comparisons before the first
        # fresh prediction is consumed.
        self.robot.GOAL_POS = [0, 0, 0, 0, 0, 0]
        self.robot.GRASP_STATUS = 0
        if hasattr(self.robot, "pose_averager"):
            self.robot.pose_averager.reset()
        if hasattr(self.robot, "pose_averager2"):
            self.robot.pose_averager2.reset()
        if hasattr(self.robot, "is_over_range"):
            self.robot.is_over_range = False

        # Open the gripper before observing — eliminates "still holding from
        # last trial" failure modes.
        try:
            self.robot.arm.set_gripper_position(800, wait=True)
        except Exception as e:  # noqa: BLE001
            log.sdk_error = f"open-gripper: {e!r}"
            self._log_trial_summary(idx, log, detect_outcome(log))
            return detect_outcome(log)

        log.jaw_width_pre_close_mm = self.gripper.read().position_mm
        # Start the trial clock only after the arm is actually at the
        # pickup observation pose and the gripper is open. Counting the
        # inter-trial relocation time was making otherwise completed
        # pick/place cycles look like 30 s timeouts.
        log.scene_ready_t = time.monotonic()

        # Take one ZED frame and request one grasp from GGCNN.
        try:
            color, depth = self.camera.get_images()
        except Exception as e:  # noqa: BLE001
            log.sdk_error = f"camera: {e!r}"
            self._log_trial_summary(idx, log, detect_outcome(log))
            return detect_outcome(log)

        zed_pre_pickup = self._snapshot_zone(depth, side="pickup", trial_pose=trial_pose)
        zed_pre_place = self._snapshot_zone(depth, side="dropoff", trial_pose=trial_pose)

        intrin = self.camera.get_intrinsics()[1]
        depth_cam_K = np.array([
            [intrin.fx, 0, intrin.ppx],
            [0, intrin.fy, intrin.ppy],
            [0, 0, 1],
        ])
        robot_pos = self.robot.get_eef_pose_m()
        result, crop_label = self._get_grasp_multi_crop(
            depth, depth_cam_K, robot_pos[2]
        )
        log.grasp_attempts = 1
        log.grasp_predicted_t = time.monotonic()

        if result is None:
            # No grasp candidate from the first frame across ANY of the 9
            # scan crops — keep the trial alive and let the streaming
            # loop in _wait_for_cycle_complete keep scanning. With a
            # non-empty bin in view from the trial pose this should be
            # rare; most "no candidate" trials in the previous run were
            # the GGCNN center-crop missing the bin entirely, which the
            # multi-crop scan now covers.
            print(
                f"[trial {idx:3d}] first frame: no in-bin grasp candidate"
                f" (off_bin_rejects={self._trial_off_bin})  — streaming"
            )
        else:
            gx, gy, gz, gang, gwidth, gdepth_center = result
            # NOTE: gx,gy,gz are in CAMERA-frame metres (with the slice
            # offset already absorbed into the principal-point shift in
            # _get_grasp_multi_crop, so they project to the same world
            # rays as the original-image coordinates). The world-frame
            # target is computed by RobotGrasp.grasp() via the hand-eye
            # calibration and stored in `self.robot.GOAL_POS` once the
            # FSM consumes this command. We don't store
            # predicted_grasp_xy_mm here yet — `_maybe_push_grasp` will
            # overwrite it from GOAL_POS on its first poll, which is the
            # world-frame value the user actually wants in the summary.
            #
            # GGCNN's `gwidth` is pixel-space (NOT metres) — see
            # ggcnn_grasping_demo/grasp/ggcnn_torch.py. We log it raw and
            # leave conversion to the engine when it has the depth-camera
            # intrinsics + object distance to do the px→mm projection.
            log.predicted_grasp_width_mm = None  # pixel-space; not directly mm
            if crop_label:
                self._trial_crop_hits[crop_label] = (
                    self._trial_crop_hits.get(crop_label, 0) + 1
                )
            print(
                f"[trial {idx:3d}] first pred: crop={crop_label or '?'}  "
                f"cam-xyz=({gx*1000:+.0f},{gy*1000:+.0f},{gz*1000:+.0f})mm  "
                f"width={gwidth:.1f}px  ang={np.degrees(gang):+.0f}°  "
                f"(world target will be logged once FSM consumes the cmd)"
            )
            if not self._ggcnn_cmd_que.empty():
                try:
                    self._ggcnn_cmd_que.get_nowait()
                except Empty:
                    pass
            self._ggcnn_cmd_que.put([robot_pos, result])

        # `RobotGrasp` is a closed-loop streaming controller: its FSM only
        # advances when grasp() is called repeatedly with successive
        # predictions. We use the FSM's `ready_grasp` flag as the ground
        # truth for "pick branch entered" and "cycle complete" — it's
        # owned by the FSM and is unaffected by SDK telemetry hiccups
        # while the controller is busy with `set_gripper_position(wait=True)`
        # or `set_position(wait=True)`. The gripper trace is still captured
        # (used by outcome_detector) but is no longer the primary signal.
        try:
            with self.gripper.trace() as trace:
                self._wait_for_cycle_complete(trace, log, depth_cam_K, idx)
        except _CycleTimeout as e:
            setattr(log, "harness_reason", e.reason)
            if e.committed:
                self._wait_for_fsm_idle(idx, reason=e.reason)
            log.trial_end_t = time.monotonic()
            r = detect_outcome(log)
            self._log_trial_summary(idx, log, r)
            return r
        except Exception as e:  # noqa: BLE001
            log.sdk_error = f"cycle: {e!r}"
            log.trial_end_t = time.monotonic()
            r = detect_outcome(log)
            self._log_trial_summary(idx, log, r)
            return r

        # ZED diff
        try:
            _, depth_post = self.camera.get_images()
            log.zed_pickup_delta_pixels = self._diff_pixels(
                zed_pre_pickup,
                self._snapshot_zone(depth_post, side="pickup", trial_pose=trial_pose),
                side="pickup",
                trial_pose=trial_pose,
            )
            log.zed_place_delta_pixels = self._diff_pixels(
                zed_pre_place,
                self._snapshot_zone(depth_post, side="dropoff", trial_pose=trial_pose),
                side="dropoff",
                trial_pose=trial_pose,
            )
        except Exception:  # noqa: BLE001
            pass

        log.trial_end_t = time.monotonic()
        r = detect_outcome(log)
        self._log_trial_summary(idx, log, r)
        return r

    def _log_trial_summary(self, idx: int, log: SensorLog, r: TrialResult) -> None:
        """One-line per-trial digest of the sensor evidence the outcome
        detector saw. Helps the user understand WHY a trial got its label
        without diving into the per-trial JSON in data/eval_log/.
        """
        def _f(v, fmt: str = "{:.1f}") -> str:
            return "—" if v is None else fmt.format(v)

        wall = None
        if log.trial_end_t is not None and log.scene_ready_t is not None:
            wall = log.trial_end_t - log.scene_ready_t
        ttp = log.lift_complete_t - log.scene_ready_t if (
            log.lift_complete_t is not None and log.scene_ready_t is not None
        ) else None

        pred = log.predicted_grasp_xy_mm
        pred_s = f"({pred[0]:+.0f},{pred[1]:+.0f})" if pred is not None else "—"

        # Compact "crops fired" string, e.g. "center=12,e=4,nw=1"
        if self._trial_crop_hits:
            crop_s = ",".join(
                f"{k}={v}"
                for k, v in sorted(
                    self._trial_crop_hits.items(),
                    key=lambda kv: -kv[1],
                )
            )
        else:
            crop_s = "none"

        reason = getattr(log, "harness_reason", None)
        if reason is None:
            if r.success:
                reason = "held after lift"
            elif log.sdk_error:
                reason = "sdk/collision"
            elif log.contact_t is None:
                reason = "no accepted grasp"
            elif log.jaw_width_at_lift_settle_mm is None:
                reason = "cycle incomplete"
            elif log.verification_object_count is None:
                reason = "no depth-box verification"
            else:
                reason = f"outcome={r.fail_mode}"

        mark = "✓" if r.success else "✗"
        vol_cm3 = (
            log.verification_volume_m3 * 1e6
            if log.verification_volume_m3 is not None
            else None
        )
        print(
            f"[trial {idx:3d}] {mark} {r.fail_mode:9s}  reason={reason}  "
            f"wall={_f(wall, '{:.1f}')}s  ttp={_f(ttp, '{:.1f}')}s  "
            f"goal={pred_s}  crops={crop_s}  rejects={self._trial_off_bin}  "
            f"jaw={_f(log.jaw_width_at_lift_settle_mm)}±"
            f"{_f(log.jaw_width_std_during_lift_mm, '{:.1f}')}  "
            f"verify=objects:{_f(log.verification_object_count, '{:.0f}')}/"
            f"pts:{_f(log.verification_valid_points, '{:.0f}')}/"
            f"vol:{_f(vol_cm3, '{:.1f}')}cm3  "
            f"zed=pickup:{_f(log.zed_pickup_delta_pixels, '{:.0f}')}px/"
            f"place:{_f(log.zed_place_delta_pixels, '{:.0f}')}px"
            + (f"  err={log.sdk_error}" if log.sdk_error else "")
        )

    # -----------------------------------------------------------------
    # helpers
    # -----------------------------------------------------------------

    def _wait_for_fsm_idle(self, trial_idx: int, reason: str) -> None:
        """After timing out a committed FSM cycle, wait until RobotGrasp is
        idle before allowing the next trial to mutate detect/release poses.

        This is the critical serialization guard. RobotGrasp executes the
        pick/place sequence in its own thread using blocking SDK calls; if
        the harness returns while those calls are still running, the next
        trial captures ZED frames from a moving/stale pose and the FSM may
        place to the old release pose but return to the new detect pose.
        """
        if self.robot is None:
            return
        deadline = time.monotonic() + FSM_DRAIN_TIMEOUT_S
        printed = False
        while time.monotonic() < deadline:
            ready = bool(getattr(self.robot, "ready_grasp", True))
            status = int(getattr(self.robot, "GRASP_STATUS", 0))
            alive = bool(getattr(self.robot, "alive", True))
            if not alive or (ready and status == 0):
                if printed:
                    print(f"[trial {trial_idx:3d}] FSM idle after timeout")
                return
            if not printed:
                printed = True
                print(
                    f"[trial {trial_idx:3d}] draining committed FSM after {reason} "
                    f"(ready={ready} status={status})"
                )
            time.sleep(0.05)
        print(
            f"[trial {trial_idx:3d}] ⚠ FSM still busy after "
            f"{FSM_DRAIN_TIMEOUT_S:.0f}s drain; next trial may need respawn"
        )

    def _relocate_to_pickup(self, trial_pose: TrialPose, trial_idx: int) -> bool:
        """Block until RobotGrasp's arm is at the new trial's detect_xyz.

        The FSM owns motion (servo mode 7); the harness can't safely call
        `set_position()` from outside while the FSM is streaming. So we
        piggy-back on the FSM's own `[STOP] MOVE TO INITIAL DETECT POINT`
        branch (robot_grasp.py:_check, lines 199-220): setting
        `last_grasp_time = 0` makes `(time.monotonic() - last_grasp_time)`
        large, and since the arm xy is NOT at the new detect_xyz the FSM
        skips the "no-op idle" guard and runs the full [STOP] sequence,
        which mode-switches and `set_position(*detect_xyz, wait=True)`s
        the arm to the new pickup. When that completes the FSM sets
        `ready_grasp = True` again — that's our signal to proceed.

        If the FSM is already at the new detect_xyz (or close enough)
        this is a near-no-op. If for some reason the FSM never settles,
        return False and let the trial fail without taking a ZED frame.
        Capturing mid-relocate was producing stale-bin predictions and
        making the logs impossible to interpret.
        """
        if self.robot is None:
            return False
        target_xy = (
            float(trial_pose.pickup_xyz_mm[0]),
            float(trial_pose.pickup_xyz_mm[1]),
        )
        target_z = float(trial_pose.pickup_xyz_mm[2])
        tol_xy = 5.0  # mm — matches the FSM's own arrival tolerance
        tol_z = 5.0

        try:
            cur_x, cur_y, cur_z, *_ = self.robot.arm.position[:6]
        except Exception:  # noqa: BLE001
            cur_x = cur_y = cur_z = float("nan")

        already_there = (
            np.isfinite(cur_x)
            and abs(cur_x - target_xy[0]) < tol_xy
            and abs(cur_y - target_xy[1]) < tol_xy
            and abs(cur_z - target_z) < tol_z
        )
        if already_there:
            return True

        # Arm trace
        print(
            f"[trial {trial_idx:3d}] relocate: "
            f"({cur_x:+.0f},{cur_y:+.0f},{cur_z:+.0f}) -> "
            f"({target_xy[0]:+.0f},{target_xy[1]:+.0f},{target_z:+.0f})"
        )

        # Trip the FSM's [STOP] branch on its next _check tick (~10 ms).
        # The FSM will refuse to early-out (because we're not at the new
        # detect_xyz) and will run set_state(4)/set_state(0) +
        # set_position(*detect_xyz, wait=True), which fully serializes
        # against this thread.
        self.robot.last_grasp_time = 0.0

        deadline = time.monotonic() + 12.0
        last_log = time.monotonic()
        while time.monotonic() < deadline:
            ready = bool(getattr(self.robot, "ready_grasp", True))
            try:
                px, py, pz, *_ = self.robot.arm.position[:6]
            except Exception:  # noqa: BLE001
                px = py = pz = float("nan")
            if (
                ready
                and np.isfinite(px)
                and abs(px - target_xy[0]) < tol_xy
                and abs(py - target_xy[1]) < tol_xy
                and abs(pz - target_z) < tol_z
            ):
                return True
            now = time.monotonic()
            if now - last_log >= 3.0:
                last_log = now
                print(
                    f"[trial {trial_idx:3d}] relocate ··· t+{now-deadline+12.0:.1f}s  "
                    f"pos=({px:+.0f},{py:+.0f},{pz:+.0f})  ready_grasp={ready}"
                )
            time.sleep(0.05)

        print(
            f"[trial {trial_idx:3d}] relocate failed — not taking ZED frame "
            f"from a stale/moving pose"
        )
        return False

    def _wait_for_cycle_complete(
        self,
        trace: GripperTrace,
        log: SensorLog,
        depth_cam_K: np.ndarray,
        trial_idx: int,
    ) -> None:
        """Watch RobotGrasp until it completes one (pick, lift, place, return)
        cycle, populating SensorLog from the gripper trace as the FSM phases
        unfold.

        Primary cycle signal: `RobotGrasp.ready_grasp` (a `bool` owned by the
        FSM). It is `True` while the FSM is hovering / streaming, set to
        `False` the instant the FSM enters its pick branch (line 235 of
        robot_grasp.py), and back to `True` only after place + return-to-
        detect completes (line 260). Using this directly avoids the brittle
        "watch jaw width signature" approach that fails when the gripper
        sampling thread is starved by the SDK during `wait=True` calls.

        Secondary signals (gripper width samples + ZED diff at the call site)
        populate SensorLog so the outcome detector still has its evidence;
        we also fall back to a synchronous `get_gripper_g2_position()` read
        if the trace's lift-settle window had no usable samples.
        """
        start = time.monotonic()
        budget = 30.0  # generous; outcome_detector enforces stricter timeout
        push_interval = 0.1  # 10 Hz prediction stream while pre-pick
        last_push = start
        last_heartbeat = start

        pick_started = False
        pick_t: Optional[float] = None
        stop_recovery_logged = False
        # Hover-stall tracking: remember the last position the arm was at
        # and the timestamp it last moved by more than HOVER_STALL_THRESHOLD_MM
        # in any axis. If pre-pick AND this hasn't updated for HOVER_STALL_S
        # we declare a fast timeout (see HOVER_STALL_S comment).
        last_moved_t = start
        last_pos: Optional[tuple[float, float, float]] = None
        # Synchronous "held width" snapshot taken during the FSM's post-pick
        # idle window (between gripper close and lift), used as the
        # authoritative fallback when the async sampling thread is starved
        # by the SDK's wait=True calls. None until taken.
        held_snapshot_done = False
        held_snapshot_mm: Optional[float] = None

        # Threshold separating the two FSM events that both flip
        # `ready_grasp` False:
        #   - real pick branch (robot_grasp.py:232): fires when the arm has
        #     descended onto the object (z ≈ object_z + gripper_z, typically
        #     50..130 mm).
        #   - [STOP] recovery branch (robot_grasp.py:199): fires while the
        #     arm is still at hover height (z ≈ detect_z = 300 mm rev-2)
        #     either because last_grasp_time went stale or because the FSM
        #     wandered out of GRASPING_RANGE.
        # 200 mm is well below the rev-2 hover (300) and well above any
        # real pick contact (object + 15 mm gripper offset), so it cleanly
        # discriminates between the two.
        PICK_BRANCH_Z_MAX_MM = 200.0

        while True:
            now = time.monotonic()
            ready = bool(getattr(self.robot, "ready_grasp", True))
            status = int(getattr(self.robot, "GRASP_STATUS", 0))

            # Snapshot arm z so we can tell pick from [STOP] recovery.
            try:
                pos_x, pos_y, pos_z, *_ = self.robot.arm.position[:6]
            except Exception:  # noqa: BLE001
                pos_x = pos_y = pos_z = float("nan")

            # Search state: no in-bin target has been accepted by the FSM.
            # Approach state: GRASP_STATUS != 0; keep streaming predictions
            # to refresh RobotGrasp.last_grasp_time.
            # Pick/place state: pick_started=True; blocking SDK sequence.
            fsm_has_goal = status != 0 or pick_started

            if now - start > budget:
                phase = "pick-branch" if pick_started else "pre-pick"
                print(f"[trial {trial_idx:3d}] ⚠ cycle budget exceeded in {phase} "
                      f"(t+{now-start:.1f}s)  attempts={log.grasp_attempts}  "
                      f"ready={ready} status={status}")
                raise _CycleTimeout("cycle-budget", committed=pick_started)

            # Hover-stall tracker: bump last_moved_t whenever the arm moves
            # by more than HOVER_STALL_THRESHOLD_MM in any axis vs. the
            # previous tick. If we're pre-pick and this hasn't updated for
            # HOVER_STALL_S, fast-timeout the trial — the FSM is silently
            # idling on a target the kinematic solver rejected, or the
            # multi-crop scan keeps coming back off-bin and we never
            # pushed a usable goal.
            if np.isfinite(pos_x):
                if last_pos is None:
                    last_pos = (pos_x, pos_y, pos_z)
                    last_moved_t = now
                else:
                    if (
                        abs(pos_x - last_pos[0]) > HOVER_STALL_THRESHOLD_MM
                        or abs(pos_y - last_pos[1]) > HOVER_STALL_THRESHOLD_MM
                        or abs(pos_z - last_pos[2]) > HOVER_STALL_THRESHOLD_MM
                    ):
                        last_pos = (pos_x, pos_y, pos_z)
                        last_moved_t = now
            if (
                not fsm_has_goal
                and now - last_moved_t > HOVER_STALL_S
            ):
                pushes = log.grasp_attempts
                print(
                    f"[trial {trial_idx:3d}] SEARCH stalled  "
                    f"t+{now-start:.1f}s  pos=({pos_x:+.0f},{pos_y:+.0f},{pos_z:+.0f})  "
                    f"no motion for {now-last_moved_t:.1f}s  "
                    f"pushes={pushes}  off_bin={self._trial_off_bin}  "
                    f"— no in-bin object/goal accepted"
                )
                raise _CycleTimeout("search-stalled", committed=False)

            # FSM transition: hovering -> pick branch
            # Only count it as pick branch if the arm is actually low (i.e.,
            # has descended onto the object). If `ready_grasp` flips False
            # while the arm is still at hover height, it is the FSM's
            # [STOP] recovery moving back to detect_xyz, NOT a successful
            # pick — wait for it to finish (ready will flip back True) and
            # keep streaming.
            if not pick_started and not ready:
                if np.isfinite(pos_z) and pos_z < PICK_BRANCH_Z_MAX_MM:
                    pick_started = True
                    pick_t = now
                    log.contact_t = pick_t
                    print(f"[trial {trial_idx:3d}] FSM pick branch entered  "
                          f"t+{now-start:.1f}s  pos=({pos_x:+.0f},{pos_y:+.0f},{pos_z:+.0f}) "
                          f"GRASP_STATUS was {status}  attempts={log.grasp_attempts}")
                elif not stop_recovery_logged:
                    stop_recovery_logged = True
                    print(f"[trial {trial_idx:3d}] [STOP] recovery in progress  "
                          f"t+{now-start:.1f}s  pos=({pos_x:+.0f},{pos_y:+.0f},{pos_z:+.0f})  "
                          f"— ignoring as pick branch (arm still at hover)")

            # The FSM's pick branch is:
            #   set_state(4); set_mode(0); set_state(0); sleep(0.1)
            #   pick()                                              # ~1.0s
            #   sleep(0.5)                                          # FSM idle
            #   set_position(z=lift_height, wait=True)              # ~1.5s
            #   set_position(x=release[0], y=release[1], wait=True) # ~2.0s
            #   set_position(z=release[2], wait=True)               # ~1.0s
            #   place()                                             # opens gripper
            #   ... lift, return-to-detect, set_mode(7), sleep(2)
            #
            # We grab a synchronous gripper read at pick_t + 1.2 s — that
            # lands inside the FSM's 0.5 s post-pick sleep, after pick() has
            # finished closing but before place() opens the gripper again.
            # This is our only reliable "held width" signal when the async
            # GripperMonitor sampling thread is starved by the SDK
            # serialising on set_gripper_position(wait=True).
            if (
                pick_started
                and not held_snapshot_done
                and pick_t is not None
                and now - pick_t >= 1.2
            ):
                held_snapshot_mm = self._read_gripper_position_now()
                held_snapshot_done = True
                if held_snapshot_mm is not None:
                    log.jaw_width_post_close_mm = held_snapshot_mm
                    print(f"[trial {trial_idx:3d}] held width @ pick+1.2s: "
                          f"{held_snapshot_mm:.1f}mm")
                else:
                    print(f"[trial {trial_idx:3d}] held width @ pick+1.2s: "
                          f"read failed (SDK busy or disconnected)")

            # FSM transition: pick branch -> back to streaming = cycle complete.
            # Require a small elapsed window after pick_t so a stale/laggy
            # `ready_grasp=True` sample cannot immediately complete the cycle
            # before the gripper close has even had a chance to run.
            if pick_started and ready and pick_t is not None and now - pick_t >= 1.5:
                log.lift_complete_t = now
                self._populate_gripper_metrics_from_trace(trace, log, pick_t)
                # Trace-based settle metric trumps the snapshot, but the
                # snapshot is our fallback when the trace was starved.
                if (
                    log.jaw_width_at_lift_settle_mm is None
                    or not np.isfinite(log.jaw_width_at_lift_settle_mm)
                ) and held_snapshot_mm is not None:
                    log.jaw_width_at_lift_settle_mm = held_snapshot_mm
                    log.jaw_width_std_during_lift_mm = 0.0
                    print(f"[trial {trial_idx:3d}] using held-snapshot as lift_settle "
                          f"(trace had no valid samples in window)")
                print(f"[trial {trial_idx:3d}] FSM cycle complete  t+{now-start:.1f}s  "
                      f"jaw_close={log.jaw_width_post_close_mm}  "
                      f"jaw_settle={log.jaw_width_at_lift_settle_mm}")
                # Drain any straggler prediction so the next trial starts clean.
                if not self._ggcnn_cmd_que.empty():
                    try:
                        self._ggcnn_cmd_que.get_nowait()
                    except Empty:
                        pass
                return

            # Stream predictions until the real low-z pick/place branch
            # starts. This is required by RobotGrasp: each in-range grasp()
            # call refreshes `last_grasp_time`; if we stop streaming during
            # the approach (`GRASP_STATUS` 1/2/3), the FSM watchdog fires
            # `[STOP] MOVE TO INITIAL DETECT POINT` and aborts the approach.
            if not pick_started and now - last_push >= push_interval:
                self._maybe_push_grasp(log, depth_cam_K)
                last_push = now

            # Heartbeat every 5 s so the operator sees something is happening.
            if now - last_heartbeat >= 5.0:
                try:
                    pos_x, pos_y, pos_z, *_ = self.robot.arm.position[:6]
                    pos_s = f"({pos_x:+.0f},{pos_y:+.0f},{pos_z:+.0f})"
                except Exception:  # noqa: BLE001
                    pos_s = "(?,?,?)"
                phase = "pick-branch" if pick_started else "pre-pick"
                print(f"[trial {trial_idx:3d}] ··· t+{now-start:.1f}s  {phase}  "
                      f"pos={pos_s}  ready_grasp={ready}  GRASP_STATUS={status}  "
                      f"attempts={log.grasp_attempts}")
                last_heartbeat = now

            time.sleep(0.05)

    def _populate_gripper_metrics_from_trace(
        self,
        trace: GripperTrace,
        log: SensorLog,
        pick_t: Optional[float],
    ) -> None:
        """Pull jaw width + current statistics out of the gripper trace and
        write them into SensorLog. Called once per trial after the FSM has
        signalled cycle completion.

        We pick a window AFTER `pick_t` (the moment the FSM entered its pick
        branch) covering the ~0.5..1.5 s post-close span — that's when the
        gripper has settled around the object and the lift hasn't yet caused
        any rotation-induced width drift. Falls back to the latest valid
        sample if the window is too sparse.
        """
        samples = list(trace.samples)
        valid = [s for s in samples if np.isfinite(s.position_mm)]
        if not valid:
            return

        # post-close: first valid sample after pick_t with width <= 50 mm
        if pick_t is not None and log.jaw_width_post_close_mm is None:
            for s in valid:
                if s.timestamp >= pick_t and s.position_mm <= 50.0:
                    log.jaw_width_post_close_mm = float(s.position_mm)
                    if s.current_mA is not None:
                        log.current_at_close_mean_mA = float(s.current_mA)
                    break

        # lift-settle: 0.5..1.5 s after pick_t
        if pick_t is not None:
            window = [s for s in valid if pick_t + 0.5 <= s.timestamp <= pick_t + 1.5]
            if len(window) >= 3:
                widths = np.array([s.position_mm for s in window])
                log.jaw_width_at_lift_settle_mm = float(widths.mean())
                log.jaw_width_std_during_lift_mm = float(widths.std())
                currents = np.array([
                    s.current_mA for s in window if s.current_mA is not None
                ])
                if currents.size:
                    log.current_at_lift_mean_mA = float(currents.mean())
                    log.current_at_lift_max_mA = float(currents.max())
                return

        # Fallback: use the latest valid sample as settle only. Do NOT use it
        # as proof that a close happened: before the gripper command runs the
        # latest sample is just the open jaw (~79 mm), and treating that as
        # held-object evidence produced false "ok" rows when the harness
        # misread an approach as a complete pick cycle.
        last = valid[-1]
        if log.jaw_width_at_lift_settle_mm is None:
            log.jaw_width_at_lift_settle_mm = float(last.position_mm)
            log.jaw_width_std_during_lift_mm = 0.0

    def _read_gripper_position_now(self) -> Optional[float]:
        """Synchronous, last-resort jaw-width read straight from the SDK.
        Returns mm, or None if the call fails. Used when the asynchronous
        sampling trace had no usable samples in the lift-settle window.
        """
        if self.robot is None:
            return None
        arm = self.robot.arm
        try:
            if hasattr(arm, "get_gripper_g2_position"):
                ret = arm.get_gripper_g2_position()
            else:
                ret = arm.get_gripper_position()
        except Exception:  # noqa: BLE001
            return None
        if isinstance(ret, tuple):
            code, pos = ret[0], ret[1]
            if code != 0 or pos is None:
                return None
            return float(pos)
        if ret is None:
            return None
        try:
            return float(ret)
        except (TypeError, ValueError):
            return None

    # 9-crop scan order: center, then 4 cardinals, then 4 corners. First
    # crop to produce a candidate above quality_threshold wins, so we
    # pay the latency of 1 crop in the common case (object near image
    # center) and up to 9 crops when the scene is empty in the center.
    _MULTI_CROP_LAYOUT = (
        "center", "n", "s", "w", "e", "nw", "ne", "sw", "se",
    )

    @staticmethod
    def _multi_crop_offsets(h: int, w: int, crop: int) -> list[tuple[int, int, str]]:
        """Compute (y0, x0, label) for each scan crop.

        We cover the corners (0 and h-crop / w-crop) and the centre
        (h//2 - crop//2 etc.) in image-space. With the ZED at 1920x1200
        and crop=300 these 9 windows tile the frame with small gaps
        (~150 px between adjacent y windows, ~510 px between adjacent
        x windows on the perimeter); good enough to catch an object
        anywhere in the image. Smaller frames collapse cleanly to fewer
        unique offsets.
        """
        crop = min(crop, h, w)
        ys = sorted({0, max(0, (h - crop) // 2), max(0, h - crop)})
        xs = sorted({0, max(0, (w - crop) // 2), max(0, w - crop)})
        # Build a name lookup keyed by (row_idx, col_idx) into the 3x3 grid.
        labels = {
            (0, 0): "nw", (0, 1): "n", (0, 2): "ne",
            (1, 0): "w",  (1, 1): "center", (1, 2): "e",
            (2, 0): "sw", (2, 1): "s", (2, 2): "se",
        }
        all_crops = []
        # Pad ys/xs back up to length 3 with sentinels so the labels
        # lookup is well-defined even when the image is smaller than
        # 2*crop (in which case sets of unique offsets collapse).
        def _pad3(seq):
            if len(seq) == 1:
                return [seq[0], seq[0], seq[0]]
            if len(seq) == 2:
                return [seq[0], seq[0], seq[1]]
            return seq
        ys3 = _pad3(ys)
        xs3 = _pad3(xs)
        seen: set[tuple[int, int]] = set()
        for ri, y0 in enumerate(ys3):
            for ci, x0 in enumerate(xs3):
                if (y0, x0) in seen:
                    continue
                seen.add((y0, x0))
                all_crops.append((y0, x0, labels[(ri, ci)]))
        # Reorder according to _MULTI_CROP_LAYOUT.
        rank = {name: i for i, name in enumerate(TrialHarness._MULTI_CROP_LAYOUT)}
        all_crops.sort(key=lambda c: rank.get(c[2], 999))
        return all_crops

    def _get_grasp_multi_crop(
        self,
        depth: np.ndarray,
        depth_cam_K: np.ndarray,
        robot_z: float,
    ) -> tuple[Optional[list], Optional[str]]:
        """Run GGCNN over a 3x3 grid of 300x300 crops and return the first
        valid candidate with a label saying which crop fired.

        GGCNN's hard-coded 300 px center crop only sees an ~84x84 mm patch
        of the table at our z=300 mm hover, which is way smaller than the
        ±100 mm pose jitter — most trial poses leave the bin entirely
        outside the model's window and we get "no candidate" until the
        budget times out (see terminals/1.txt:1436-1444 for trial 5).
        Tiling 9 crops over the full 1920x1200 ZED frame gives the model
        an effective ~250x250 mm scanning window, which comfortably
        contains both bins from any rev-2 pose.

        We exploit that ggcnn_torch.py:get_grasp_img computes the world-
        frame xyz via `(pixel - principal_point) / focal * depth`. By
        slicing depth to a 300x300 sub-window AND shifting the principal
        point by the slice offset (`cx_new = cx - x0, cy_new = cy - y0`),
        each crop produces the same world coords as if the model had
        seen the full image — no changes to ggcnn_torch.py.

        Returns (result, crop_label) where result is the same 6-tuple
        get_grasp_img returns, or (None, None) if no crop produced a
        candidate. crop_label is one of {center,n,s,e,w,nw,ne,sw,se} and
        is logged so we can see which side of the image the grasp came
        from across trials.
        """
        if depth is None or self.ggcnn is None:
            return None, None
        self._last_grasp_sample = None
        h, w = depth.shape[:2]
        crop = 300
        if h < crop or w < crop:
            # Image too small for any crop — fall back to whole-frame call.
            try:
                _, result = self.ggcnn.get_grasp_img(depth, depth_cam_K, robot_z)
            except Exception:  # noqa: BLE001
                return None, None
            return (result, "fallback") if result is not None else (None, None)

        fx = float(depth_cam_K[0, 0])
        fy = float(depth_cam_K[1, 1])
        cx = float(depth_cam_K[0, 2])
        cy = float(depth_cam_K[1, 2])

        for y0, x0, label in self._multi_crop_offsets(h, w, crop):
            slice_depth = depth[y0:y0 + crop, x0:x0 + crop]
            # Shift the principal point so slice-pixel projection lands at
            # the same world ray the original-image-pixel projection would.
            K_adj = np.array(
                [[fx, 0.0, cx - x0],
                 [0.0, fy, cy - y0],
                 [0.0, 0.0, 1.0]]
            )
            try:
                _, result = self.ggcnn.get_grasp_img(slice_depth, K_adj, robot_z)
            except Exception:  # noqa: BLE001
                continue
            if result is None:
                continue
            # In-bin filter: reject candidates that point too far off the
            # camera principal axis. Edge crops happily latch onto objects
            # in the OTHER bin (~300 mm away) or off-table fixtures, which
            # then translate to out-of-reach world targets. See the
            # MAX_CAM_XY_M comment for why 150 mm is the right cutoff.
            gx, gy = float(result[0]), float(result[1])
            if abs(gx) > MAX_CAM_XY_M or abs(gy) > MAX_CAM_XY_M:
                self._trial_off_bin += 1
                continue
            # Recover the selected pixel in the local 300x300 crop from
            # the camera-frame xyz and adjusted intrinsics. This gives
            # finetune a real heatmap target without modifying ggcnn_torch.
            gz = float(result[2])
            if gz > 1e-6 and np.isfinite(gz):
                py = float(fy * float(result[1]) / gz + (cy - y0))
                px = float(fx * float(result[0]) / gz + (cx - x0))
            else:
                py = px = 150.0
            py = float(np.clip(py, 0, crop - 1))
            px = float(np.clip(px, 0, crop - 1))
            self._last_grasp_sample = {
                "depth_crop": self._preprocess_training_crop(slice_depth),
                "grasp_px_yx": (py, px),
                "crop_origin_yx": (int(y0), int(x0)),
            }
            return result, label
        return None, None

    @staticmethod
    def _preprocess_training_crop(depth_crop: np.ndarray) -> np.ndarray:
        """Match ggcnn_torch.py inference preprocessing for replay storage."""
        from grasp.ggcnn_torch import process_depth_image

        crop = min(depth_crop.shape[0], depth_crop.shape[1], 300)
        processed = process_depth_image(
            depth_crop, crop, crop, return_mask=False,
            crop_y_inx=max(0, depth_crop.shape[0] - crop),
            crop_x_inx=max(0, depth_crop.shape[1] - crop),
        )
        return np.clip(processed - processed.mean(), -1, 1).astype(np.float32)

    def _maybe_push_grasp(self, log: SensorLog, depth_cam_K: np.ndarray) -> None:
        """Grab one fresh ZED frame, run GGCNN multi-crop, and push the
        result onto the cmd queue (replacing any unconsumed prior push).
        No-op if the camera, robot or model is missing, the prediction is
        None, or any SDK call raises — we don't want a transient blip to
        abort the trial.
        """
        if self.camera is None or self.robot is None or self.ggcnn is None:
            return
        try:
            _, depth = self.camera.get_images()
            robot_pos = self.robot.get_eef_pose_m()
            result, crop_label = self._get_grasp_multi_crop(
                depth, depth_cam_K, robot_pos[2]
            )
        except Exception:  # noqa: BLE001
            return
        if result is None:
            return
        if not self._ggcnn_cmd_que.empty():
            try:
                self._ggcnn_cmd_que.get_nowait()
            except Empty:
                pass
        self._ggcnn_cmd_que.put([robot_pos, result])
        log.grasp_attempts += 1
        # Track which crop fired so the trial summary can show the
        # spatial distribution of where the model was finding grasps.
        # Stored as harness state because SensorLog is a locked dataclass.
        if crop_label:
            self._trial_crop_hits[crop_label] = (
                self._trial_crop_hits.get(crop_label, 0) + 1
            )
        # Capture the latest world-xy target only after the FSM reports it
        # has accepted an approach. Reading GOAL_POS while GRASP_STATUS==0
        # can show the previous trial's stale target.
        status = int(getattr(self.robot, "GRASP_STATUS", 0) or 0)
        gp = getattr(self.robot, "GOAL_POS", None)
        if status != 0 and gp is not None and len(gp) >= 2 and gp[0] != 0 and gp[1] != 0:
            log.predicted_grasp_xy_mm = (float(gp[0]), float(gp[1]))

    def _build_euler_opt(self) -> dict:
        """Builds the calibration kwargs RobotGrasp expects.

        Reuses the calibration baked into `example/zed/run_zed_grasp.py`
        unless the caller passed an override.
        """
        import importlib.util
        import math

        if self.handeye_calib is not None:
            R = np.asarray(self.handeye_calib["R"])
            t = np.asarray(self.handeye_calib["t"])
            direction = self.handeye_calib.get("direction", "camera_in_eef")
        else:
            spec = importlib.util.spec_from_file_location(
                "_baseline_zed",
                os.path.join(
                    _DEMO_ROOT, "example", "zed", "run_zed_grasp.py"
                ),
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore
            R = np.asarray(mod.HANDEYE_R)
            t = np.asarray(mod.HANDEYE_T)
            direction = mod.CALIBRATION_DIRECTION

        if direction == "eef_in_camera":
            R_used = R.T
            t_used = -R_used @ t
        else:
            R_used = R
            t_used = t

        # Match the verified z-flip in run_zed_grasp.py
        t_used = np.array([t_used[0], t_used[1], -t_used[2]])

        pitch = math.atan2(-R_used[2, 0],
                           math.sqrt(R_used[2, 1] ** 2 + R_used[2, 2] ** 2))
        sign = 1.0 if math.cos(pitch) >= 0 else -1.0
        roll = math.atan2(R_used[2, 1] * sign, R_used[2, 2] * sign)
        yaw = math.atan2(R_used[1, 0] * sign, R_used[0, 0] * sign)

        return {
            "EULER_EEF_TO_COLOR_OPT": [t_used[0], t_used[1], t_used[2], roll, pitch, yaw],
            "EULER_COLOR_TO_DEPTH_OPT": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }

    def _snapshot_zone(self, depth: np.ndarray, side: str, trial_pose: TrialPose) -> np.ndarray:
        """Crop the depth image to the relevant table half. Used for ZED diff.
        The crop is intentionally coarse (left half / right half) — the trial
        pose's exact xy is captured separately via the predicted-grasp signal.
        """
        h, w = depth.shape[:2]
        if side == "pickup":
            anchor_y = trial_pose.pickup_xyz_mm[1]
        else:
            anchor_y = trial_pose.dropoff_xyz_mm[1]
        # +y is to the arm-left = left half of the image; -y is right half.
        # This is approximate and is sufficient for the depth-diff threshold.
        if anchor_y >= 0:
            return depth[:, : w // 2].copy()
        return depth[:, w // 2 :].copy()

    @staticmethod
    def _diff_pixels(a: np.ndarray, b: np.ndarray, side: str, trial_pose: TrialPose) -> int:
        """Count pixels whose absolute depth difference exceeds 20 mm.

        `ZedCamera.get_images()` returns depth in METRES (float32, NaN
        for invalid pixels) — see `camera/zed_camera.py:get_images`. The
        original docstring here said "ZED returns depth in millimetres"
        and used a 20.0 threshold, which silently asked "did any pixel
        move 20 metres?" → the count was 0 for every trial of every
        eval, killing the entire ZED secondary signal feeding
        `outcome_detector`. Threshold is now 0.020 m (= 20 mm).
        """
        if a.shape != b.shape:
            return 0
        a = a.astype(np.float32, copy=False)
        b = b.astype(np.float32, copy=False)
        valid = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a - b)
        return int(np.sum(valid & (diff > 0.020)))

    def _run_trial_dry(self, trial_pose: TrialPose) -> TrialResult:
        """Synthetic outcome for plumbing tests with no hardware attached."""
        rng = np.random.default_rng(seed=trial_pose.trial_idx)
        log = SensorLog(scene_ready_t=time.monotonic())
        # Bias success toward 50 % so the dispatcher loop has realistic gates.
        success = bool(rng.random() < 0.50)
        log.contact_t = log.scene_ready_t + 1.5
        log.lift_complete_t = log.scene_ready_t + (4.5 if success else 3.5)
        log.trial_end_t = log.scene_ready_t + 8.0
        log.jaw_width_pre_close_mm = 800.0
        log.jaw_width_post_close_mm = float(rng.uniform(8.0, 25.0)) if success else 0.0
        log.jaw_width_at_lift_settle_mm = log.jaw_width_post_close_mm if success else 0.0
        log.jaw_width_std_during_lift_mm = float(rng.uniform(0.1, 0.8))
        log.current_at_lift_mean_mA = float(rng.uniform(180.0, 320.0)) if success else None
        log.verification_object_count = 1 if success else 0
        log.verification_mask_area_px = 2000 if success else None
        log.verification_valid_points = 1800 if success else None
        log.verification_center_xyz_m = (0.0, 0.0, 0.35) if success else None
        log.verification_size_xyz_m = (0.05, 0.04, 0.03) if success else None
        log.verification_volume_m3 = 0.00006 if success else None
        log.verification_reason = "dry verified" if success else "dry miss"
        log.zed_pickup_delta_pixels = 800 if success else 50
        log.zed_place_delta_pixels = 600 if success else 100
        log.predicted_grasp_xy_mm = (
            float(trial_pose.pickup_xyz_mm[0] + rng.uniform(-5, 5)),
            float(trial_pose.pickup_xyz_mm[1] + rng.uniform(-5, 5)),
        )
        log.settled_object_xy_mm = (
            float(trial_pose.pickup_xyz_mm[0]),
            float(trial_pose.pickup_xyz_mm[1]),
        )
        log.predicted_grasp_width_mm = 30.0
        log.grasp_attempts = 1
        return detect_outcome(log)


class _CycleTimeout(Exception):
    def __init__(self, reason: str, committed: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.committed = committed
