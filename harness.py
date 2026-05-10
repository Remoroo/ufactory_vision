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


def _lazy_import_hardware() -> None:
    """Import demo lib + gripper monitor lazily.

    Raises ImportError on machines without the ZED Python SDK installed
    (`pyzed.sl`) — but only when called from `TrialHarness.setup()`.
    """
    global ZedCamera, TorchGGCNN, RobotGrasp, GripperMonitor, GripperTrace
    if ZedCamera is not None:
        return
    from camera.zed_camera import ZedCamera as _ZedCamera
    from grasp.ggcnn_torch import TorchGGCNN as _TorchGGCNN
    from grasp.robot_grasp import RobotGrasp as _RobotGrasp
    from gripper_monitor import GripperMonitor as _GripperMonitor, GripperTrace as _GripperTrace
    ZedCamera = _ZedCamera
    TorchGGCNN = _TorchGGCNN
    RobotGrasp = _RobotGrasp
    GripperMonitor = _GripperMonitor
    GripperTrace = _GripperTrace


from outcome_detector import (  # noqa: E402
    SensorLog,
    TrialResult,
    detect_outcome,
)
from poses import TrialPose  # noqa: E402

# ---------------------------------------------------------------------------
# Defaults from the existing run_zed_grasp.py — kept identical so the
# baseline behaviour is unchanged when this harness drives it.
# ---------------------------------------------------------------------------
DEFAULT_ROBOT_IP = "192.168.10.214"
DEFAULT_CAMERA_SN = 51737264
DEFAULT_DEPTH_MODE = "NEURAL_PLUS"
DEFAULT_FPS = 30
DEFAULT_CONFIDENCE = 60

DETECT_Z_MM = 400  # default observation height; trial-pose XY overrides at runtime
LIFT_OFFSET_Z_MM = 50
GRIPPER_Z_MM = 15
GRASPING_MIN_Z_MM = -10
OPEN_LOOP_HEIGHT_MM = 340

GRASPING_RANGE = [8, 900, -600, 600]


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
        self.gripper: Optional[GripperMonitor] = None

        self._depth_img_que: Queue = Queue(1)
        self._ggcnn_cmd_que: Queue = Queue(1)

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

        ggcnn_config = {
            "MODEL_FILE": self.policy_loader().model_path,
            "OPEN_LOOP_HEIGHT": OPEN_LOOP_HEIGHT_MM,
            "GGCNN_IN_THREAD": False,
            "DEPTH_CAM_K": depth_cam_K,
            "QUALITY_THRESHOLD": self.policy_loader().quality_threshold,
        }
        self.ggcnn = TorchGGCNN(ggcnn_config, self._depth_img_que, self._ggcnn_cmd_que)
        time.sleep(1.0)

        # Initial robot config — DETECT/RELEASE are mutated per-trial in
        # `run_trial` to point at the trial's pickup/dropoff anchors.
        euler_opt = self._build_euler_opt()
        grasp_config = {
            "GRASPING_RANGE": GRASPING_RANGE,
            "DETECT_XYZ": [300, +250, DETECT_Z_MM],
            "RELEASE_XYZ": [300, -250, DETECT_Z_MM],
            "LIFT_OFFSET_Z": LIFT_OFFSET_Z_MM,
            "GRIPPER_Z_MM": GRIPPER_Z_MM,
            "GRASPING_MIN_Z": GRASPING_MIN_Z_MM,
            "MIN_RESULT_Z_MM": 250,
            "LOCK_RPY": True,
        }
        self.robot = RobotGrasp(self.robot_ip, self._ggcnn_cmd_que, euler_opt, grasp_config)

        self.gripper = GripperMonitor(self.robot.arm, self.robot_ip)
        self.gripper.start()

    def shutdown(self) -> None:
        if self.gripper is not None:
            self.gripper.stop()
            self.gripper = None
        if self.camera is not None:
            try:
                self.camera.stop()
            finally:
                self.camera = None
        # `RobotGrasp` and `TorchGGCNN` use daemon threads — they exit
        # when this process exits. We don't have a public stop API for
        # them and the demo doesn't either; leaving as-is.

    # -----------------------------------------------------------------
    # core: run one trial
    # -----------------------------------------------------------------

    def run_trial(self, trial_pose: TrialPose) -> TrialResult:
        if self.dry_run:
            return self._run_trial_dry(trial_pose)

        if self.robot is None or self.camera is None or self.gripper is None:
            raise RuntimeError("TrialHarness.setup() must be called first")

        log = SensorLog(scene_ready_t=time.monotonic())

        # Switch the RobotGrasp anchor poses for this trial.
        self.robot.detect_xyz = list(trial_pose.pickup_xyz_mm)
        self.robot.release_xyz = list(trial_pose.dropoff_xyz_mm)

        # Open the gripper before observing — eliminates "still holding from
        # last trial" failure modes.
        try:
            self.robot.arm.set_gripper_position(800, wait=True)
        except Exception as e:  # noqa: BLE001
            log.sdk_error = f"open-gripper: {e!r}"
            return detect_outcome(log)

        log.jaw_width_pre_close_mm = self.gripper.read().position_mm

        # Take one ZED frame and request one grasp from GGCNN.
        try:
            color, depth = self.camera.get_images()
        except Exception as e:  # noqa: BLE001
            log.sdk_error = f"camera: {e!r}"
            return detect_outcome(log)

        zed_pre_pickup = depth.copy()
        zed_pre_place = self._snapshot_zone(depth, side="dropoff", trial_pose=trial_pose)

        intrin = self.camera.get_intrinsics()[1]
        depth_cam_K = np.array([
            [intrin.fx, 0, intrin.ppx],
            [0, intrin.fy, intrin.ppy],
            [0, 0, 1],
        ])
        robot_pos = self.robot.get_eef_pose_m()
        grasp_img, result = self.ggcnn.get_grasp_img(depth, depth_cam_K, robot_pos[2])
        log.grasp_attempts = 1
        log.grasp_predicted_t = time.monotonic()

        if result is None:
            # No grasp candidate — count as a miss.
            log.trial_end_t = time.monotonic()
            return detect_outcome(log)

        gx, gy, gz, gang, gwidth, gdepth_center = result
        log.predicted_grasp_xy_mm = (float(gx) * 1000.0, float(gy) * 1000.0)
        log.predicted_grasp_width_mm = float(gwidth) * 1000.0

        # Push the grasp command and wait for the RobotGrasp thread to
        # execute one (pick + place) cycle.
        if not self._ggcnn_cmd_que.empty():
            try:
                self._ggcnn_cmd_que.get_nowait()
            except Empty:
                pass
        self._ggcnn_cmd_que.put([robot_pos, result])

        # The robot will execute `pick()` then `place()`. We can't easily
        # hook between them inside `RobotGrasp` without modifying it, so
        # we sample the gripper monitor over the entire cycle and
        # post-process the trace by the position-vs-time signature.
        try:
            with self.gripper.trace() as trace:
                self._wait_for_cycle_complete(trace, log)
        except _CycleTimeout:
            log.trial_end_t = time.monotonic()
            return detect_outcome(log)
        except Exception as e:  # noqa: BLE001
            log.sdk_error = f"cycle: {e!r}"
            log.trial_end_t = time.monotonic()
            return detect_outcome(log)

        # ZED diff
        try:
            _, depth_post = self.camera.get_images()
            log.zed_pickup_delta_pixels = self._diff_pixels(
                zed_pre_pickup, depth_post, side="pickup", trial_pose=trial_pose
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
        return detect_outcome(log)

    # -----------------------------------------------------------------
    # helpers
    # -----------------------------------------------------------------

    def _wait_for_cycle_complete(self, trace: GripperTrace, log: SensorLog) -> None:
        """Watch the gripper trace until the RobotGrasp has completed one
        (pick, lift, place, return) cycle, populating SensorLog as the
        signature unfolds.

        Cycle signature (using jaw width + monotonic time):
          1. width drops to ≈ 0 (close command issued by `pick()`)
          2. width either settles > 5 mm (object stopped jaws) or stays at 0
          3. (lift to OPEN_LOOP_HEIGHT, transit, descend at dropoff)
          4. width snaps back to ≈ 800 (`place()` issued open command)
        Once we observe step (4) for ≥ 200 ms the cycle is done.
        """
        start = time.monotonic()
        budget = 30.0  # generous; outcome_detector enforces stricter timeout
        seen_close = False
        seen_lift_settle = False
        close_t: Optional[float] = None
        lift_settle_t: Optional[float] = None
        open_again_t: Optional[float] = None

        while True:
            now = time.monotonic()
            if now - start > budget:
                raise _CycleTimeout()

            samples = trace.samples[-20:]
            if not samples:
                time.sleep(0.02)
                continue

            latest = samples[-1].position_mm
            if not np.isfinite(latest):
                time.sleep(0.02)
                continue

            # Step 1: close command observed
            if not seen_close and latest <= 50.0:
                seen_close = True
                close_t = now
                log.contact_t = close_t
                log.jaw_width_post_close_mm = latest
                if samples and samples[-1].current_mA is not None:
                    log.current_at_close_mean_mA = samples[-1].current_mA

            # Step 2: lift settle — width has been stable for ~1s after
            # close. Use a sliding window over the trace.
            if seen_close and not seen_lift_settle:
                if close_t is not None and now - close_t >= 1.5:
                    window = [
                        s for s in trace.samples
                        if s.timestamp >= close_t + 0.5
                        and s.timestamp <= close_t + 1.5
                        and np.isfinite(s.position_mm)
                    ]
                    if len(window) >= 5:
                        widths = np.array([s.position_mm for s in window])
                        currents = np.array([
                            s.current_mA for s in window if s.current_mA is not None
                        ])
                        log.jaw_width_at_lift_settle_mm = float(widths.mean())
                        log.jaw_width_std_during_lift_mm = float(widths.std())
                        if currents.size:
                            log.current_at_lift_mean_mA = float(currents.mean())
                            log.current_at_lift_max_mA = float(currents.max())
                        seen_lift_settle = True
                        lift_settle_t = window[-1].timestamp
                        log.lift_complete_t = lift_settle_t

            # Step 3: open again (place complete)
            if seen_lift_settle and latest > 600.0:
                if open_again_t is None:
                    open_again_t = now
                elif now - open_again_t >= 0.2:
                    return

            time.sleep(0.02)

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

        ZED returns depth in millimetres. NaN pixels (no return) are
        excluded from both images before differencing.
        """
        if a.shape != b.shape:
            return 0
        a = a.astype(np.float32, copy=False)
        b = b.astype(np.float32, copy=False)
        valid = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a - b)
        return int(np.sum(valid & (diff > 20.0)))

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
    pass
