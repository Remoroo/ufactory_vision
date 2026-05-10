#!/usr/bin/env python3
"""
ZED + xArm GGCNN grasping demo.

Default hardware:
  Camera : ZED X Mini  SN 51737264
  Robot  : xArm 6     IP 192.168.10.214

Usage:
  python run_zed_grasp.py [robot_ip] [--camera-sn SN]

Exit:  Ctrl-C
"""

import os
import sys
import time
import signal
import argparse
import numpy as np
from queue import Queue

sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from camera.zed_camera import ZedCamera
from grasp.ggcnn_torch import TorchGGCNN
from grasp.robot_grasp import RobotGrasp

# ---------------------------------------------------------------------------
# Hardware defaults
# ---------------------------------------------------------------------------
DEFAULT_ROBOT_IP  = '192.168.10.214'
DEFAULT_CAMERA_SN = 51737264

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_FILE = os.path.join(os.path.dirname(__file__), '../../models/ggcnn_epoch_23_cornell')

# Robot drops into open-loop (track global max) when EEF is above this height.
OPEN_LOOP_HEIGHT = 340  # mm

GGCNN_IN_THREAD = False

# ---------------------------------------------------------------------------
# Camera-to-robot extrinsic calibration  (eye-in-hand)
#
# HANDEYE_R, HANDEYE_T = the (R, t) pair from your hand-eye calibration tool.
#
# CALIBRATION_DIRECTION controls how this is interpreted:
#   'camera_in_eef'  → R, t describe camera frame expressed in EEF frame (OpenCV convention).
#   'eef_in_camera'  → R, t describe EEF frame expressed in camera frame (some ROS tools).
#                      The code inverts (R, t) before use.
# Try one; if the arm aims in axis-swapped directions, switch to the other.
# ---------------------------------------------------------------------------
HANDEYE_R = np.array([
    [ 0.015840614173237524, -0.9997893550161611,    -0.013050691130470374 ],
    [ 0.999874218697159,     0.015849552873399033,  -0.0005817718284442383],
    [ 0.0007884969002334318,-0.01303983397446634,    0.9999146668604062   ],
])
HANDEYE_T = np.array([0.08674825163734796, -0.025515598862591318, 0.09614915695532039])
CALIBRATION_DIRECTION = 'camera_in_eef'   # OpenCV convention. If xy comes out swapped/rotated 90°, switch to 'eef_in_camera'.


def _rot_to_rpy_zyx(R):
    """Convert rotation matrix to (roll, pitch, yaw) using R = Rz * Ry * Rx (matches matrix_funcs.py)."""
    import math
    pitch = math.atan2(-R[2, 0], math.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2))
    sign  = 1.0 if math.cos(pitch) >= 0 else -1.0
    roll  = math.atan2(R[2, 1] * sign, R[2, 2] * sign)
    yaw   = math.atan2(R[1, 0] * sign, R[0, 0] * sign)
    return [roll, pitch, yaw]


if CALIBRATION_DIRECTION == 'eef_in_camera':
    # Invert: T_eef_camera = inverse(T_camera_eef)
    _R_used = HANDEYE_R.T
    _t_used = -_R_used @ HANDEYE_T
else:
    _R_used = HANDEYE_R
    _t_used = HANDEYE_T

# Variant G fix (verified by calibration_auto.py self-consistency test):
# the user's calibration tool returned t.z with the opposite sign convention
# from what the demo expects. Without this flip the system places the camera
# *below* the gripper flange, which is physically impossible. Negating t.z
# puts the camera above the flange where it actually is. The 6 winning variants
# (spread 1.8mm) only differed in translation; this was the physically valid one.
_t_used = np.array([_t_used[0], _t_used[1], -_t_used[2]])

_rpy = _rot_to_rpy_zyx(_R_used)
EULER_EEF_TO_COLOR_OPT   = [_t_used[0], _t_used[1], _t_used[2], _rpy[0], _rpy[1], _rpy[2]]
EULER_COLOR_TO_DEPTH_OPT = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # ZED depth is aligned to left cam

# ---------------------------------------------------------------------------
# Robot workspace and gripper geometry  (all mm)
# Tune these to match your table setup.
# ---------------------------------------------------------------------------
GRASPING_RANGE = [8, 900, -600, 600]   # [x_min, x_max, y_min, y_max]
DETECT_XYZ     = [300, 0, 400]           # home / detection position
RELEASE_XYZ    = [350, 250, 270]         # drop-off position. Must keep √(x²+y²+z²) within ~700mm reach for xArm 6 — including transit at lift_height.
LIFT_OFFSET_Z  = 50                      # lift above DETECT_XYZ[2] after pick/place
GRIPPER_Z_MM   = 15                      # Approach margin above the object. xArm TCP is configured at the fingertip, so this just adds a small safety gap to avoid table collision on overshoot. Use 0 to land exactly at the detected grasp point.
GRASPING_MIN_Z = -10                      # minimum allowed EEF flange z at grasp (mm)


# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='ZED + xArm GGCNN grasping demo')
    p.add_argument('robot_ip',  nargs='?', default=DEFAULT_ROBOT_IP,
                   help=f'xArm IP address (default: {DEFAULT_ROBOT_IP})')
    p.add_argument('--camera-sn', type=int, default=DEFAULT_CAMERA_SN,
                   help=f'ZED serial number (default: {DEFAULT_CAMERA_SN})')
    p.add_argument('--depth-mode', default='NEURAL_PLUS',
                   choices=['NEURAL_PLUS', 'NEURAL', 'ULTRA', 'QUALITY', 'PERFORMANCE'],
                   help='ZED depth mode (default: NEURAL_PLUS)')
    p.add_argument('--fps', type=int, default=30,
                   help='Camera FPS (default: 30)')
    p.add_argument('--confidence', type=int, default=60,
                   help='ZED confidence_threshold (1-100, lower = stricter). '
                        'Default 60 = drop points below 0.4 normalized confidence.')
    return p.parse_args()


def main():
    args = parse_args()

    print(f'Camera SN : {args.camera_sn}')
    print(f'Robot IP  : {args.robot_ip}')
    print(f'Calibration direction : {CALIBRATION_DIRECTION}')
    print(f'Camera-in-EEF t (m)   : '
          f'[{_t_used[0]:+.4f}, {_t_used[1]:+.4f}, {_t_used[2]:+.4f}]')
    print(f'Camera-in-EEF rpy(rad): '
          f'[{_rpy[0]:+.4f}, {_rpy[1]:+.4f}, {_rpy[2]:+.4f}]')
    print()

    # ---- camera ------------------------------------------------------------
    camera = ZedCamera(
        serial_number=args.camera_sn,
        fps=args.fps,
        depth_mode=args.depth_mode,
        confidence_threshold=args.confidence,
    )
    color_intrin, depth_intrin = camera.get_intrinsics()
    print(f'Camera intrinsics: '
          f'fx={depth_intrin.fx:.1f}  fy={depth_intrin.fy:.1f}  '
          f'cx={depth_intrin.cx:.1f}  cy={depth_intrin.cy:.1f}')

    DEPTH_CAM_K = np.array([
        [depth_intrin.fx, 0,               depth_intrin.ppx],
        [0,               depth_intrin.fy,  depth_intrin.ppy],
        [0,               0,                1               ],
    ])

    # ---- GGCNN -------------------------------------------------------------
    depth_img_que  = Queue(1)
    ggcnn_cmd_que  = Queue(1)

    ggcnn_config = {
        'MODEL_FILE':       MODEL_FILE,
        'OPEN_LOOP_HEIGHT': OPEN_LOOP_HEIGHT,
        'GGCNN_IN_THREAD':  GGCNN_IN_THREAD,
        'DEPTH_CAM_K':      DEPTH_CAM_K,
        'QUALITY_THRESHOLD': 0.5,   # reject grasps below this score (0..1). Higher = stricter, fewer ghost detections, but may drop valid grasps if too high.
    }
    ggcnn = TorchGGCNN(ggcnn_config, depth_img_que, ggcnn_cmd_que)
    time.sleep(1)

    # ---- robot -------------------------------------------------------------
    euler_opt = {
        'EULER_EEF_TO_COLOR_OPT':  EULER_EEF_TO_COLOR_OPT,
        'EULER_COLOR_TO_DEPTH_OPT': EULER_COLOR_TO_DEPTH_OPT,
    }
    grasp_config = {
        'GRASPING_RANGE': GRASPING_RANGE,
        'DETECT_XYZ':     DETECT_XYZ,
        'RELEASE_XYZ':    RELEASE_XYZ,
        'LIFT_OFFSET_Z':  LIFT_OFFSET_Z,
        'GRIPPER_Z_MM':   GRIPPER_Z_MM,
        'GRASPING_MIN_Z': GRASPING_MIN_Z,
        'MIN_RESULT_Z_MM': 250,
        'LOCK_RPY':        True,   # Lock wrist orientation to [180, 0, 0] until hand-eye calibration is done — prevents joint-limit singularities from bad yaw targets
    }
    grasp = RobotGrasp(args.robot_ip, ggcnn_cmd_que, euler_opt, grasp_config)

    # ---- graceful Ctrl-C exit ---------------------------------------------
    _running = [True]
    def _on_sigint(sig, frame):
        print('\nStopping...')
        _running[0] = False
    signal.signal(signal.SIGINT, _on_sigint)

    print('\nRunning — press Ctrl-C to stop.\n')

    crop_y_inx = -1
    crop_x_inx = -1
    frame_count = 0

    while grasp.is_alive() and _running[0]:
        color_image, depth_image = camera.get_images()

        # Compute crop indices once from first frame dimensions
        if crop_y_inx < 0:
            imh, imw = depth_image.shape
            crop_size = min(imh, imw, 500)
            crop_y_inx = max(0, imh - crop_size) // 2
            crop_x_inx = max(0, imw - crop_size) // 2
            print(f'Frame size: {imw}x{imh}  crop: {crop_size}x{crop_size} '
                  f'at ({crop_x_inx},{crop_y_inx})')

        robot_pos = grasp.get_eef_pose_m()

        grasp_img, result = ggcnn.get_grasp_img(depth_image, DEPTH_CAM_K, robot_pos[2])
        if result:
            if not ggcnn_cmd_que.empty():
                ggcnn_cmd_que.get()
            ggcnn_cmd_que.put([robot_pos, result])
            x, y, z, ang, width, depth_center = result
            if frame_count % 30 == 0:
                print(f'[{frame_count:6d}] grasp xyz=({x:.3f}, {y:.3f}, {z:.3f})m  '
                      f'ang={np.degrees(ang):.1f}deg  '
                      f'eef_z={robot_pos[2]*1000:.0f}mm')
        else:
            if frame_count % 30 == 0:
                print(f'[{frame_count:6d}] no grasp candidate  eef_z={robot_pos[2]*1000:.0f}mm')

        frame_count += 1

    camera.stop()
    print('Camera closed.')


if __name__ == '__main__':
    main()
