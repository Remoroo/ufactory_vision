#!/usr/bin/env python3
"""
Hand-eye calibration probe.

Moves the arm to a known home pose, then for a fixed test pixel in the
camera image, prints WHERE THE SYSTEM THINKS THAT PIXEL IS in robot
base coordinates — for both calibration interpretations.

You then physically measure where that pixel actually points on the
table (e.g. tape an X under the projected center, then measure with a
ruler from the robot base), and compare with the printed values.

Usage:
  python3 calibration_probe.py [robot_ip] [--camera-sn SN]
"""

import os
import sys
import time
import math
import argparse
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from camera.zed_camera import ZedCamera
from grasp.helpers.matrix_funcs import euler2mat, mat2euler, convert_pose
from xarm.wrapper import XArmAPI

DEFAULT_ROBOT_IP  = '192.168.10.214'
DEFAULT_CAMERA_SN = 51737264

DETECT_XYZ = [300, 0, 400]   # same as run_zed_grasp.py — keep in sync
DETECT_RPY = [180, 0, 0]     # roll/pitch/yaw degrees

HANDEYE_R = np.array([
    [-0.0010115328938490296, -0.9997473467233569,  -0.02245483290574879 ],
    [ 0.9999975491144136,    -0.0009670531181105482, -0.0019916258547598036],
    [ 0.001969407647800898,  -0.02245679246660328,  0.9997458746629714  ],
])
HANDEYE_T = np.array([0.08472466178984868, -0.024718532653966417, 0.09560187309263676])


def rot_to_rpy(R):
    pitch = math.atan2(-R[2, 0], math.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2))
    sign  = 1.0 if math.cos(pitch) >= 0 else -1.0
    roll  = math.atan2(R[2, 1] * sign, R[2, 2] * sign)
    yaw   = math.atan2(R[1, 0] * sign, R[0, 0] * sign)
    return [roll, pitch, yaw]


def make_euler(R, t):
    rpy = rot_to_rpy(R)
    return [t[0], t[1], t[2], rpy[0], rpy[1], rpy[2]]


def project_to_world(pix_uv, depth_m, intrin, eef_pose_m, euler_eef_to_cam):
    """Project a pixel + depth to robot base frame using a given calibration."""
    u, v = pix_uv
    x_cam = (u - intrin.cx) / intrin.fx * depth_m
    y_cam = (v - intrin.cy) / intrin.fy * depth_m
    z_cam = depth_m
    p_cam_pose = [x_cam, y_cam, z_cam, 0.0, 0.0, 0.0]
    mat_cam_in_base = euler2mat(eef_pose_m) * euler2mat(euler_eef_to_cam)
    p_base = convert_pose(p_cam_pose, mat_cam_in_base)
    return p_base[:3], (x_cam, y_cam, z_cam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('robot_ip', nargs='?', default=DEFAULT_ROBOT_IP)
    ap.add_argument('--camera-sn', type=int, default=DEFAULT_CAMERA_SN)
    ap.add_argument('--probe-pixel', nargs=2, type=int, metavar=('U', 'V'),
                    help='Image pixel (col row) to probe. Default: image center.')
    args = ap.parse_args()

    print('=== Hand-eye calibration probe ===\n')

    arm = XArmAPI(args.robot_ip)
    arm.motion_enable(True); arm.clean_error()
    arm.set_mode(0); arm.set_state(0)
    time.sleep(0.5)
    print(f'Moving arm to home {DETECT_XYZ} {DETECT_RPY} ...')
    arm.set_position(z=DETECT_XYZ[2], wait=True)
    arm.set_position(x=DETECT_XYZ[0], y=DETECT_XYZ[1], z=DETECT_XYZ[2],
                     roll=DETECT_RPY[0], pitch=DETECT_RPY[1], yaw=DETECT_RPY[2],
                     wait=True)
    time.sleep(1.0)

    ret, pos = arm.get_position(is_radian=True)
    eef_m = [pos[0]*0.001, pos[1]*0.001, pos[2]*0.001, pos[3], pos[4], pos[5]]
    print(f'Arm at: x={pos[0]:.1f} y={pos[1]:.1f} z={pos[2]:.1f}  '
          f'rpy_rad=({pos[3]:.4f},{pos[4]:.4f},{pos[5]:.4f})')

    cam = ZedCamera(serial_number=args.camera_sn, fps=30, depth_mode='NEURAL')
    intrin, _ = cam.get_intrinsics()
    print(f'Intrinsics: fx={intrin.fx:.1f} fy={intrin.fy:.1f} '
          f'cx={intrin.cx:.1f} cy={intrin.cy:.1f}')

    # warm up — first frames sometimes have invalid depth
    for _ in range(10):
        _, depth = cam.get_images()

    if args.probe_pixel:
        u, v = args.probe_pixel
    else:
        u, v = int(intrin.cx), int(intrin.cy)
    print(f'\nProbe pixel: (u={u}, v={v})  '
          f'[image center]' if not args.probe_pixel else '')

    # take median depth over a small window for stability
    win = 5
    patch = depth[v-win:v+win+1, u-win:u+win+1]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size == 0:
        print('!! No valid depth at probe pixel. Aim camera at table and retry.')
        cam.stop(); arm.disconnect(); return
    depth_m = float(np.median(valid))
    print(f'Depth at pixel : {depth_m*1000:.1f} mm  '
          f'({valid.size}/{patch.size} valid samples)')

    print('\n--- Interpretation A: HANDEYE = camera frame in EEF frame ---')
    cam_in_eef_A = make_euler(HANDEYE_R, HANDEYE_T)
    p_base_A, p_cam = project_to_world(
        (u, v), depth_m, intrin, eef_m, cam_in_eef_A)
    print(f'  p_camera = ({p_cam[0]*1000:+.1f}, {p_cam[1]*1000:+.1f}, {p_cam[2]*1000:+.1f}) mm')
    print(f'  p_world  = ({p_base_A[0]*1000:+.1f}, {p_base_A[1]*1000:+.1f}, {p_base_A[2]*1000:+.1f}) mm')

    print('\n--- Interpretation B: HANDEYE = EEF frame in camera frame  (inverted) ---')
    R_inv = HANDEYE_R.T
    t_inv = -R_inv @ HANDEYE_T
    cam_in_eef_B = make_euler(R_inv, t_inv)
    p_base_B, _ = project_to_world(
        (u, v), depth_m, intrin, eef_m, cam_in_eef_B)
    print(f'  p_world  = ({p_base_B[0]*1000:+.1f}, {p_base_B[1]*1000:+.1f}, {p_base_B[2]*1000:+.1f}) mm')

    print('\n--- Interpretation C: HANDEYE swap conventions  (R as-is, t inverted) ---')
    cam_in_eef_C = make_euler(HANDEYE_R, -HANDEYE_R @ HANDEYE_T)
    p_base_C, _ = project_to_world(
        (u, v), depth_m, intrin, eef_m, cam_in_eef_C)
    print(f'  p_world  = ({p_base_C[0]*1000:+.1f}, {p_base_C[1]*1000:+.1f}, {p_base_C[2]*1000:+.1f}) mm')

    print('\n--- Interpretation D: HANDEYE swap conventions  (R inverted, t as-is) ---')
    cam_in_eef_D = make_euler(HANDEYE_R.T, HANDEYE_T)
    p_base_D, _ = project_to_world(
        (u, v), depth_m, intrin, eef_m, cam_in_eef_D)
    print(f'  p_world  = ({p_base_D[0]*1000:+.1f}, {p_base_D[1]*1000:+.1f}, {p_base_D[2]*1000:+.1f}) mm')

    print('\n=== Now physically measure: ===')
    print(f'  Pixel (u={u}, v={v}) in the camera image looks at a real point')
    print(f'  on your table.  Tape a marker exactly under that point and')
    print(f'  measure its (x, y, z) in the ROBOT BASE FRAME (mm).')
    print(f'  Then pick the interpretation (A/B/C/D) whose p_world matches.\n')

    cam.stop()
    arm.disconnect()


if __name__ == '__main__':
    main()
