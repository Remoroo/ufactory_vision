#!/usr/bin/env python3
"""
Hand-eye calibration verification.

What it does:
  1. Moves arm to home pose, captures a single frame.
  2. Saves the color image to disk so you can open it and pick points.
  3. Prints the camera intrinsics, arm pose, and current calibration.
  4. Then, for each (u, v, x_world, y_world, z_world) tuple you enter, it
     tries 16 candidate calibration variants (4 directions × 4 rotation
     swaps) and reports which one is closest to your measurement.

This will pinpoint whether the issue is:
  * direction (camera_in_eef vs eef_in_camera)
  * a swapped axis in the calibration matrix
  * just bad calibration (residual error too large in every variant)

Workflow:
  - Tape a marker (or use a corner of an object) at a position you can
    physically measure in robot base coords.  Use a ruler/tape from the
    robot base origin.  E.g. exactly 400mm in front of base, on the table.
  - Find the (u, v) pixel of that marker in the saved color image.
  - Enter:  u v x_world_mm y_world_mm z_world_mm
  - Repeat for 3-5 different points spread across the workspace.
  - Tool prints the variant with the smallest total error.
"""

import os
import sys
import time
import math
import argparse
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from camera.zed_camera import ZedCamera
from grasp.helpers.matrix_funcs import euler2mat, convert_pose
from xarm.wrapper import XArmAPI

DEFAULT_ROBOT_IP  = '192.168.10.214'
DEFAULT_CAMERA_SN = 51737264
DETECT_XYZ        = [300, 0, 400]
DETECT_RPY_DEG    = [180, 0, 0]
SAVE_DIR          = '/opt/daily_robotics/temp_output/calibration_verify'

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


def project_pixel_to_world(u, v, depth_m, intrin, eef_pose_m, R_used, t_used):
    """Project image pixel → camera-frame point → world frame."""
    x_cam = (u - intrin.cx) / intrin.fx * depth_m
    y_cam = (v - intrin.cy) / intrin.fy * depth_m
    z_cam = depth_m

    rpy = rot_to_rpy(R_used)
    euler_eef_to_cam = [t_used[0], t_used[1], t_used[2], rpy[0], rpy[1], rpy[2]]

    p_cam_pose      = [x_cam, y_cam, z_cam, 0.0, 0.0, 0.0]
    mat_cam_in_base = euler2mat(eef_pose_m) * euler2mat(euler_eef_to_cam)
    p_base          = convert_pose(p_cam_pose, mat_cam_in_base)
    return np.array(p_base[:3]) * 1000.0   # mm


def candidate_variants(R, t):
    """Generate calibration variants to try."""
    variants = []

    # 4 direction interpretations
    R_T = R.T
    minusRTt = -R_T @ t
    minusRt  = -R @ t
    variants.append(('A: camera_in_eef (R, t)',                 R,    t))
    variants.append(('B: eef_in_camera (R^T, -R^T·t)',          R_T,  minusRTt))
    variants.append(('C: R, -R·t',                              R,    minusRt))
    variants.append(('D: R^T, t',                               R_T,  t))

    # Some calibration tools swap axes in t.  Add swap variants on the best 2.
    swap_yz = np.array([t[0], t[2], t[1]])
    swap_xz = np.array([t[2], t[1], t[0]])
    swap_xy = np.array([t[1], t[0], t[2]])
    neg_x   = np.array([-t[0], t[1], t[2]])
    neg_y   = np.array([t[0], -t[1], t[2]])
    neg_z   = np.array([t[0], t[1], -t[2]])

    variants.append(('E: A with t.x negated',                   R,    neg_x))
    variants.append(('F: A with t.y negated',                   R,    neg_y))
    variants.append(('G: A with t.z negated',                   R,    neg_z))
    variants.append(('H: A with t.x↔t.y',                       R,    swap_xy))

    return variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('robot_ip', nargs='?', default=DEFAULT_ROBOT_IP)
    ap.add_argument('--camera-sn', type=int, default=DEFAULT_CAMERA_SN)
    ap.add_argument('--no-move', action='store_true',
                    help='Do not command the arm to move; use whatever pose it is in now.')
    args = ap.parse_args()

    os.makedirs(SAVE_DIR, exist_ok=True)
    print('=== Hand-eye calibration verifier ===\n')

    arm = XArmAPI(args.robot_ip)
    arm.motion_enable(True); arm.clean_error()
    arm.set_mode(0); arm.set_state(0)
    time.sleep(0.5)

    if not args.no_move:
        print(f'Moving arm to home {DETECT_XYZ} {DETECT_RPY_DEG} ...')
        arm.set_position(z=DETECT_XYZ[2], wait=True)
        arm.set_position(x=DETECT_XYZ[0], y=DETECT_XYZ[1], z=DETECT_XYZ[2],
                         roll=DETECT_RPY_DEG[0], pitch=DETECT_RPY_DEG[1], yaw=DETECT_RPY_DEG[2],
                         wait=True)
        time.sleep(1.0)

    ret, pos = arm.get_position(is_radian=True)
    eef_m = [pos[0]*0.001, pos[1]*0.001, pos[2]*0.001, pos[3], pos[4], pos[5]]
    try:
        tcp_offset = arm.tcp_offset
    except Exception:
        tcp_offset = None
    print(f'Arm pose (mm,deg): x={pos[0]:.1f} y={pos[1]:.1f} z={pos[2]:.1f}  '
          f'r={math.degrees(pos[3]):.2f} p={math.degrees(pos[4]):.2f} y={math.degrees(pos[5]):.2f}')
    print(f'TCP offset      : {tcp_offset}')

    cam = ZedCamera(serial_number=args.camera_sn, fps=30, depth_mode='NEURAL')
    intrin, _ = cam.get_intrinsics()
    print(f'Intrinsics      : fx={intrin.fx:.2f} fy={intrin.fy:.2f} '
          f'cx={intrin.cx:.2f} cy={intrin.cy:.2f}')

    # Warm up + capture
    for _ in range(15):
        color, depth = cam.get_images()
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    color_path = os.path.join(SAVE_DIR, f'color_{timestamp}.png')
    depth_path = os.path.join(SAVE_DIR, f'depth_{timestamp}.npy')
    try:
        import cv2
        cv2.imwrite(color_path, color)
    except Exception:
        # fall back to ZED's writer
        from pyzed import sl
        m = sl.Mat()
        cam._cam.retrieve_image(m, sl.VIEW.LEFT)
        m.write(color_path)
    np.save(depth_path, depth)
    print(f'\nSaved color: {color_path}')
    print(f'Saved depth: {depth_path}\n')

    print('Calibration translation (m):', HANDEYE_T)
    print('Calibration rotation (R):')
    print(HANDEYE_R)

    print('\n=== Enter ground-truth points ===')
    print('Open the saved color PNG, identify a feature whose position you can')
    print('measure in robot-base coordinates (mm).  Then enter:')
    print('  u_pixel  v_pixel  x_world  y_world  z_world')
    print('Enter as many points as you like (3-5 spread across the workspace is ideal).')
    print('Press Enter on an empty line to finish and see the result.\n')

    measurements = []
    while True:
        try:
            line = input('point> ').strip()
        except EOFError:
            break
        if not line:
            break
        try:
            parts = line.split()
            u = int(parts[0]); v = int(parts[1])
            xw = float(parts[2]); yw = float(parts[3]); zw = float(parts[4])
        except Exception as e:
            print(f'  bad input ({e}). format: u v x y z')
            continue

        # Look up depth in a small window for robustness
        win = 5
        patch = depth[max(0,v-win):v+win+1, max(0,u-win):u+win+1]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size == 0:
            print(f'  no valid depth at pixel ({u},{v}). pick another.')
            continue
        d_m = float(np.median(valid))
        print(f'  depth at ({u},{v}) = {d_m*1000:.1f} mm   '
              f'(actual world: {xw:.0f},{yw:.0f},{zw:.0f} mm)')
        measurements.append({'u': u, 'v': v, 'depth_m': d_m,
                             'world_actual_mm': np.array([xw, yw, zw])})

    if not measurements:
        print('\nNo points entered.  Exiting.')
        cam.stop(); arm.disconnect(); return

    print('\n=== Variant comparison ===\n')
    variants = candidate_variants(HANDEYE_R, HANDEYE_T)

    rows = []
    for label, R_used, t_used in variants:
        errs = []
        rows_pred = []
        for m in measurements:
            pred = project_pixel_to_world(m['u'], m['v'], m['depth_m'],
                                          intrin, eef_m, R_used, t_used)
            err  = pred - m['world_actual_mm']
            errs.append(np.linalg.norm(err))
            rows_pred.append((pred, err))
        mean_err = np.mean(errs)
        rows.append((mean_err, label, R_used, t_used, rows_pred))

    rows.sort(key=lambda r: r[0])
    for rank, (mean_err, label, R_used, t_used, rows_pred) in enumerate(rows):
        marker = ' <-- BEST' if rank == 0 else ''
        rpy = rot_to_rpy(R_used)
        print(f'{label}  mean_err={mean_err:7.1f} mm   '
              f't=({t_used[0]*1000:+7.1f},{t_used[1]*1000:+7.1f},{t_used[2]*1000:+7.1f}) mm   '
              f'rpy=({math.degrees(rpy[0]):+6.1f},{math.degrees(rpy[1]):+6.1f},{math.degrees(rpy[2]):+6.1f}) deg'
              f'{marker}')
        if rank < 3:
            for (pred, err), m in zip(rows_pred, measurements):
                print(f'     ({m["u"]:4d},{m["v"]:4d}) → pred=({pred[0]:+6.1f},{pred[1]:+6.1f},{pred[2]:+6.1f}) '
                      f'actual=({m["world_actual_mm"][0]:+6.1f},{m["world_actual_mm"][1]:+6.1f},{m["world_actual_mm"][2]:+6.1f}) '
                      f'err=({err[0]:+6.1f},{err[1]:+6.1f},{err[2]:+6.1f})')
            print()

    cam.stop(); arm.disconnect()


if __name__ == '__main__':
    main()
