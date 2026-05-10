#!/usr/bin/env python3
"""
Fully automatic hand-eye calibration verifier.

Place ANY object on the table where the camera can see it.
Run this script.  It will:
  1. Move the arm to a 5-pose grid around DETECT_XYZ (±30mm in x and y).
  2. At each pose, find the *closest* point in the depth image — the object.
  3. Project that point to robot-base coordinates using each candidate
     calibration variant.
  4. The variant whose projected world point is most CONSISTENT across the
     5 poses (= small variance) is the correct one — because the object
     didn't physically move.
  5. Print a ranking and write the winner to disk so we can use it.

No user input or measurements required.

Usage:
  SCRIPT=calibration_auto.py bash docker_run.sh
"""

import os
import sys
import time
import math
import json
import argparse
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from camera.zed_camera import ZedCamera
from grasp.helpers.matrix_funcs import euler2mat, convert_pose
from xarm.wrapper import XArmAPI

DEFAULT_ROBOT_IP   = '192.168.10.214'
DEFAULT_CAMERA_SN  = 51737264
DETECT_XYZ         = [300, 0, 400]
DETECT_RPY_DEG     = [180, 0, 0]
SAVE_DIR           = '/opt/daily_robotics/temp_output/calibration_auto'
PROBE_OFFSETS_MM   = [
    ( 0,    0),
    (+30,   0),
    (-30,   0),
    ( 0,  +30),
    ( 0,  -30),
]   # (dx, dy) probe positions added to DETECT_XYZ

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


def find_closest_object(depth_image, intrin, central_window=600):
    """
    Return the (u, v, depth_m) pixel of the closest object in the central
    window of the depth image.  We use median-of-percentile to be noise robust.
    """
    H, W = depth_image.shape
    cy, cx = H // 2, W // 2
    half = central_window // 2
    y0, y1 = max(0, cy - half), min(H, cy + half)
    x0, x1 = max(0, cx - half), min(W, cx + half)
    window = depth_image[y0:y1, x0:x1]

    valid = np.isfinite(window) & (window > 0.05) & (window < 2.0)
    if not valid.any():
        return None

    # Lowest 0.5 percentile of valid depths defines "the object"
    valid_depths = window[valid]
    p_low = float(np.percentile(valid_depths, 0.5))
    p_hi  = p_low + 0.020   # 20mm above the closest

    # Pixels belonging to the closest surface
    mask = valid & (window >= p_low) & (window <= p_hi)
    if mask.sum() < 30:
        return None

    rows, cols = np.where(mask)
    u_local = float(np.mean(cols))
    v_local = float(np.mean(rows))
    depth_m = float(np.median(window[mask]))
    u = u_local + x0
    v = v_local + y0
    return u, v, depth_m


def project_to_world(u, v, depth_m, intrin, eef_pose_m, R_used, t_used):
    x_cam = (u - intrin.cx) / intrin.fx * depth_m
    y_cam = (v - intrin.cy) / intrin.fy * depth_m
    z_cam = depth_m
    rpy = rot_to_rpy(R_used)
    euler_eef_to_cam = [t_used[0], t_used[1], t_used[2], rpy[0], rpy[1], rpy[2]]
    p_cam_pose = [x_cam, y_cam, z_cam, 0.0, 0.0, 0.0]
    mat_cam_in_base = euler2mat(eef_pose_m) * euler2mat(euler_eef_to_cam)
    p_base = convert_pose(p_cam_pose, mat_cam_in_base)
    return np.array(p_base[:3]) * 1000.0   # mm


def variants(R, t):
    R_T  = R.T
    out  = []
    out.append(('A camera_in_eef',          R,    t))
    out.append(('B eef_in_camera',          R_T,  -R_T @ t))
    out.append(('C R, -R·t',                R,    -R @ t))
    out.append(('D R^T, t',                 R_T,  t))
    out.append(('E A with t.x negated',     R,    np.array([-t[0],  t[1],  t[2]])))
    out.append(('F A with t.y negated',     R,    np.array([ t[0], -t[1],  t[2]])))
    out.append(('G A with t.z negated',     R,    np.array([ t[0],  t[1], -t[2]])))
    out.append(('H A with t.x↔t.y swap',    R,    np.array([ t[1],  t[0],  t[2]])))
    out.append(('I B with t.x negated',     R_T,  np.array([-( -R_T @ t)[0], (-R_T @ t)[1], (-R_T @ t)[2]])))
    out.append(('J B with t.y negated',     R_T,  np.array([(-R_T @ t)[0], -(-R_T @ t)[1], (-R_T @ t)[2]])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('robot_ip', nargs='?', default=DEFAULT_ROBOT_IP)
    ap.add_argument('--camera-sn', type=int, default=DEFAULT_CAMERA_SN)
    args = ap.parse_args()

    os.makedirs(SAVE_DIR, exist_ok=True)
    print('=== Automatic hand-eye calibration verifier ===\n')
    print('Make sure ONE object is on the table within camera view (small box,')
    print('a coffee cup, anything closer than the table).  No need to measure it.')
    print()

    arm = XArmAPI(args.robot_ip)
    arm.motion_enable(True); arm.clean_error()
    arm.set_mode(0); arm.set_state(0)
    time.sleep(0.5)
    try:
        tcp_offset = arm.tcp_offset
    except Exception:
        tcp_offset = None
    print(f'TCP offset on arm: {tcp_offset}')

    cam = ZedCamera(serial_number=args.camera_sn, fps=30, depth_mode='NEURAL')
    intrin, _ = cam.get_intrinsics()
    print(f'Intrinsics: fx={intrin.fx:.1f} fy={intrin.fy:.1f} '
          f'cx={intrin.cx:.1f} cy={intrin.cy:.1f}')

    # Warm-up
    for _ in range(20):
        cam.get_images()

    observations = []
    for i, (dx, dy) in enumerate(PROBE_OFFSETS_MM):
        target_x = DETECT_XYZ[0] + dx
        target_y = DETECT_XYZ[1] + dy
        target_z = DETECT_XYZ[2]
        print(f'\n[pose {i+1}/{len(PROBE_OFFSETS_MM)}] '
              f'moving to ({target_x},{target_y},{target_z}) ...')
        arm.set_position(z=target_z, wait=True)
        arm.set_position(x=target_x, y=target_y, z=target_z,
                         roll=DETECT_RPY_DEG[0], pitch=DETECT_RPY_DEG[1], yaw=DETECT_RPY_DEG[2],
                         wait=True)
        time.sleep(0.6)

        # Wait for fresh depth
        for _ in range(5):
            _, depth = cam.get_images()
        time.sleep(0.2)
        _, depth = cam.get_images()

        ret, pos = arm.get_position(is_radian=True)
        eef_m = [pos[0]*0.001, pos[1]*0.001, pos[2]*0.001,
                 pos[3], pos[4], pos[5]]

        feat = find_closest_object(depth, intrin)
        if feat is None:
            print('  !! could not locate closest object; aborting.')
            cam.stop(); arm.disconnect(); return
        u, v, d = feat
        print(f'  feature pixel = ({u:.0f}, {v:.0f})  depth = {d*1000:.1f} mm  '
              f'arm reports = ({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f})')
        observations.append({'eef_m': eef_m, 'u': u, 'v': v, 'depth_m': d})

    print('\n=== Variant ranking (lower variance = more consistent = correct) ===\n')

    cands = variants(HANDEYE_R, HANDEYE_T)
    rows = []
    for label, R_used, t_used in cands:
        worlds = []
        for o in observations:
            w = project_to_world(o['u'], o['v'], o['depth_m'], intrin,
                                 o['eef_m'], R_used, t_used)
            worlds.append(w)
        worlds = np.array(worlds)
        std    = worlds.std(axis=0)
        spread = float(np.linalg.norm(std))
        mean   = worlds.mean(axis=0)
        rows.append((spread, label, R_used, t_used, worlds, mean, std))

    rows.sort(key=lambda r: r[0])
    for rank, (spread, label, R_used, t_used, worlds, mean, std) in enumerate(rows):
        marker = ' <-- BEST' if rank == 0 else ''
        rpy_d = [math.degrees(a) for a in rot_to_rpy(R_used)]
        print(f'{label:30s} '
              f'spread={spread:7.1f} mm   '
              f'std=({std[0]:6.1f},{std[1]:6.1f},{std[2]:6.1f}) mm   '
              f'mean_world=({mean[0]:+7.1f},{mean[1]:+7.1f},{mean[2]:+7.1f}) mm   '
              f't=({t_used[0]*1000:+6.1f},{t_used[1]*1000:+6.1f},{t_used[2]*1000:+6.1f}) '
              f'rpy=({rpy_d[0]:+6.1f},{rpy_d[1]:+6.1f},{rpy_d[2]:+6.1f}) deg'
              f'{marker}')
        if rank == 0:
            print('  per-pose world (mm):')
            for i, w in enumerate(worlds):
                d = w - mean
                print(f'     pose {i+1}: ({w[0]:+7.1f},{w[1]:+7.1f},{w[2]:+7.1f})  '
                      f'Δ from mean=({d[0]:+5.1f},{d[1]:+5.1f},{d[2]:+5.1f})')

    # Save winner to JSON
    best = rows[0]
    spread, label, R_used, t_used, worlds, mean, std = best
    rpy = rot_to_rpy(R_used)
    out = {
        'winner_label': label,
        'spread_mm': spread,
        'std_mm': std.tolist(),
        'mean_world_mm': mean.tolist(),
        'R_eef_to_cam': R_used.tolist(),
        't_eef_to_cam_m': [float(v) for v in t_used],
        'rpy_eef_to_cam_rad': rpy,
        'rpy_eef_to_cam_deg': [math.degrees(v) for v in rpy],
        'EULER_EEF_TO_COLOR_OPT': [float(t_used[0]), float(t_used[1]), float(t_used[2]),
                                   rpy[0], rpy[1], rpy[2]],
    }
    out_path = os.path.join(SAVE_DIR, 'best_calibration.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nWrote winner to {out_path}\n')
    print('Copy these into run_zed_grasp.py:')
    print(f'  EULER_EEF_TO_COLOR_OPT = {out["EULER_EEF_TO_COLOR_OPT"]}')

    arm.set_position(x=DETECT_XYZ[0], y=DETECT_XYZ[1], z=DETECT_XYZ[2],
                     roll=DETECT_RPY_DEG[0], pitch=DETECT_RPY_DEG[1], yaw=DETECT_RPY_DEG[2],
                     wait=True)
    cam.stop(); arm.disconnect()


if __name__ == '__main__':
    main()
