#!/usr/bin/env bash
# Run a script (default run_zed_grasp.py) inside the remoroo:aarch64 container.
#
# Usage:
#   bash docker_run.sh                                   # default: run_zed_grasp.py
#   bash docker_run.sh [robot_ip] [--camera-sn SN]        # default with args
#   SCRIPT=calibration_probe.py bash docker_run.sh        # alternative script

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT:-run_zed_grasp.py}"

sudo docker run --rm -it \
    --network host \
    --runtime nvidia \
    --gpus all \
    --privileged \
    -v /opt/daily_robotics/apps/remoroo_robot:/opt/daily_robotics/apps/remoroo_robot \
    -v /tmp:/tmp \
    -v /dev:/dev \
    -v /var/nvidia/nvcam/settings/:/var/nvidia/nvcam/settings/ \
    -v /etc/systemd/system/zed_x_daemon.service:/etc/systemd/system/zed_x_daemon.service \
    -v /usr/local/zed/settings/:/usr/local/zed/settings/:ro \
    -v /usr/HOME/zed_docker_ai/:/usr/local/zed/resources/ \
    -w "${SCRIPT_DIR}" \
    remoroo:aarch64 \
    python3 "${SCRIPT}" "$@"
