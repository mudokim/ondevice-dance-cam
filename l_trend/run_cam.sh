#!/usr/bin/env bash
# Pi 5 + M1: USB camera -> pose -> "L을 가져가" move classifier -> camera moves, shown on the Pi screen.
#   bash run_cam.sh                 # until Q / Esc in the window
#   bash run_cam.sh --duration 30   # stop after 30 s
#   bash run_cam.sh --portrait off  # landscape (default is 9:16 portrait)
#   POSE=models/yolov8-n-pose_640x640.dxnn bash run_cam.sh   # back to YOLOv8n-Pose 640
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ~/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
mkdir -p runs_pi
exec python3 pi_live.py --src 0 --cam-fps 30 --mode async --show --portrait crop \
  --pose "${POSE:-models/YOLOV5Pose_PPU.dxnn}" --clf models/cnn2d.dxnn \
  --labels models/cnn2d_labels.json --effects presets/trend_effects.json \
  --out "runs_pi/cam_$(date +%Y%m%d_%H%M%S).mp4" "$@"
