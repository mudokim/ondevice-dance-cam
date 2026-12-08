#!/usr/bin/env bash
# "L을 가져가" with two USB cameras, 9:16 portrait output, camera switch by arms crossed in an X.
# Pose, move classifier and camera moves are the same as run_cam.sh (camera 1); camera 2 is shown as is.
#   bash run_2cam_trend.sh                  # Q / Esc: stop and save, C: switch by hand
#   bash run_2cam_trend.sh --duration 30
#   CAM1=0 CAM2=2 bash run_2cam_trend.sh
#   POSE=models/yolov8-n-pose_640x640.dxnn bash run_2cam_trend.sh   # back to YOLOv8n-Pose 640
# Capture 1280x960 + mp4v recording keep ~30 fps with two cameras (1600x1200 + x264 dropped to ~21-25 fps).
# Sound: the microphone of camera 1, added to the saved video. --audio off to record without it.
#   bash run_2cam_trend.sh --record off                          # live only: lowest delay
#   bash run_2cam_trend.sh --cam-size 1600x1200 --record x264    # sharper file, lower fps
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ~/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
mkdir -p runs_pi
exec python3 pi_live.py --src "${CAM1:-0}" --src2 "${CAM2:-2}" --portrait crop --x-detector model \
  --cam-fps 30 --mode async --show --cam-size 1280x960 --record mp4v --audio auto \
  --pose "${POSE:-models/YOLOV5Pose_PPU.dxnn}" --clf models/cnn2d.dxnn \
  --labels models/cnn2d_labels.json --effects presets/trend_effects.json \
  --out "runs_pi/2cam_$(date +%Y%m%d_%H%M%S).mp4" "$@"
