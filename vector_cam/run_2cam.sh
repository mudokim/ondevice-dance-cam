#!/usr/bin/env bash
# 카메라 2대 + 벡터 방식 + 학습 모델(X자)로 카메라 전환. 규칙 판정으로 되돌리려면 --x-detector rule. 뒤에 붙인 옵션이 앞의 설정보다 우선한다.
#   bash run_2cam.sh                      # 카메라 1을 세워 둔 경우
#   bash run_2cam.sh --portrait cw --cam-width 1280 --cam-height 720   # 눕힌 경우 (거꾸로면 ccw)
#   MODEL=models/yolov8n-pose_416.dxnn CAM1=0 CAM2=2 bash run_2cam.sh
set -euo pipefail
cd -- "$(dirname -- "$0")"
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
exec bash start_pi.sh "${MODEL:-models/YOLOV5Pose_PPU.dxnn}" "${CAM1:-0}" --src2 "${CAM2:-2}" \
  --portrait crop --max-size 1280 --x-detector model --audio auto "$@"
