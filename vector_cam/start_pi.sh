#!/usr/bin/env bash
# Use the existing DEEPX runtime. This launcher never installs the PC/PyTorch stack.
set -euo pipefail
cd -- "$(dirname -- "$0")"
model="${1:-models/yolov8-n-pose_640x640.dxnn}"
source_input="${2:-auto}"
if (( $# >= 2 )); then shift 2; elif (( $# == 1 )); then shift; fi
dx_app_py="${GESTURECAM_DX_APP_PY:-$HOME/dx-all-suite/dx-runtime/dx_app/src/python_example}"
if [[ ! -f "$model" ]]; then
  echo "포즈 모델이 없습니다: $model" >&2
  echo '사용법: bash start_pi.sh /실제경로/yolov8-n-pose_640x640.dxnn [카메라번호 또는 영상경로]' >&2
  exit 2
fi
if [[ ! -d "$dx_app_py" ]]; then
  echo "dx_app Python 폴더가 없습니다: $dx_app_py" >&2
  echo 'GESTURECAM_DX_APP_PY 환경변수를 실제 dx_app/src/python_example 경로로 지정하세요.' >&2
  exit 2
fi
candidates=()
if [[ -n "${GESTURECAM_PI_PYTHON:-}" ]]; then
  candidates+=("$GESTURECAM_PI_PYTHON")
else
  candidates+=("$(command -v python3 || true)"
    "$HOME/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python"
    "$HOME/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python3")
fi
pi_python=''
for candidate in "${candidates[@]}"; do
  [[ -x "$candidate" ]] || continue
  if "$candidate" -c 'import sys; sys.path.insert(0,sys.argv[1]); import cv2,numpy,dx_engine; from common.processors import LetterboxPreprocessor,YOLOv8PosePostprocessor' "$dx_app_py" >/dev/null 2>&1; then
    pi_python="$candidate"
    break
  fi
done
if [[ -z "$pi_python" ]]; then
  echo 'OpenCV·NumPy·dx_engine·dx_app를 불러올 수 있는 DEEPX Python 환경을 찾지 못했습니다.' >&2
  echo '기존 DEEPX 가상환경을 활성화하거나 GESTURECAM_PI_PYTHON에 해당 Python 실행 파일을 지정하세요.' >&2
  exit 3
fi
show_args=()
if [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]]; then show_args+=(--show); fi
printf 'DEEPX pose NPU | %s | source %s\n' "$pi_python" "$source_input"
exec "$pi_python" gesture_cam.py --src "$source_input" --dxnn "$model" \
  --dx-app-py "$dx_app_py" --hud --max-size 960 "${show_args[@]}" "$@"
