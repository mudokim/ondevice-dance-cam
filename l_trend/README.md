# l_trend: 동작을 분류해서 연출하기

"L을 가져가" 춤의 동작 6개를 분류하고, 동작마다 정해 둔 카메라 연출을 한다.

## 실행 (Pi 5 + M1)

```bash
# models/ 에 YOLOV5Pose_PPU.dxnn (DEEPX 제공) 을 먼저 복사한다
bash run_cam.sh                      # 카메라 1대, 세로
bash run_cam.sh --portrait off       # 가로
bash run_2cam_trend.sh               # 카메라 2대 + 소리 + X자 전환
bash run_2cam_trend.sh --duration 30
POSE=models/yolov8-n-pose_640x640.dxnn bash run_cam.sh   # 예전 포즈 모델(YOLOv8n-Pose 640)
```

포즈 모델 기본값은 YOLOv5-Pose PPU 640이다 (추론 약 12.5 ms, v8n 640의 절반).
분류기 `cnn2d`는 v8n 640 좌표로 학습했다. PPU 좌표로 다시 학습해도 처음 보는 댄서 영상의 정답률은
같았다 (학습 5회 평균: 그대로 65.2%, PPU 재학습 65.2%). 한계는 포즈 모델이 아니라 댄서 한 명뿐인 학습 데이터라서 분류기는 그대로 쓴다.

| 키 | 동작 |
|---|---|
| Q / Esc | 종료하고 저장 |
| C | 카메라 수동 전환 (2대) |

| 옵션 | 뜻 |
|---|---|
| `--portrait off/crop/cw/ccw` | 가로 / 가운데 9:16 / 카메라를 돌려 설치 |
| `--src2 N` | 두 번째 카메라 |
| `--x-detector model/rule/off` | X자 전환 방식. 이 앱의 포즈 모델에서는 `rule`이 동작하지 않으므로 `model` |
| `--audio auto/off` | 카메라 1 마이크를 저장 영상에 넣기 |
| `--record x264/mp4v/off`, `--cam-size WxH` | 녹화 방식과 캡처 크기 |
| `--mode sync/async` | 비교용 Sync |

결과는 `runs_pi/`에 저장된다: 영상, `_report.json`(FPS, 지연, 버린 프레임, 전환), `_frames.npz`(프레임별 관절·확률·판정).

## 파일

| 경로 | 내용 |
|---|---|
| `pi_live.py` | 실시간 실행 (Sync / Async, 두 번째 카메라, 소리) |
| `pc_preview.py` | PC에서 ONNX로 같은 연출 보기 |
| `dancecam/keypoints.py` | 관절 0.33초 → (3, 16, 17) 입력 |
| `dancecam/classifier.py` | 2프레임마다 분류 (.onnx / .dxnn) |
| `dancecam/effects.py` | 가상 카메라 (회전, 확대, 이동) |
| `dancecam/pose.py` | 포즈: PC는 Ultralytics, Pi는 `DxPose` |
| `dancecam/gesture_x/` | X자 전환 (`vector_cam`과 같은 코드) |
| `presets/trend_effects.json` | 동작 이름 → 연출 종류와 값 |
| `tools/` | 관절 추출, 학습, 컴파일, INT8 비교, 평가, 벤치마크 |
| `models/` | `cnn2d`(.pt/.onnx/.dxnn), 라벨 순서, 평가 결과, `xswitch` |
| `data/raw*/*.segments.csv` | 구간 라벨 (영상은 저작권 때문에 올리지 않음) |

## 새 영상으로 학습하기

### 1. 영상과 라벨

영상을 `data/raw/`에 넣고 같은 이름의 `.segments.csv`를 만든다.

```csv
start_s,end_s,label
0.00,1.63,idle
1.65,3.24,L_gajyeoga
3.25,4.82,cream_cheese_honey
```

- 구간 경계에 걸친 창은 학습에서 빠진다.
- 동작이 아닌 부분은 `idle`로 넣는다. 서 있는 자세, 팔을 내린 자세도 넣는 것이 좋다.
- 새 라벨을 쓰면 `presets/trend_effects.json`의 `moves`에도 추가한다.

### 2. PC (DX-COM 환경)

```bash
pip install -r requirements-pc.txt          # dx_com은 DEEPX 설치 안내를 따른다
python tests/run_tests.py
python tools/extract_keypoints.py data/raw data/kpts
# 영상 하나: --split time / 영상 여러 개: --split video --val-match <검증 영상 이름 일부>
python tools/train.py --kpts data/kpts --raw data/raw --model cnn2d --split time --out runs
python tools/export_compile.py --models cnn2d --weights cnn2d=runs/cnn2d.pt --calib data/kpts --out build
cp runs/cnn2d_labels.json build/
python pc_preview.py --video data/raw/my_dance.mp4 --classifier build/cnn2d.onnx \
    --labels build/cnn2d_labels.json --out runs/preview.mp4
```

`--window`(기본 0.33초)는 학습, 컴파일, 실행에서 같아야 한다.
`build/cnn2d_dxnn/cnn2d.dxnn`과 `cnn2d_labels.json`을 Pi의 `models/`에 복사한다.

### 3. Pi에서 평가

```bash
python3 tools/eval_pi_run.py --frames runs_pi/<이름>_frames.npz \
    --segments data/raw/my_dance.segments.csv --cam-fps 30 --out runs_pi/eval.json
python3 tools/render_debug.py --src data/my_dance.mp4 --cam-fps 30 \
    --frames runs_pi/<이름>_frames.npz --out runs_pi/debug.mp4
```

## 분류기 결과

- 학습 창 730개(좌우 반전 포함), 검증 정답률 93.4% (같은 영상의 뒷부분).
- 학습에 안 쓴 영상(다른 댄서, 거울 모드): 연출에 쓰는 동작의 정답률 71.6%. 같은 기준으로 학습 영상은 84.3%.
  - 잘 맞은 동작: L를 가져가 99%, 크림 치즈 허니 94%, 크리스 크로스 85%, 셀카 75%
  - 틀린 동작: 인트로를 셀카로, 야채를 L를 가져가로 판정
- 원인은 동작마다 한 사람의 예시만 배운 것이다.

![mirror timeline](../docs/img/11_timeline_mirror.png)
