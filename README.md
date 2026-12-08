# dance-cam

고정 카메라로 춤을 찍으면 몸동작에 맞춰 화면을 기울이고, 확대하고, 따라가는 가상 카메라입니다.
Raspberry Pi 5 + DEEPX M1 NPU에서 실시간으로 동작하고, 두 팔을 X자로 들면 두 번째 카메라로 전환합니다.

온디바이스 AI 기말 프로젝트 5조 · 김민석(보드·앱), 이찬용(데이터·모델·컴파일)

![pipeline](docs/img/01_pipeline.png)

## 목차

1. [구성](#구성)
2. [변환 파일 (ONNX / .dxnn)](#변환-파일-onnx--dxnn)
3. [실행 환경](#실행-환경)
4. [보드 설치와 실행](#보드-설치와-실행)
5. [모델 변환 (PC)](#모델-변환-pc)
6. [DEEPX 런타임과 dx_app 사용 부분](#deepx-런타임과-dx_app-사용-부분)
7. [측정 결과](#측정-결과)
8. [테스트](#테스트)
9. [한계](#한계)

## 구성

같은 보드에서 도는 앱이 두 개 있습니다. 화면을 정하는 방법만 다릅니다.

| | `l_trend/` | `vector_cam/` |
|---|---|---|
| 화면을 정하는 것 | 학습한 분류기가 고른 동작 | 서 있는 자세에서 관절이 벗어난 정도 |
| 대상 | "L을 가져가" 춤 | 아무 동작 |
| 포즈 모델 | YOLOv5-Pose PPU 640 | YOLOv5-Pose PPU 640 |
| 직접 학습한 모델 | `cnn2d`(동작), `xswitch`(X자) | `xswitch`(X자) |
| 실행 | `run_cam.sh`(1대), `run_2cam_trend.sh`(2대) | `run_2cam.sh`(2대) |

두 앱 모두 세로 720×1280으로 출력하고, FPS를 화면에 표시하고, 결과를 영상으로 저장합니다. 카메라 2대로 실행하면 카메라 1의 마이크 소리도 저장 영상에 넣습니다.

```
dance-cam/
├── l_trend/              동작 분류 방식
│   ├── pi_live.py        실행 (Sync / Async, 두 번째 카메라, 소리)
│   ├── dancecam/         입력 변환, 분류기, 가상 카메라, 포즈, X자 전환
│   ├── tools/            관절 추출, 학습, ONNX·DX-COM 변환, INT8 비교, 벤치마크
│   ├── models/           cnn2d / xswitch (.pt .onnx .dxnn) 와 학습·평가 기록
│   └── presets/          동작 → 연출 값
├── vector_cam/           벡터 방식
│   ├── gesture_cam.py    실행
│   ├── gesturecam/       벡터·동작 판정, X자 모델, 카메라, 캡처·NPU 파이프라인, 소리
│   ├── models/           yolov8n-pose_416, xswitch (.onnx .dxnn)
│   └── presets/          조정값
├── xswitch/              X자 판정 모델 학습 (라벨, 학습·변환 스크립트, 결과)
└── docs/                 파이프라인, 병목 분석, 문제 해결 기록
```

## 변환 파일 (ONNX / .dxnn)

직접 만든 모델은 모두 ONNX와 .dxnn을 함께 넣었습니다. 변환 도구는 DX-COM 2.4.1, INT8 PTQ입니다.

| 모델 | ONNX | .dxnn | ONNX 입력 → NPU 입력 | 보정 데이터 |
|---|---|---|---|---|
| 동작 분류기 `cnn2d` | [l_trend/models/cnn2d.onnx](l_trend/models/cnn2d.onnx) (0.38 MB) | [cnn2d.dxnn](l_trend/models/cnn2d.dxnn) (0.125 MB) | float [1,3,16,17] → uint8 [1,16,17,3] | 실제 관절 창 100개 |
| X자 판정 `xswitch` | [xswitch/build/xswitch.onnx](xswitch/build/xswitch.onnx) (0.38 MB) | [xswitch.dxnn](xswitch/build/xswitch_dxnn/xswitch.dxnn) (0.125 MB) | float [1,3,16,17] → uint8 [1,16,17,3] | X 50개 + 아님 50개 |
| 포즈 `yolov8n-pose_416` | [vector_cam/models/yolov8n-pose_416.onnx](vector_cam/models/yolov8n-pose_416.onnx) (13.3 MB) | [.dxnn](vector_cam/models/yolov8n-pose_416.dxnn) (4.4 MB) | float [1,3,416,416] → uint8 [1,416,416,3] | 춤 영상 프레임 100장 |

- 정규화를 ONNX 그래프 안에 넣었습니다 (분류기 `/127.5 − 1`, 포즈 `/255`). 그래서 보드에서는 uint8을 그대로 넣습니다.
- `cnn2d`와 `xswitch`는 전부 NPU에 배치됐습니다 (NPU 1그룹, CPU 0그룹). 포즈 416은 메모리 연산 16개가 CPU로 나뉘었습니다 (NPU 1그룹, CPU 1그룹).
- 컴파일 로그: `l_trend/models/cnn2d_compile.log`, `xswitch/build/xswitch_dxnn/compiler.log`, `vector_cam/models/yolov8n-pose_416_compile.log`
- `xswitch`는 `l_trend/models`와 `vector_cam/models`에 같은 파일이 들어 있습니다.

DEEPX model zoo의 포즈 모델 두 개(`YOLOV5Pose_PPU.dxnn`, `yolov8-n-pose_640x640.dxnn`)는 DEEPX SDK 라이선스상 재배포할 수 없어서 넣지 않았습니다. 보드에서 dx_app의 다운로드 스크립트로 받습니다 ([아래](#보드-설치와-실행)).

## 실행 환경

| | 버전 |
|---|---|
| 보드 | Raspberry Pi 5 (8 GB) + DEEPX DX-M1 (M.2, PCIe Gen3 x1) |
| 런타임 | DXRT 3.4.0, dx_app 3.2.x Python 예제 (`venv-dx-runtime`, Python 3.13) |
| 카메라 | USB 웹캠 2대 (ABKO APC930, MJPG 1600×1200 / 1280×960 30fps, 내장 마이크) |
| 변환·학습 PC | Ubuntu, Python 3.12, DX-COM 2.4.1, PyTorch (CPU), ONNX 1.23, ONNX Runtime |
| 기타 | `ffmpeg`(녹화 인코딩, 소리 합치기), `arecord`(ALSA 녹음) |

## 보드 설치와 실행

**1. 받기와 의존성**

```bash
git clone https://github.com/mudokim/ondevice-dance-cam.git
cd ondevice-dance-cam
source ~/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate
pip install -r l_trend/requirements-pi.txt      # numpy, opencv-python
sudo apt install -y ffmpeg alsa-utils
```

**2. DEEPX 포즈 모델 받기**

```bash
cd ~/dx-all-suite/dx-runtime/dx_app
python3 scripts/download_models.py --models YOLOV5Pose_PPU  --output ~/ondevice-dance-cam/vector_cam/models
python3 scripts/download_models.py --models YOLOV5Pose_PPU  --output ~/ondevice-dance-cam/l_trend/models
python3 scripts/download_models.py --models yolov8-n-pose-1 --output ~/ondevice-dance-cam/l_trend/models   # 비교용 (POSE=로 선택)
```

dx_app 경로가 다르면 `GESTURECAM_DX_APP_PY`(vector_cam)에 `dx_app/src/python_example` 경로를 지정합니다.

**3. 실행** (VNC나 보드 화면의 터미널)

```bash
cd ~/ondevice-dance-cam/vector_cam && bash run_2cam.sh          # 벡터 방식, 카메라 2대
cd ~/ondevice-dance-cam/l_trend    && bash run_2cam_trend.sh    # 동작 분류 방식, 카메라 2대
cd ~/ondevice-dance-cam/l_trend    && bash run_cam.sh           # 동작 분류 방식, 카메라 1대
```

| 키 | 동작 |
|---|---|
| Q (l_trend는 Esc도) | 종료하고 저장. 소리는 이때 영상에 합쳐집니다 |
| C | 카메라 수동 전환 |
| R | 기준 자세 초기화 (vector_cam) |

결과는 `vector_cam/recordings/`, `l_trend/runs_pi/`에 저장됩니다.

| 파일 | 내용 |
|---|---|
| `*.mp4` | 출력 영상 (FPS 표시, 소리) |
| `*_report.json` | FPS, 지연, 버린 프레임, 카메라 전환 시각 |
| `*_poses.npz` / `*_frames.npz` | 프레임별 관절 좌표와 판정. PC에서 같은 결과를 재생할 수 있습니다 |

자주 쓰는 옵션과 조정값은 [l_trend/README.md](l_trend/README.md), [vector_cam/README.md](vector_cam/README.md)에 있습니다.

## 모델 변환 (PC)

DX-COM이 설치된 가상환경에서 실행합니다. 셋 다 같은 순서입니다: PyTorch → ONNX(opset 12) → ONNX Runtime으로 출력 비교 → DX-COM(INT8, 실제 입력으로 보정).

```bash
# 동작 분류기: 관절 추출 → 학습 → 변환
cd l_trend
pip install -r requirements-pc.txt
python tools/extract_keypoints.py data/raw data/kpts
python tools/train.py --kpts data/kpts --raw data/raw --model cnn2d --split time --out runs
python tools/export_compile.py --models cnn2d --weights cnn2d=runs/cnn2d.pt --calib data/kpts --out build
#   → build/cnn2d.onnx, build/cnn2d_dxnn/cnn2d.dxnn, build/export_results.json

# X자 판정: 학습 → 변환 (관절 데이터는 xswitch/data/ 에 준비, xswitch/README.md 참고)
cd ../xswitch
python train_x.py final 0
#   → build/xswitch.onnx, build/xswitch_dxnn/xswitch.dxnn

# 포즈 모델 416: Ultralytics 가중치 → ONNX(/255 포함) → .dxnn
cd ../l_trend
python tools/compile_pose.py --imgsz 416 --weights weights/yolov8n-pose.pt --videos <춤 영상 폴더> --out build_pose
```

DX-COM 호출 부분은 아래와 같습니다 (`l_trend/tools/export_compile.py`).

```python
dx_com.compile(model="cnn2d.onnx", output_dir="cnn2d_dxnn",
               dataloader=DataLoader(Calib(X), batch_size=1),   # 실제 관절 창 100개
               calibration_num=100, opt_level=1, gen_log=True)
```

양자화 전후 비교는 `l_trend/tools/int8_check.py`로 했습니다. PC에서 입력과 FP32 출력을 만들고, Pi에서 같은 입력을 .dxnn으로 돌려 비교합니다.

| 모델 | FP32와 INT8 판단 일치 | 비고 |
|---|---|---|
| `cnn2d` | 98.1% (423개 창) | 정답률 92.7% → 91.7% |
| `xswitch` | 97.8% (2,093개 창, 문턱 0.8) | NPU 호출 0.40 ms |

## DEEPX 런타임과 dx_app 사용 부분

앱은 dx_app의 Python 예제 코드(`dx_app/src/python_example`)와 `dx_engine`을 그대로 불러 씁니다. 포즈 전처리·후처리를 새로 만들지 않고 dx_app의 클래스를 재사용했습니다.

| 사용한 것 | 위치 | 용도 |
|---|---|---|
| `dx_engine.InferenceEngine(path)` | `*/pose.py`, `*/xmodel.py`, `l_trend/dancecam/classifier.py` | .dxnn 불러오기 |
| `get_input_tensors_info()`, `is_ppu()` | `*/pose.py` | 입력 크기, PPU 모델 구분 → 후처리 선택 |
| `common.processors.LetterboxPreprocessor` | `*/pose.py` | letterbox, RGB, uint8 |
| `YOLOv8PosePostprocessor` / `YOLOv5PosePPUPostprocessor` | `*/pose.py` | 디코딩, NMS, 원본 좌표로 복원 |
| `ie.run([x])` | `l_trend/pi_live.py` (`run_sync`), 분류기, X자 모델 | Sync 추론 |
| `ie.run_async([x])` / `ie.wait(job)` | `l_trend/pi_live.py` (`run_async`), `vector_cam/gesturecam/pipeline.py` | Async 추론: 다음 프레임 전처리와 NPU 계산을 겹침 |
| `get_npu_inference_time()`, `get_latency()` | `l_trend/pi_live.py` | 화면 표시와 리포트용 NPU 시간 |

Sync / Async 구조와 각 단계의 시간은 [docs/pipeline.md](docs/pipeline.md)에 정리했습니다.

## 측정 결과

사람이 카메라 앞에서 춤추며 촬영한 실행의 값입니다. 지연은 프레임을 받은 시점부터 출력 영상이 완성될 때까지이고, USB 전송 시간(약 32 ms)은 빠져 있습니다.

| 실행 | 화면 FPS | 지연 중앙값 | 버린 프레임 |
|---|---|---|---|
| `l_trend` 카메라 1대, 가로, 45초 | 30.0 | 48 ms | 0% |
| `l_trend` 카메라 2대 + 소리, 세로, 4회 | 27.2 ~ 27.7 | 156 ~ 160 ms | 약 7~8% |
| `vector_cam` 카메라 2대 + 소리, 세로, 90초 | 27.9 | 49 ms | 약 7% |

- v8n 포즈 `ie.run()` 한 번은 19.7 ms지만 NPU 계산은 5.2 ms입니다. 나머지는 PCIe 전송과 출력 변환입니다. PPU 모델은 이 부분이 거의 없어 전처리부터 후처리까지 12.5 ms입니다.
- 카메라 2대의 `l_trend`는 두 카메라의 영상 해제, 무거운 포즈 모델, 녹화가 CPU를 나눠 써서 지연이 큽니다.

구간별 측정과 선택한 이유는 [docs/bottleneck.md](docs/bottleneck.md), 개발 중 겪은 문제와 해결은 [docs/debugging.md](docs/debugging.md)에 있습니다.

## 테스트

```bash
cd l_trend    && python tests/run_tests.py                       # 입력 변환, 모델 크기, ONNX 라벨, 가상 카메라
cd vector_cam && python -m unittest discover -s tests            # 판정, X자 전환, 카메라, 종료 처리
```

보드 없이 PC에서 저장한 관절 좌표로 앱 전체를 재생할 수 있습니다.

```bash
cd vector_cam && python gesture_cam.py --src dance.mp4 --keypoints dance_poses.npz --x-detector model --out replay.mp4
```

## 한계

- 동작 분류기는 영상 하나, 한 사람의 예시로 학습했습니다. 처음 보는 영상(다른 댄서)에서는 정답률이 84.3% → 71.6%로 떨어졌습니다.
- 포즈 모델은 교차한 두 손목을 구분하지 못합니다. X자 판정은 그 출력을 그대로 학습했고, 새 데이터로 오작동률을 확인하지 못했습니다. 가슴 위쪽에서 두 손을 모으면 전환될 수 있습니다.
- 벡터 방식은 정답 데이터가 없어 정확도를 재지 못했습니다.
- 카메라 2대의 `l_trend`는 녹화를 mp4v, 캡처를 1280×960으로 낮춰야 30 FPS 근처를 유지합니다.

## 개발 과정에서 AI 도구 사용

구현, 디버깅, 측정 스크립트, 문서 정리에 AI 코딩 도구(Claude Code)를 썼습니다. 방향(분류 방식과 벡터 방식, X자 전환), 촬영, 결과 판단은 팀이 했습니다. 가짜 입력으로 만든 테스트는 통과했는데 실제 카메라에서 X자가 인식되지 않았던 경험 이후로, 판정 규칙은 보드에서 실제로 나온 관절 좌표로 확인했습니다.
