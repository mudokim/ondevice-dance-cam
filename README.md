# dance-cam

고정한 카메라로 춤을 찍으면, 몸동작에 맞춰 화면을 기울이고 확대하고 따라가는 가상 카메라.
Raspberry Pi 5 + DEEPX M1 NPU에서 실시간으로 돈다. 두 팔을 X자로 들면 두 번째 카메라로 전환한다.

온디바이스 AI 기말 프로젝트 5조: 김민석(보드·앱), 이찬용(데이터·모델·컴파일)

## 두 가지 방식

| | `l_trend/` | `vector_cam/` |
|---|---|---|
| 화면을 정하는 것 | 학습한 동작 분류기가 "무슨 동작인지" 판정 | 서 있는 자세에서 관절이 벗어난 만큼 |
| 대상 | 정해진 춤 ("L을 가져가") | 아무 동작 |
| 포즈 모델 | YOLOv8n-Pose 640 | YOLOv5-Pose PPU 640 |
| 학습한 모델 | 동작 분류기 `cnn2d`, X자 판정 `xswitch` | X자 판정 `xswitch` |
| 실행 | `run_cam.sh` (1대), `run_2cam_trend.sh` (2대) | `run_2cam.sh` (2대) |

두 방식 모두 세로 화면(720×1280)으로 출력하고, FPS를 화면에 표시하고, 결과를 영상으로 저장한다.
카메라 2대로 실행하면 카메라 1의 마이크 소리도 저장 영상에 들어간다.

![pipeline](docs/img/01_pipeline.png)

위 그림은 `l_trend`의 카메라 1대 기준 흐름이다.

## 측정 결과

사람이 카메라 앞에서 춤추며 촬영한 실행의 값이다. 화면 FPS는 최근 1초 동안 출력한 장수, 지연은 프레임을 받은 뒤 출력이 완성될 때까지다 (USB 전송 시간은 빠져 있다).

| 실행 | 화면 FPS | 지연 중앙값 | 버린 프레임 |
|---|---|---|---|
| `l_trend` 카메라 1대, 가로, 45초 | 30.0 | 48 ms | 0 |
| `l_trend` 카메라 2대 + 소리, 세로, 4회 | 27.2 ~ 27.7 | 156 ~ 160 ms | 약 7~8% |
| `vector_cam` 카메라 2대 + 소리, 세로, 90초 | 27.9 | 49 ms | 약 7% |

- 카메라 2대의 `l_trend`는 지연이 크다. 두 카메라의 영상 해제, 무거운 포즈 모델, 녹화가 CPU를 나눠 쓴다.
- 병목을 어떻게 찾았고 무엇을 바꿨는지는 [docs/bottleneck.md](docs/bottleneck.md)에 정리했다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/pipeline.md](docs/pipeline.md) | 입력부터 저장까지의 단계, 전처리·후처리, Sync / Async, 양자화 |
| [docs/bottleneck.md](docs/bottleneck.md) | 구간별 시간 측정, 포즈 모델 비교, 느려진 원인과 대응 |
| [docs/debugging.md](docs/debugging.md) | 개발하면서 겪은 문제, 원인, 해결 |
| [l_trend/README.md](l_trend/README.md) | 실행 방법, 새 춤 학습, 컴파일 |
| [vector_cam/README.md](vector_cam/README.md) | 실행 방법, 동작과 화면의 관계, 조정값 |
| [xswitch/README.md](xswitch/README.md) | X자 판정 모델의 데이터, 학습, 평가 |

## 빠른 실행 (Pi 5 + M1)

필요한 것: DXRT, `~/dx-all-suite/dx-runtime/dx_app`, 그 가상환경(`venv-dx-runtime`), USB 카메라, `ffmpeg`, `arecord`.

포즈 모델은 DEEPX가 제공하는 파일이라 저장소에 넣지 않았다. 아래 위치에 복사한다.

```
l_trend/models/yolov8-n-pose_640x640.dxnn
vector_cam/models/YOLOV5Pose_PPU.dxnn
```

```bash
cd l_trend && bash run_2cam_trend.sh        # L을 가져가, 카메라 2대
cd vector_cam && bash run_2cam.sh           # 벡터 방식, 카메라 2대
```

창에서 **Q**를 눌러 끝낸다. 소리는 종료할 때 영상에 합쳐진다.

## AI 도구 사용

구현, 디버깅, 측정 스크립트와 문서 작성에 AI 코딩 도구(Claude Code)를 사용했다.

- 사용한 방식: 원하는 동작과 보드에서 본 문제를 설명하면 도구가 코드를 고치고, 보드 측정값이나 녹화한 관절 좌표를 다시 재생해 확인했다.
- 팀이 한 것: 방향 결정(동작 분류 방식과 벡터 방식, X자 전환), 촬영, 결과를 보고 고칠 점 판단.
- 배운 점: 가짜 입력으로 만든 테스트가 통과해도 실제 카메라에서는 동작하지 않을 수 있었다. 실제 모델이 내는 값으로 확인해야 했다 ([docs/debugging.md](docs/debugging.md)).

## 알려진 한계

- 동작 분류기는 한 영상, 한 사람의 예시로 학습했다. 다른 사람이나 다른 자세에서는 틀린다.
- X자 판정의 오작동률은 새 데이터로 확인하지 못했다. 가슴 위쪽에서 두 손을 모으면 전환될 수 있다.
- 포즈 모델은 교차한 두 손목을 구분하지 못한다.
- 벡터 방식은 정답 데이터가 없어 정확도를 재지 못했다.
