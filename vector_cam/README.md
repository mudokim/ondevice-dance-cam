# vector_cam: 벗어난 만큼 움직이는 카메라

동작 이름을 정하지 않는다. 서 있는 자세에서 관절이 벗어난 만큼 화면이 움직인다.
카메라 입출력과 파이프라인 코드는 이찬용의 GestureCam을 바탕으로 했고, 판정과 카메라 움직임, X자 모델, 소리를 새로 넣었다.

## 실행 (Pi 5 + M1)

```bash
# models/ 에 YOLOV5Pose_PPU.dxnn (DEEPX 제공) 을 먼저 복사한다
bash run_2cam.sh                                    # 카메라 2대, 벡터 방식, X자 학습 모델, 소리
bash run_2cam.sh --config presets/vector_soft.json  # 움직임 약하게
bash run_2cam.sh --config presets/vector_max.json   # 움직임 최대
bash run_2cam.sh --mode actions                     # 동작 하나를 먼저 정하는 방식
bash run_2cam.sh --x-detector rule                  # X자를 규칙으로 판정
```

| 키 | 동작 |
|---|---|
| Q | 종료하고 저장 (소리는 이때 합쳐진다) |
| C | 카메라 수동 전환 |
| R | 서 있는 기준 자세 초기화 |

결과는 `recordings/`에 저장된다: 영상, `_report.json`, `_poses.npz`.

## 몸과 화면의 관계 (벡터 방식)

길이 단위는 몸통 길이(어깨 중심 ~ 골반 중심)다.

| 효과 | 보는 것 | 시작 → 최대 | 최대일 때 |
|---|---|---|---|
| 좌우 이동 | 팔꿈치·손목이 기준보다 옆으로 | 0.15 → 0.40 | 화면 폭의 12% |
| 위로 이동 | 팔꿈치·손목이 어깨보다 위로 | 0.15 → 0.40 | 화면 위쪽 끝 |
| 확대 | 두 팔이 모두 바깥으로 | 0.15 → 0.40 | 1.45배 |
| 기울임 | 두 발이 한쪽으로 | 0.30 → 0.70 | 12° |
| 앉기 | 엉덩이 높이 감소 | 12% → 32% | 아래쪽 1.32배 |

- 처음 몇 초 팔을 내리고 서 있으면 기준 자세가 그 사람에게 맞춰진다.
- 이동과 기울임 중에도 여유를 만들려고 확대한다. 머리가 잘리지 않게 확대를 제한한다.
- 서는 위치: 머리부터 발까지가 화면 높이의 75% 이하. 팔을 다 벌릴 때는 더 뒤로.

## 카메라 전환

두 팔을 X자로 들어 유지하면 전환한다. 손을 내리거나 벌린 뒤에 다시 전환할 수 있다.
학습 모델은 [../xswitch/README.md](../xswitch/README.md).

## 조정값: `presets/actions.json`

| 바꾸고 싶은 것 | 키 |
|---|---|
| 작은 움직임 무시 / 최대가 되는 크기 | `vec_dz` / `vec_full` |
| 부드러움 (클수록 느리고 부드러움) | `vec_tau` |
| 확대·기울임 세기 | `vec_zoom`, `vec_open_zoom`, `vec_tilt_deg` |
| 팔 이동 방향 뒤집기 | `arm_pan_sign`: -1 |
| X자 판정 문턱, 유지 시간 | `x_model_thr`, `x_model_hold_s` |
| 사람으로 인정하는 조건 | `person_*` |

`vector_soft.json`과 `vector_max.json`은 `actions.json`이 아니라 코드의 기본값 위에 적용된다.

## 방식 비교

춤 영상 6개와 보드 녹화 1개에서, "한쪽 팔꿈치가 옆으로 뚜렷이 나간 프레임에 0.25초 뒤 화면이 그쪽으로 갔는가"를 셌다. 정답 라벨이 없어 정한 간접 지표이고 정확도가 아니다.

| | 동작 하나를 정하는 방식 | 벡터 (soft) | 벡터 (기본) |
|---|---|---|---|
| 팔 방향을 따라감 | 26% | 69% | 84% |
| 좌우 방향 전환 (초당) | 0.22 | 0.59 | 0.80 |

잘 따라가는 대신 화면이 더 자주 움직인다.

## 파일

| 경로 | 내용 |
|---|---|
| `gesture_cam.py` | 실행: 캡처, 추론, 판정, 연출, 저장 |
| `gesturecam/vector.py` | 벡터 방식 |
| `gesturecam/actions.py` | 동작 하나를 정하는 방식, X자 전환, 사람 확인 |
| `gesturecam/xmodel.py` | X자 학습 모델 실행 |
| `gesturecam/camera.py` | 원본 밖을 보이지 않는 회전·자르기 |
| `gesturecam/pipeline.py` | 캡처·NPU·저장·표시 스레드 |
| `gesturecam/pose.py` | 포즈 추론 (DEEPX / Ultralytics) |
| `gesturecam/audio.py` | 마이크 녹음과 합치기 |
| `tests/` | `python -m unittest discover -s tests` |
