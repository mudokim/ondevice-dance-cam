# vector_cam/models

| 파일 | 출처 | 입력 | 비고 |
|---|---|---|---|
| `YOLOV5Pose_PPU.dxnn` | DEEPX model zoo | uint8 [1, 640, 640, 3] | 기본 포즈 모델. 라이선스 때문에 저장소에 없음. 아래 명령으로 받는다 |
| `yolov8n-pose_416.onnx` / `.dxnn` | 직접 변환 | float [1, 3, 416, 416] / uint8 [1, 416, 416, 3] | 가벼운 대안. `/255`를 그래프 안에 넣었다 |
| `xswitch.onnx` / `.dxnn` | 직접 학습 | float [1, 3, 16, 17] / uint8 [1, 16, 17, 3] | X자 전환 판정 |

```bash
# Pi, dx_app 폴더에서
python3 scripts/download_models.py --models YOLOV5Pose_PPU --output <저장소>/vector_cam/models
```

416 모델로 실행: `MODEL=models/yolov8n-pose_416.dxnn bash run_2cam.sh`

변환 방법은 저장소 최상위 README의 "모델 변환"을 본다.
