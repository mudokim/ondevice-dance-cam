# l_trend/models

| 파일 | 내용 |
|---|---|
| `cnn2d.pt` / `.onnx` / `.dxnn` | 동작 분류기. 입력 (3, 16, 17), 출력 6개 동작의 logit |
| `cnn2d_labels.json` | 출력 순서: idle, L_gajyeoga, cream_cheese_honey, criss_cross, selca, yachae |
| `cnn2d_result.json` | 학습 기록 (검증 정답률, 혼동 행렬, epoch별 정확도) |
| `export_results.json` | ONNX 확인, ONNX Runtime과 PyTorch 차이, DX-COM 컴파일 결과 |
| `eval_trend.json`, `eval_mirror.json` | Pi 실행 결과를 정답 구간과 비교한 값 |
| `pi_report_async30_show.json` | Pi 실행 리포트 (Async, 화면 표시, 30fps 입력) |
| `xswitch.onnx` / `.dxnn` | X자 전환 판정 (`../../xswitch`에서 학습) |
| `YOLOV5Pose_PPU.dxnn` | DEEPX model zoo 포즈 모델 (기본). 저장소에 없음 |
| `yolov8-n-pose_640x640.dxnn` | DEEPX model zoo 포즈 모델 (이전 기본, `POSE=`로 선택). 저장소에 없음 |

```bash
# Pi, dx_app 폴더에서
python3 scripts/download_models.py --models YOLOV5Pose_PPU --output <저장소>/l_trend/models
python3 scripts/download_models.py --models yolov8-n-pose-1 --output <저장소>/l_trend/models   # 비교용
```
