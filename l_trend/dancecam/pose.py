"""Pose backends. Both return (kpts (17,2) pixels, conf (17,)) for the
largest person, or (None, None) when nobody is found.

- UltralyticsPose : PC (PyTorch, FP32). Used for development and data prep.
- DxPose          : Pi 5 + M1 (.dxnn via dx_engine), reusing dx_app's
                    letterbox pre-processing and YOLOv8 pose post-processing.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "..", "weights", "yolov8n-pose.pt")


class PersonPicker:
    """Which detection to follow. track=False: the largest (used for the classifier data).
    track=True: stay on the same person when several are in the frame (motion mode);
    a candidate loses score the farther it is from the last position, in box heights."""

    def __init__(self):
        self.track, self.last, self.missing = False, None, 0

    def pick(self, boxes):                      # boxes: (N, 4) x1, y1, x2, y2
        b = np.asarray(boxes, np.float32).reshape(-1, 4)
        if len(b) == 0:
            self.missing += 1
            if self.missing > 15:
                self.last = None
            return None
        wh = b[:, 2:] - b[:, :2]
        centre, area = (b[:, :2] + b[:, 2:]) / 2, wh[:, 0] * wh[:, 1]
        score = area / max(float(area.max()), 1.0)
        if self.track and self.last is not None:
            score = score - 1.5 * np.linalg.norm(centre - self.last[0], axis=1) / max(self.last[1], 1.0)
        i = int(np.argmax(score))
        if self.track and self.last is not None and np.linalg.norm(centre[i] - self.last[0]) > 0.6 * self.last[1]:
            self.missing += 1                    # the followed person dropped out: wait, do not swap
            if self.missing <= 15:
                return None
        self.last, self.missing = (centre[i], float(wh[i, 1])), 0
        return i


class UltralyticsPose:
    def __init__(self, weights=DEFAULT_WEIGHTS, imgsz=640, device=None):
        from ultralytics import YOLO
        weights = os.path.abspath(weights)
        if not os.path.exists(weights):
            os.makedirs(os.path.dirname(weights), exist_ok=True)
            cwd = os.getcwd()
            os.chdir(os.path.dirname(weights))   # ultralytics downloads into cwd
            try:
                YOLO(os.path.basename(weights))
            finally:
                os.chdir(cwd)
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.device = device
        self.picker = PersonPicker()

    def __call__(self, frame):
        r = self.model(frame, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            self.picker.pick(np.zeros((0, 4)))
            return None, None
        i = self.picker.pick(r.boxes.xyxy.cpu().numpy())
        if i is None:
            return None, None
        xy = r.keypoints.xy[i].cpu().numpy().astype(np.float32)
        conf = r.keypoints.conf[i].cpu().numpy().astype(np.float32) if r.keypoints.conf is not None else np.ones(17, np.float32)
        return xy, conf


DX_APP_PY = os.path.expanduser("~/dx-all-suite/dx-runtime/dx_app/src/python_example")


class DxPose:
    """Pi 5 + M1: YOLOv8n-Pose .dxnn on the NPU, with dx_app's own letterbox
    preprocessing and YOLOv8 pose postprocessing (NMS + coordinate restore)."""

    def __init__(self, dxnn_path, dx_app_py=DX_APP_PY):
        import sys
        if dx_app_py not in sys.path:
            sys.path.insert(0, dx_app_py)
        from dx_engine import InferenceEngine
        import common.processors as proc
        self.ie = InferenceEngine(dxnn_path)
        shape = self.ie.get_input_tensors_info()[0]["shape"]       # [1, 640, 640, 3]
        h, w = int(shape[1]), int(shape[2])
        self.pre = proc.LetterboxPreprocessor(w, h)
        # PPU models filter candidates on the NPU and need their own decoder
        ppu = bool(getattr(self.ie, "is_ppu", lambda: False)())
        self.post = (proc.YOLOv5PosePPUPostprocessor if ppu else proc.YOLOv8PosePostprocessor)(w, h, {})
        self.t_pre = self.t_npu = self.t_post = 0.0
        self.picker = PersonPicker()

    # split steps, used by the Async pipeline (NPU works on one frame while the
    # CPU post-processes the previous one)
    def prepare(self, frame):
        return self.pre.process(frame)

    def finish(self, out, ctx):
        res = self.post.process(out, ctx)
        i = self.picker.pick([list(r.box[:4]) for r in res] if res else np.zeros((0, 4)))
        if i is None:
            return None, None
        best = res[i]
        xy = np.array([[p.x, p.y] for p in best.keypoints], np.float32)
        conf = np.array([p.confidence for p in best.keypoints], np.float32)
        return xy, conf

    def __call__(self, frame):
        import time
        a = time.perf_counter()
        x, ctx = self.prepare(frame)
        b = time.perf_counter()
        out = self.ie.run([x])
        c = time.perf_counter()
        k, conf = self.finish(out, ctx)
        d = time.perf_counter()
        self.t_pre += b - a
        self.t_npu += c - b
        self.t_post += d - c
        return k, conf
