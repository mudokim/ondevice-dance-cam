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
        self.last_center = None
        self.missing = 0

    def __call__(self, frame):
        r = self.model(frame, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            self.missing += 1
            if self.missing > 30:
                self.last_center = None
            return None, None
        self.missing = 0
        boxes = r.boxes.xywh.cpu().numpy()
        sizes = boxes[:, 2] * boxes[:, 3]
        centres = boxes[:, :2]
        if self.last_center is None:
            # Prefer the central performer when a bystander enters the frame.
            distance = np.linalg.norm((centres - np.array([frame.shape[1]/2, frame.shape[0]/2])) / np.array([frame.shape[1], frame.shape[0]]), axis=1)
            i = int(np.argmax(sizes / max(1, sizes.max()) - 0.6 * distance))
        else:
            distance = np.linalg.norm((centres - self.last_center) / np.array([frame.shape[1], frame.shape[0]]), axis=1)
            i = int(np.argmax(sizes / max(1, sizes.max()) - 2.5 * distance))
        self.last_center = centres[i]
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

    # split steps, used by the Async pipeline (NPU works on one frame while the
    # CPU post-processes the previous one)
    def prepare(self, frame):
        return self.pre.process(frame)

    def finish(self, out, ctx):
        res = self.post.process(out, ctx)
        if not res:
            return None, None
        best = max(res, key=lambda r: (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))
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


class CachedPose:
    """Replay actual previously extracted poses; never fabricates predictions."""
    def __init__(self,path,max_gap=0.08):
        self.data=np.load(path,allow_pickle=False)
        self.times=np.asarray(self.data['t'])
        self.max_gap=max_gap

    def at(self,t,width,height):
        if not len(self.times):return None,None
        i=int(np.searchsorted(self.times,t))
        candidates=[j for j in [i-1,i] if 0<=j<len(self.times)]
        i=min(candidates,key=lambda j:abs(float(self.times[j])-t))
        if abs(float(self.times[i])-t)>self.max_gap:return None,None
        k=np.asarray(self.data['kpts'][i],np.float32).copy()
        if not np.isfinite(k).all():return None,None
        k*=np.array([width/float(self.data['width']),height/float(self.data['height'])])
        return k,np.asarray(self.data['conf'][i],np.float32)
