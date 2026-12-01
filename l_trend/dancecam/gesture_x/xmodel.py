"""Learned X detector: a small CNN over the last 0.33 s of joints (same input as the L-trend model).

Input: (3, 16, 17) = x, y relative to the hips in torso lengths, and per-joint speed, coded 0..255.
Only the upper body and hips are used. Trained in dance_project/xswitch/train_x.py; the encoding
below must stay identical to the training code. Runs on the NPU (.dxnn) or, on a PC, with the
.onnx file next to it.
"""
from collections import deque
from pathlib import Path

import numpy as np

WINDOW_S, T_WIN = 0.33, 16
USED = [0, 5, 6, 7, 8, 9, 10, 11, 12]
UNUSED = [j for j in range(17) if j not in USED]


def encode(window):
    """window: (frames, 17, 2) pixels -> (3, 16, 17) float32, or None if the torso cannot be measured."""
    w = np.asarray(window, np.float32)
    w = w[np.linspace(0, len(w) - 1, T_WIN).round().astype(int)]
    hip = (w[:, 11] + w[:, 12]) / 2
    torso = np.linalg.norm((w[:, 5] + w[:, 6]) / 2 - hip, axis=1)
    torso = torso[torso > 1]
    scale = float(np.median(torso)) if len(torso) else 0.0
    if scale <= 1:
        return None
    w = (w - hip.mean(0)) / scale
    speed = np.zeros((T_WIN, 17), np.float32)
    speed[1:] = np.linalg.norm(np.diff(w, axis=0), axis=2)
    img = np.stack([np.clip(w[..., 0] / 3, -1, 1) * 127.5 + 127.5,
                    np.clip(w[..., 1] / 3, -1, 1) * 127.5 + 127.5,
                    np.clip(speed, 0, 1) * 255], 0).astype(np.float32)
    img[:2, :, UNUSED] = 127.5
    img[2, :, UNUSED] = 0
    return img


class XModel:
    def __init__(self, path):
        path = Path(path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        try:
            from dx_engine import InferenceEngine
        except ImportError:
            InferenceEngine = None
        if InferenceEngine is not None and path.suffix == ".dxnn":
            engine = InferenceEngine(str(path))
            self.backend = "NPU"
            self._run = lambda img: engine.run(
                [np.ascontiguousarray(np.clip(np.round(img), 0, 255).astype(np.uint8).transpose(1, 2, 0)[None])])[0]
        else:
            import onnxruntime as ort
            session = ort.InferenceSession(str(path.with_suffix(".onnx")), providers=["CPUExecutionProvider"])
            self.backend = "CPU (onnx)"
            self._run = lambda img: session.run(None, {"input": img[None]})[0]
        self.reset()

    def reset(self):
        self.history = deque()
        self.probability = 0.0

    def __call__(self, t, kpts, conf):
        """Probability that the window ending now shows the X."""
        self.probability = 0.0
        if np.isfinite(kpts[USED]).all():
            self.history.append((t, np.nan_to_num(np.asarray(kpts, np.float32))))
        while self.history and self.history[0][0] < t - WINDOW_S + 1e-6:
            self.history.popleft()
        if (len(self.history) >= 4 and self.history[-1][0] == t and min(conf[[7, 8, 9, 10]]) >= 0.15):
            img = encode(np.stack([k for _, k in self.history]))
            if img is not None:
                logits = np.asarray(self._run(img), np.float64).reshape(-1)
                e = np.exp(logits - logits.max())
                self.probability = float(e[1] / e.sum())
        return self.probability
