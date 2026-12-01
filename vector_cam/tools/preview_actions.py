"""Preview both camera modes on saved poses: input + skeleton | ACTIONS result | VECTOR result (with audio-free video).

  python tools/preview_actions.py out.mp4 video1.mp4 poses1.npz [video2.mp4 poses2.npz ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gesturecam.actions import ActionController  # noqa: E402
from gesturecam.camera import Camera  # noqa: E402
from gesturecam.vector import VectorController  # noqa: E402

EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
PW, PH, FPS = 405, 720, 30


def main():
    out, pairs = sys.argv[1], sys.argv[2:]
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (PW * 3, PH))
    for video, npz in zip(pairs[::2], pairs[1::2]):
        d = np.load(npz)
        T, K, C = d["t"], d["kpts"], d["conf"]
        cap = cv2.VideoCapture(video)
        sfps = cap.get(cv2.CAP_PROP_FPS) or FPS
        W, H = int(cap.get(3)), int(cap.get(4))
        modes = [(title, kind(W, H)) for title, kind in (("1 ACTIONS", ActionController), ("2 VECTOR", VectorController))]
        modes = [(title, ctrl, Camera(W, H, ctrl.cfg)) for title, ctrl in modes]
        i, next_t = 0, 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t, i = i / sfps, i + 1
            if t + 1e-6 < next_t:
                continue
            next_t += 1 / FPS
            j = int(np.argmin(np.abs(T - t)))
            seen = abs(T[j] - t) < 0.05 and np.isfinite(K[j]).all()
            k, c = (K[j], C[j]) if seen else (None, None)
            left = frame.copy()
            if seen:
                for p, q in EDGES:
                    if c[p] > 0.3 and c[q] > 0.3:
                        cv2.line(left, tuple(map(int, k[p])), tuple(map(int, k[q])), (0, 220, 255), 4)
            left = cv2.resize(left, (PW, PH))
            cv2.putText(left, f"{Path(video).stem} {t:5.1f}s", (12, PH - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            panels = [left]
            for title, ctrl, cam in modes:
                cmd = ctrl.update(t, k, c)
                result = cv2.resize(cam.render(frame, t, cmd)[0], (PW, PH))
                cv2.rectangle(result, (0, 0), (PW, 50), (20, 20, 20), -1)
                channels = getattr(cmd, "channels", None)
                cv2.putText(result, title if channels else f"{title}: {cmd.label}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (70, 255, 120), 2)
                if channels:
                    for row, (key, name) in enumerate((("x", "SIDE"), ("up", "UP"), ("zoom", "ZOOM"), ("tilt", "TILT"), ("sit", "SIT"))):
                        y, v = 74 + row * 24, channels[key]
                        cv2.putText(result, name, (10, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.line(result, (130, y - 8), (130, y + 8), (160, 160, 160), 1)
                        if abs(v) > 0.02:
                            cv2.rectangle(result, (130, y - 6), (130 + int(v * 64), y + 6), (70, 255, 120), -1)
                cv2.line(result, (0, 0), (0, PH), (255, 255, 255), 3)
                panels.append(result)
            writer.write(np.hstack(panels))
    writer.release()


if __name__ == "__main__":
    main()
