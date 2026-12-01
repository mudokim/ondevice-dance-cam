"""Speed and accuracy of pose .dxnn models on the board.

  python3 tools/bench_pose.py --videos data/trend_L.mp4 data/mirror_L.mp4 \
      --ref <large pose model.dxnn> --models name=path:kind ... --out pose_bench.json

kind: yolo (YOLOv8/11 pose, float output), yolo-noort (same, CPU tail task off is not decodable here,
only timed) or ppu (YOLOv5 pose with PPU). Accuracy is agreement with the --ref model on the same
frames (a pseudo ground truth, not labels): joints 5..16 where the reference confidence > 0.5,
error divided by the reference torso length.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.expanduser("~/dx-all-suite/dx-runtime/dx_app/src/python_example"))
from dx_engine import InferenceEngine                                   # noqa: E402
from common.processors import (LetterboxPreprocessor, YOLOv8PosePostprocessor,  # noqa: E402
                               YOLOv5PosePPUPostprocessor)


class Model:
    def __init__(self, path, kind):
        self.ie = InferenceEngine(path)
        h, w = self.ie.get_input_tensors_info()[0]["shape"][1:3]
        self.pre = LetterboxPreprocessor(int(w), int(h))
        cls = YOLOv5PosePPUPostprocessor if kind == "ppu" else YOLOv8PosePostprocessor
        self.post = cls(int(w), int(h), {})
        self.size = int(w)

    def __call__(self, f):
        a = time.perf_counter()
        x, ctx = self.pre.process(f)
        b = time.perf_counter()
        out = self.ie.run([x])
        c = time.perf_counter()
        res = self.post.process(out, ctx)
        d = time.perf_counter()
        k = conf = None
        if res:
            r = max(res, key=lambda r: (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))
            k = np.array([[p.x, p.y] for p in r.keypoints], np.float32)
            conf = np.array([p.confidence for p in r.keypoints], np.float32)
        return k, conf, ((b - a) * 1000, (c - b) * 1000, (d - c) * 1000)

    def throughput(self, frames, depth, seconds=6):
        xs = [self.pre.process(f) for f in frames[:60]]
        q, n, t0 = [], 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            x, ctx = xs[n % len(xs)]
            q.append((self.ie.run_async([x]), ctx))
            n += 1
            if len(q) >= depth:
                j, ctx = q.pop(0)
                self.post.process(self.ie.wait(j), ctx)
        for j, _ in q:
            self.ie.wait(j)
        return n / (time.perf_counter() - t0)


def load(path, step, shrink=1.0):
    c = cv2.VideoCapture(path)
    out, i = [], 0
    while True:
        ok, f = c.read()
        if not ok:
            return out
        if i % step == 0:
            if shrink != 1.0:                 # person farther away: smaller picture on a grey canvas
                h, w = f.shape[:2]
                small = cv2.resize(f, (round(w * shrink), round(h * shrink)), interpolation=cv2.INTER_AREA)
                f = np.full_like(f, 114)
                y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
                f[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
            out.append(f)
        i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--out", default="pose_bench.json")
    ap.add_argument("--shrink", type=float, default=1.0)
    a = ap.parse_args()
    vids = {os.path.splitext(os.path.basename(v))[0]: load(v, a.step, a.shrink) for v in a.videos}
    ref_m = Model(a.ref, "yolo")
    ref = {n: [ref_m(f)[:2] for f in fr] for n, fr in vids.items()}
    del ref_m
    result = {}
    for spec in a.models:
        name, rest = spec.split("=", 1)
        path, kind = rest.rsplit(":", 1)
        m = Model(os.path.expanduser(path), kind)
        for f in next(iter(vids.values()))[:20]:
            m(f)
        times, per = [], {}
        for n, fr in vids.items():
            err, det, kp = [], 0, []
            for f, (rk, rc) in zip(fr, ref[n]):
                k, c, t = m(f)
                times.append(t)
                kp.append((np.full((17, 2), np.nan) if k is None else k, np.zeros(17) if c is None else c))
                if rk is None:
                    continue
                if k is None:
                    continue
                det += 1
                torso = np.linalg.norm((rk[5] + rk[6]) / 2 - (rk[11] + rk[12]) / 2) or 1.0
                ok = np.where(rc[5:] > 0.5)[0] + 5
                err.extend(np.linalg.norm(k[ok] - rk[ok], axis=1) / torso)
            nref = sum(r[0] is not None for r in ref[n])
            err = np.array(err)
            per[n] = {"detect_pct": round(100 * det / max(nref, 1), 1), "err_median": round(float(np.median(err)), 4),
                      "err_p95": round(float(np.percentile(err, 95)), 4), "within_0.2torso_pct": round(100 * float((err < 0.2).mean()), 1)}
            np.savez(f"/tmp/kp_{name}_{n}.npz", kpts=np.array([x[0] for x in kp]), conf=np.array([x[1] for x in kp]))
        t = np.median(np.array(times), axis=0)
        result[name] = {"input": m.size, "pre_ms": round(float(t[0]), 2), "run_ms": round(float(t[1]), 2), "post_ms": round(float(t[2]), 2),
                        "total_ms": round(float(t.sum()), 2),
                        "async_fps": {d: round(m.throughput(next(iter(vids.values())), d), 1) for d in (1, 2, 3)},
                        "accuracy": per}
        print(name, json.dumps(result[name]), flush=True)
    json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
