"""Per-operation cost on the board: camera decode, pre-processing, camera effect, recording.
Each alternative is timed on the same real frame (median of repeated runs, one thread of work).

  python3 tools/bench_ops.py --video data/trend_L.mp4 [--camera 0]
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np


def ms(fn, n=100):
    for _ in range(5):
        fn()
    t = []
    for _ in range(n):
        a = time.perf_counter()
        fn()
        t.append((time.perf_counter() - a) * 1000)
    return float(np.median(t))


def row(group, name, v):
    print(f"{group:12s} {name:55s} {v:7.2f} ms", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--camera", type=int, default=None)
    a = ap.parse_args()
    c = cv2.VideoCapture(a.video)
    c.set(1, 150)
    _, f = c.read()                                   # 720x1280 frame with a person
    wide = cv2.resize(cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE), (1920, 1080))

    if a.camera is not None:
        for w, h in [(640, 480), (1280, 720), (1600, 1200), (1920, 1080)]:
            cap = cv2.VideoCapture(a.camera, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(3, w), cap.set(4, h), cap.set(5, 30)
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            lat, raws = [], []
            for i in range(75):
                ok, raw = cap.read()
                if i >= 15:
                    lat.append(time.clock_gettime(time.CLOCK_MONOTONIC) * 1000 - cap.get(cv2.CAP_PROP_POS_MSEC))
                    raws.append(np.ascontiguousarray(raw).copy())
            cap.release()
            raw = raws[-1].reshape(-1)
            row("camera", f"{w}x{h} frame start -> JPEG bytes in the app", float(np.median(lat)))
            row("decode", f"{w}x{h} full ({raw.size // 1024} KB JPEG)", ms(lambda: cv2.imdecode(raw, cv2.IMREAD_COLOR), 60))
            row("decode", f"{w}x{h} half size (IMREAD_REDUCED_COLOR_2)", ms(lambda: cv2.imdecode(raw, cv2.IMREAD_REDUCED_COLOR_2), 60))

    for s in (640, 416):
        def letter(s=s, interp=cv2.INTER_LINEAR):
            sc = s / max(f.shape[:2])
            r = cv2.resize(f, (round(f.shape[1] * sc), round(f.shape[0] * sc)), interpolation=interp)
            r = cv2.copyMakeBorder(r, 0, 0, (s - r.shape[1]) // 2, s - r.shape[1] - (s - r.shape[1]) // 2, cv2.BORDER_CONSTANT, value=(114,) * 3)
            return cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
        row("pre", f"letterbox 720x1280 -> {s} (bilinear, what dx_app does)", ms(letter))
        row("pre", f"letterbox 720x1280 -> {s} (nearest)", ms(lambda: letter(interp=cv2.INTER_NEAREST)))

    for name, it in [("INTER_AREA", cv2.INTER_AREA), ("INTER_LINEAR", cv2.INTER_LINEAR)]:
        row("portrait", f"crop 1600x1200 -> 720x1280 {name}", ms(lambda: cv2.resize(wide[:1080, :608], (720, 1280), interpolation=it)))
        row("portrait", f"1920x1080 -> 1280x720 {name} + rotate", ms(lambda: cv2.rotate(cv2.resize(wide, (1280, 720), interpolation=it), cv2.ROTATE_90_CLOCKWISE)))
    cam720 = cv2.resize(wide, (1280, 720))
    row("portrait", "1280x720 rotate only", ms(lambda: cv2.rotate(cam720, cv2.ROTATE_90_CLOCKWISE)))

    H, W = f.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 8.0, 1.3)
    for name, it in [("bilinear (current)", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST), ("bicubic", cv2.INTER_CUBIC)]:
        row("effect", f"rotate+zoom warpAffine 720x1280 {name}", ms(lambda: cv2.warpAffine(f, M, (W, H), flags=it, borderMode=cv2.BORDER_REPLICATE)))
    row("effect", "zoom without rotation: crop + resize bilinear", ms(lambda: cv2.resize(f[150:1130, 85:635], (W, H))))
    for th in (1, 2, 4):
        cv2.setNumThreads(th)
        row("effect", f"warpAffine bilinear, OpenCV threads = {th}", ms(lambda: cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)))
    cv2.setNumThreads(-1)

    frames = [np.roll(f, i * 7, axis=1) for i in range(30)]
    for name, args in [("ffmpeg x264 ultrafast", ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "21"]),
                       ("ffmpeg x264 veryfast", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]),
                       ("ffmpeg mjpeg", ["-c:v", "mjpeg", "-q:v", "5"]), ("ffmpeg mpeg4 (mp4v)", ["-c:v", "mpeg4", "-q:v", "5"])]:
        cmd = ["ffmpeg", "-v", "error", "-y", "-benchmark", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "720x1280", "-r", "30", "-i", "-"] + args + ["/tmp/enc.mp4"]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.perf_counter()
        u0 = os.times()
        for i in range(150):
            p.stdin.write(frames[i % 30].tobytes())
        p.stdin.close()
        p.wait()
        u1 = os.times()
        cpu = (u1.children_user + u1.children_system - u0.children_user - u0.children_system) / 150 * 1000
        row("record", f"{name}: CPU time per frame ({os.path.getsize('/tmp/enc.mp4') / 150 / 1024:.0f} KB/frame)", cpu)
    w = cv2.VideoWriter("/tmp/enc2.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (720, 1280))
    c0 = time.process_time()
    for i in range(150):
        w.write(frames[i % 30])
    row("record", "OpenCV VideoWriter mp4v: CPU time per frame", (time.process_time() - c0) / 150 * 1000)
    w.release()
    row("record", "H.264 hardware encoder on Pi 5: none (/dev/video11 absent)" if not os.path.exists("/dev/video11") else "hardware encoder node present", 0.0)


if __name__ == "__main__":
    main()
