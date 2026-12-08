"""Live run on Raspberry Pi 5 + DEEPX M1: camera -> pose (NPU) -> move classifier (NPU)
-> per-move camera effects (CPU) -> FPS overlay -> display/save.

  python pi_live.py --src 0 --mode async ...               # USB camera
  python pi_live.py --src dance.mp4 --cam-fps 30 ...       # video file played as a live camera

--mode sync  : one loop does  pre -> NPU (wait) -> post -> classify -> effect, frame by frame.
               The CPU sits idle while the NPU runs, and the NPU sits idle during CPU work.
--mode async : two stages overlap. Stage 1 pre-processes frame N+1 and submits it to the
               NPU (run_async) while stage 2 waits for frame N, then post-processes,
               classifies and renders it. Up to --depth frames are in flight.

A capture thread keeps only the newest camera frame: when processing is slower than the
camera, old frames are dropped (not queued), so the output never falls behind.

--src2 N adds a second camera. Pose and classifier keep running on the first one; the output
cuts to the other camera when the arms are held in an X (--x-detector), or on the C key.
--audio auto records the first camera's microphone and puts the sound into the saved video.
The FPS shown on screen is measured live: output frames in the last 1 s.
"""
import argparse
import glob
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import wave
from collections import defaultdict, deque

import cv2
import numpy as np

from dancecam.classifier import OnnxClassifier
from dancecam.effects import VirtualCamera
from dancecam.motion import MotionCamera
from dancecam.pose import DxPose


class LiveSource(threading.Thread):
    def __init__(self, src, cam_fps, cam_size=(1280, 720), cam_format="MJPG", duration=None, portrait="off"):
        super().__init__(daemon=True)
        self.portrait = portrait
        self.is_file = not src.isdigit()
        if self.is_file:
            self.cap = cv2.VideoCapture(src)
        else:
            self.cap = cv2.VideoCapture(int(src), cv2.CAP_V4L2)
            if cam_format:          # before the size: USB cameras give only 5-10 fps at 720p in YUYV
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam_format))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_size[1])
            self.cap.set(cv2.CAP_PROP_FPS, cam_fps or 30)
        self.duration, self.stopping = duration, False
        self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.cam_fps = cam_fps or self.src_fps
        self.skip = max(1, int(round(self.src_fps / self.cam_fps))) if self.is_file else 1
        self.lock = threading.Condition()
        self.frame, self.seq, self.t_cap, self.done, self.produced = None, -1, 0.0, False, 0
        w, h = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.out_size = (w, h) if portrait == "off" else (720, 1280)

    def shape(self, f):
        """9:16 portrait (Shorts / Reels) from a landscape camera, done in this thread.
        crop       : camera stays as is; the centre 9:16 strip of the frame is used
        cw / ccw   : camera turned on its side; the frame is rotated, keeping the full sensor width
        Crop first, then resize, then rotate, so the expensive steps run on few pixels."""
        if self.portrait == "off":
            return f
        h, w = f.shape[:2]
        if self.portrait == "crop":
            cw = min(w, round(h * 9 / 16))
            x0 = (w - cw) // 2
            return cv2.resize(f[:, x0:x0 + cw], (720, 1280), interpolation=cv2.INTER_AREA)
        ch = min(h, round(w * 9 / 16))
        y0 = (h - ch) // 2
        f = cv2.resize(f[y0:y0 + ch], (1280, 720), interpolation=cv2.INTER_AREA)
        return cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE if self.portrait == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE)

    def run(self):
        t0 = time.perf_counter()
        i = 0
        while not self.stopping:
            ok, f = self.cap.read()
            if not ok:
                break
            if self.duration and time.perf_counter() - t0 >= self.duration:
                break
            if i % self.skip:
                i += 1
                continue
            if self.is_file:                       # release frames at camera speed
                dt = t0 + self.produced / self.cam_fps - time.perf_counter()
                if dt > 0:
                    time.sleep(dt)
            t_cap = time.perf_counter()
            f = self.shape(f)
            with self.lock:
                self.frame, self.seq, self.t_cap = f, self.produced, t_cap
                self.lock.notify_all()
            self.produced += 1
            i += 1
        with self.lock:
            self.done = True
            self.lock.notify_all()

    def stop(self):
        self.stopping = True

    def latest(self, last_seq):
        with self.lock:
            while self.seq == last_seq and not self.done:
                self.lock.wait(0.5)
            if self.seq == last_seq:
                return None
            return self.frame, self.seq, self.t_cap


class SecondCamera(threading.Thread):
    """Camera B. grab() keeps the USB stream flowing without decoding; a frame is decoded
    (and shaped like camera A) only while it is on screen."""

    def __init__(self, src, cam_fps, cam_size, cam_format, shape):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(int(src), cv2.CAP_V4L2) if src.isdigit() else cv2.VideoCapture(src)
        if cam_format and src.isdigit():
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam_format))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_size[1])
        self.cap.set(cv2.CAP_PROP_FPS, cam_fps or 30)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open the second camera: {src}")
        self.shape, self.want, self.stopping = shape, False, False
        self.cv = threading.Condition()
        self.image, self.stamp, self.decoded = None, 0.0, 0

    def run(self):
        while not self.stopping:
            if not self.cap.grab():
                break
            stamp = time.perf_counter()
            if self.want or self.image is None:
                ok, f = self.cap.retrieve()
                if ok:
                    f = self.shape(f)
                    with self.cv:
                        self.image, self.stamp, self.decoded = f, stamp, self.decoded + 1
                        self.cv.notify_all()

    def frame(self, newer_than=None):
        """Latest decoded frame; right after a switch, wait briefly for a fresh one."""
        with self.cv:
            if newer_than is not None:
                self.cv.wait_for(lambda: self.stamp > newer_than, 0.06)
            return self.image

    def close(self):
        self.stopping = True
        self.join(2.0)
        self.cap.release()


def camera_mic(src):
    """ALSA device of the microphone built into /dev/video<src> (same USB device), or None."""
    video = os.path.realpath(f"/sys/class/video4linux/video{src}/device")
    for card in glob.glob("/sys/class/sound/card[0-9]*"):
        if os.path.dirname(os.path.realpath(card + "/device")) == os.path.dirname(video):
            return f"plughw:{card.rsplit('card', 1)[1]},0"
    return None


class AudioRecorder(threading.Thread):
    """arecord -> WAV, remembering when the first sample was taken (perf_counter clock)."""
    RATE, CHANNELS = 48000, 2

    def __init__(self, device, path):
        super().__init__(daemon=True)
        self.device, self.path, self.t0, self.samples = device, path, None, 0
        self.proc = subprocess.Popen(
            ["arecord", "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-r", str(self.RATE),
             "-c", str(self.CHANNELS), "--period-time=20000"], stdout=subprocess.PIPE, start_new_session=True)

    def run(self):
        size = 2 * self.CHANNELS
        with wave.open(self.path, "wb") as w:
            w.setnchannels(self.CHANNELS)
            w.setsampwidth(2)
            w.setframerate(self.RATE)
            while True:
                chunk = self.proc.stdout.read(self.RATE // 50 * size)          # 20 ms
                if not chunk:
                    break
                if self.t0 is None:
                    self.t0 = time.perf_counter() - len(chunk) / size / self.RATE
                w.writeframes(chunk)
                self.samples += len(chunk) // size

    def stop(self):
        self.proc.terminate()
        self.join(5.0)
        self.proc.wait()


def add_audio(video, audio, video_t0, delay):
    """Mux the WAV into the video so that sound and picture start at the same moment.
    delay: how long after the real event a camera frame is time-stamped (USB transfer)."""
    if audio.t0 is None or audio.samples == 0:
        return {"error": "no sound was recorded (microphone busy?)"}
    offset = (video_t0 - delay) - audio.t0          # > 0: the sound started earlier than the picture
    tmp = video + ".audio.mp4"
    cut = ["-ss", f"{offset:.3f}"] if offset >= 0 else ["-itsoffset", f"{-offset:.3f}"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", video, *cut, "-i", audio.path, "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", tmp]
    if subprocess.run(cmd).returncode != 0:
        return {"error": "ffmpeg could not add the sound; the WAV file is kept", "wav": audio.path}
    os.replace(tmp, video)
    os.remove(audio.path)
    return {"device": audio.device, "seconds": round(audio.samples / audio.RATE, 1), "trimmed_s": round(offset, 3)}


class Writer(threading.Thread):
    """Saves frames off the processing loop."""

    def __init__(self, path, fps, size, codec="x264"):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize=64)
        self.proc = self.w = None
        self.off = codec == "off"
        if self.off:
            pass
        elif codec == "x264" and shutil.which("ffmpeg"):   # H.264: much cleaner than OpenCV's mp4v, costs ~1 CPU core
            self.proc = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "21",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        else:
            self.w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.dropped = 0
        self.carry = 0                     # repeats owed by frames that did not fit

    def put(self, f, times=1):
        """times > 1 when camera frames were skipped: the saved video keeps camera time
        (the last output stays on screen, as it would on a live display)."""
        try:
            self.q.put_nowait((f, times + self.carry))
            self.carry = 0
        except queue.Full:
            self.dropped += 1
            self.carry += times

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            f, times = item
            if self.off:
                continue
            for _ in range(times):
                if self.proc:
                    self.proc.stdin.write(f.tobytes())
                else:
                    self.w.write(f)
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.w is not None:
            self.w.release()


class Display(threading.Thread):
    """Shows the newest output frame (for the VNC demo) without blocking processing."""

    def __init__(self, scale=0.5, on_quit=None):
        super().__init__(daemon=True)
        self.scale, self.frame, self.stop, self.on_quit = scale, None, False, on_quit
        self.switch_key = False                                    # set by the C key
        self.cv = threading.Condition()

    def put(self, f):
        with self.cv:
            self.frame = f
            self.cv.notify()

    def run(self):
        cv2.namedWindow("dance cam (Pi5 + M1)", cv2.WINDOW_AUTOSIZE)
        while not self.stop:
            with self.cv:
                self.cv.wait(0.1)
                f, self.frame = self.frame, None
            if f is not None:
                cv2.imshow("dance cam (Pi5 + M1)", cv2.resize(f, None, fx=self.scale, fy=self.scale))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                self.switch_key = True
            if key in (27, ord("q")):                       # Esc / Q: stop and save
                self.stop = True
                if self.on_quit:
                    self.on_quit()
        cv2.destroyAllWindows()


def arms_hang(k, below):
    """Both wrists more than ``below`` torso lengths under the shoulder line."""
    shoulders = (k[5] + k[6]) / 2
    torso = max(5.0, float(np.linalg.norm(shoulders - (k[11] + k[12]) / 2)))
    return bool(min(k[9, 1], k[10, 1]) - shoulders[1] > below * torso)


def draw_hud(img, fps, mode, infer_ms, npu_ms, lat_ms, move, prob, theta, zoom):
    """Small, cheap overlay: one filled box + 4 text lines."""
    cv2.rectangle(img, (0, 0), (470, 150), (0, 0, 0), -1)
    cv2.putText(img, f"FPS {fps:4.1f}", (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, f"Pi5 + DEEPX M1 | {mode}", (14, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"pose infer {infer_ms:4.1f} ms (NPU {npu_ms:3.1f}) | lat {lat_ms:3.0f} ms", (14, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    tag = f"{move or '-'}" + ("" if prob is None else f" {prob * 100:3.0f}%")
    cv2.putText(img, f"{tag} | roll {theta:+5.1f} zoom {zoom:.2f}", (14, 138),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)


class Back:
    """Everything after the pose keypoints: classify -> label filter -> camera move ->
    FPS overlay -> save/show, plus per-frame logging. Shared by both modes."""

    def __init__(self, args, labels, fx, W, H, mode, writer, display, cam2=None, switcher=None):
        self.cam2, self.xsw, self.size = cam2, switcher, (W, H)
        self.on_b, self.switch_stamp, self.switches = False, None, []
        self.clock_fps, self.written = None, 0        # set when audio is recorded
        self.motion = args.motion
        if self.motion:          # no classifier: camera moves come from joint motion only
            self.clf = None
            self.cam = MotionCamera(W, H, args.motion_preset)
            self.last_event, self.event_t = "", -1.0
        else:
            self.clf = OnnxClassifier(args.clf, window_s=args.window, every=2, labels=labels)
            self.cam = VirtualCamera(W, H, args.effects)
        self.hold, self.minp = fx.get("label_hold_s", 0.1), fx.get("label_min_prob", 0.5)
        self.arms_down = fx.get("arms_down_idle")       # None: trust the classifier as it is
        self.labels, self.mode, self.wr, self.disp, self.hud = labels, mode, writer, display, not args.no_hud
        self.active, self.cand, self.since, self.aprob = None, None, 0.0, 0.0
        self.t0, self.n, self.last_seq = None, 0, -1
        self.out_times = deque()
        self.stage = defaultdict(float)
        self.lat = []
        self.rec = defaultdict(list)

    def step(self, frame, seq, t_cap, k, c, npu_ms, pre_ms, post_ms, npu_wall_ms, infer_ms):
        if self.t0 is None:
            self.t0 = t_cap
        t = t_cap - self.t0
        a = time.perf_counter()
        x_fired = x_busy = False
        if self.xsw is not None:
            cmd = self.xsw.update(t, k, c)
            x_fired = "SWITCH" in cmd.events
            x_busy = self.xsw.x_latched or cmd.mode in ("X_HOLD", "SWITCH")
        lab, prob = self.clf.update(t, k, c) if self.clf else (None, 0.0)
        # The classifier never saw "standing with the arms down" and calls it a selfie pose (zoom).
        if self.clf and self.arms_down is not None and k is not None and arms_hang(k, self.arms_down):
            lab, prob = "idle", 1.0
        if self.clf is None:
            pass
        elif x_busy:                  # the X is a command, not a dance move: no effect meanwhile
            self.active, self.cand = None, None
        elif prob >= self.minp and lab != self.active:
            if lab != self.cand:
                self.cand, self.since = lab, t
            if t - self.since >= self.hold:
                self.active, self.cand, self.aprob = lab, None, prob
        elif lab == self.active:
            self.cand = None
            self.aprob = prob
        b = time.perf_counter()
        if self.motion:
            z, th, cx, cy, eff = self.cam.update(t, k, conf=c)
        else:
            z, th, cx, cy, eff = self.cam.update(t, k, self.active)
        if self.disp is not None and self.disp.switch_key:
            self.disp.switch_key, x_fired = False, True
        out = None
        if self.cam2 is not None:
            if x_fired:
                self.on_b = not self.on_b
                self.cam2.want, self.switch_stamp = self.on_b, time.perf_counter()
                self.switches.append((round(t, 2), "B" if self.on_b else "A"))
            if self.on_b:
                other = self.cam2.frame(newer_than=self.switch_stamp)
                self.switch_stamp = None
                if other is not None:
                    out = other.copy() if (other.shape[1], other.shape[0]) == self.size else cv2.resize(other, self.size)
        if out is None:                 # camera A is on air (its effect is only drawn when shown)
            out = self.cam.render(frame, z, th, cx, cy)
        d = time.perf_counter()
        now = d
        self.out_times.append(now)
        while self.out_times and self.out_times[0] < now - 1.0:
            self.out_times.popleft()
        fps = (len(self.out_times) - 1) / max(1e-3, self.out_times[-1] - self.out_times[0]) if len(self.out_times) > 1 else 0.0
        lat_ms = (now - t_cap) * 1000
        if self.hud:
            if self.motion:
                ev = self.cam.signals.get("events", [])
                if ev:
                    self.last_event, self.event_t = ev[-1].upper(), t
                shown = f"MOTION {self.last_event if t - self.event_t < 0.5 else ''}"
                draw_hud(out, fps, self.mode, infer_ms, npu_ms, lat_ms, shown, None, th, z)
            else:
                shown = self.active
                if self.cam2 is not None:
                    shown = f"CAM {'B' if self.on_b else 'A'} | {'X' if x_busy else self.active or '-'}"
                draw_hud(out, fps, self.mode, infer_ms, npu_ms, lat_ms, shown, self.aprob if self.active else 0.0, th, z)
        e = time.perf_counter()
        if self.clock_fps:        # one slot per 1/fps of capture time, so the picture cannot drift from the sound
            behind = t * self.clock_fps + 1 - self.written
            times = 0 if behind < -0.5 else 1 if behind < 2.0 else int(round(behind))
            self.written += times
        else:
            times = max(1, seq - self.last_seq) if self.last_seq >= 0 else 1
        if times:
            self.wr.put(out, times)
        self.last_seq = seq
        if self.disp is not None:
            self.disp.put(out)
        f_ = time.perf_counter()
        s = self.stage
        s["pre"] += pre_ms / 1000
        s["npu_wait"] += npu_wall_ms / 1000
        s["post"] += post_ms / 1000
        s["classify"] += b - a
        s["effect_render"] += d - b
        s["hud"] += e - d
        s["queue_out"] += f_ - e
        self.lat.append(f_ - t_cap)
        r = self.rec
        probs = self.clf.probs if self.clf else None
        r["t"].append(t); r["seq"].append(seq); r["fps"].append(fps); r["pose_ms"].append(npu_ms)
        r["kpts"].append(k if k is not None else np.full((17, 2), np.nan, np.float32))
        r["conf"].append(c if c is not None else np.zeros(17, np.float32))
        r["probs"].append(probs if probs is not None else np.zeros(len(self.labels), np.float32))
        r["active"].append(self.active or ""); r["effect"].append(eff)
        r["theta"].append(th); r["zoom"].append(z); r["cx"].append(cx); r["cy"].append(cy)
        r["signal"].append(self.cam.last_signal); r["lat_ms"].append(lat_ms); r["npu_ms"].append(npu_ms); r["infer_ms"].append(infer_ms)
        if self.xsw is not None:
            r["on_b"].append(self.on_b)
            r["x_prob"].append(0.0 if self.xsw.xmodel is None else self.xsw.xmodel.probability)
        self.n += 1


def run_sync(src, pose, back):
    last = -1
    while True:
        got = src.latest(last)
        if got is None:
            break
        frame, seq, t_cap = got
        last = seq
        a = time.perf_counter()
        x, ctx = pose.prepare(frame)
        b = time.perf_counter()
        out = pose.ie.run([x])
        c = time.perf_counter()
        k, conf = pose.finish(out, ctx)
        d = time.perf_counter()
        npu, inf = pose.ie.get_npu_inference_time() / 1000, pose.ie.get_latency() / 1000
        back.step(frame, seq, t_cap, k, conf, npu, (b - a) * 1000, (d - c) * 1000, (c - b) * 1000, inf)


def run_async(src, pose, back, depth):
    """Stage 1 (thread): newest frame -> pre -> run_async.  Stage 2 (this thread):
    wait -> post -> classify -> effect -> overlay -> save. The bounded queue keeps at
    most `depth` frames in flight, so latency stays bounded."""
    inflight = queue.Queue(maxsize=depth)

    def submit():
        last = -1
        while True:
            got = src.latest(last)
            if got is None:
                break
            frame, seq, t_cap = got
            last = seq
            a = time.perf_counter()
            x, ctx = pose.prepare(frame)
            b = time.perf_counter()
            jid = pose.ie.run_async([x])
            inflight.put((jid, x, ctx, frame, seq, t_cap, (b - a) * 1000))   # blocks when full
        inflight.put(None)

    th = threading.Thread(target=submit, daemon=True)
    th.start()
    while True:
        item = inflight.get()
        if item is None:
            break
        jid, x, ctx, frame, seq, t_cap, pre_ms = item
        c0 = time.perf_counter()
        out = pose.ie.wait(jid)
        c = time.perf_counter()
        k, conf = pose.finish(out, ctx)
        d = time.perf_counter()
        npu, inf = pose.ie.get_npu_inference_time() / 1000, pose.ie.get_latency() / 1000
        back.step(frame, seq, t_cap, k, conf, npu, pre_ms, (d - c) * 1000, (c - c0) * 1000, inf)
    th.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="camera index or video file")
    ap.add_argument("--cam-fps", type=float, default=30)
    ap.add_argument("--pose", required=True, help="pose .dxnn: YOLOv5-Pose PPU 640 (default in run_*.sh) or YOLOv8n-Pose 640")
    ap.add_argument("--clf", default=None, help="classifier .dxnn (or .onnx); not needed with --motion")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--motion", action="store_true", help="camera moves from joint motion only (no classifier)")
    ap.add_argument("--motion-preset", default=None, help="json overriding dancecam/motion.py defaults")
    ap.add_argument("--window", type=float, default=0.33)
    ap.add_argument("--effects", default="presets/trend_effects.json")
    ap.add_argument("--mode", choices=["sync", "async"], default="sync")
    ap.add_argument("--depth", type=int, default=2, help="async: frames in flight")
    ap.add_argument("--out", default="runs_pi/out.mp4")
    ap.add_argument("--show", action="store_true", help="show the output window (VNC demo)")
    ap.add_argument("--no-hud", action="store_true", help="no FPS overlay on the output")
    ap.add_argument("--cam-size", default="auto", help="camera capture size WxH (auto: 1280x720; crop 1600x1200; cw/ccw 1920x1080)")
    ap.add_argument("--portrait", choices=["off", "crop", "cw", "ccw"], default="off",
                    help="9:16 output from the camera: crop = centre strip, cw/ccw = camera turned on its side")
    ap.add_argument("--cam-format", default="MJPG", help="camera pixel format ('' = driver default)")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--record", choices=["x264", "mp4v", "off"], default="x264",
                    help="saved video: x264 (clean, ~1 core), mp4v (light, blocky), off (live view only)")
    ap.add_argument("--src2", default=None, help="second camera; the output switches between the two")
    ap.add_argument("--x-detector", choices=["off", "model", "rule"], default="off",
                    help="switch cameras when the arms are held in an X: trained model or geometry rule")
    ap.add_argument("--x-model", default="models/xswitch.dxnn")
    ap.add_argument("--audio", default="off", help="off, auto (microphone of the first camera) or an ALSA device")
    ap.add_argument("--audio-delay", type=float, default=0.05,
                    help="seconds; raise if the sound comes late in the saved video, lower if early")
    args = ap.parse_args()
    if args.x_detector != "off" and args.src2 is None:
        ap.error("--x-detector switches between two cameras: give --src2")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if not args.motion and not (args.clf and args.labels):
        ap.error("--clf and --labels are required unless --motion is given")
    labels = json.load(open(args.labels, encoding="utf-8")) if args.labels else []
    fx = json.load(open(args.effects, encoding="utf-8"))
    pose = DxPose(args.pose)
    pose.picker.track = args.motion          # several people in view: stay on one
    auto = {"off": "1280x720", "crop": "1600x1200", "cw": "1920x1080", "ccw": "1920x1080"}   # all measured at 30 fps
    size = args.cam_size if args.cam_size != "auto" else auto[args.portrait]
    cw, ch = map(int, size.lower().split("x"))
    src = LiveSource(args.src, args.cam_fps, (cw, ch), args.cam_format, args.duration, args.portrait)
    W, H = src.out_size
    cam2 = None if args.src2 is None else SecondCamera(args.src2, args.cam_fps, (cw, ch), args.cam_format, src.shape)
    switcher = None
    if args.x_detector != "off":
        from dancecam.gesture_x.actions import ActionController
        switcher = ActionController(W, H, {"x_detector": args.x_detector, "x_model": os.path.abspath(args.x_model)})
    wr = Writer(args.out, src.cam_fps, (W, H), args.record)
    wr.start()
    disp = None
    if args.show:
        disp = Display(scale=min(1.0, 900 / H, 1280 / W), on_quit=src.stop)
        disp.start()
    mode = ("Sync" if args.mode == "sync" else f"Async (depth {args.depth})") + (" | motion" if args.motion else "")
    back = Back(args, labels, fx, W, H, mode, wr, disp, cam2, switcher)

    audio = None
    if args.audio != "off" and args.record != "off":
        device = camera_mic(args.src) if args.audio == "auto" else args.audio
        if device is None or not shutil.which("arecord") or not shutil.which("ffmpeg"):
            print("no microphone (or arecord / ffmpeg missing): recording without sound")
        else:
            audio = AudioRecorder(device, args.out.rsplit(".", 1)[0] + ".wav")
            audio.start()
            back.clock_fps = src.cam_fps
            print(f"recording sound from {device}")
    if cam2 is not None:
        cam2.start()
    src.start()
    t_start = time.perf_counter()
    if args.mode == "sync":
        run_sync(src, pose, back)
    else:
        run_async(src, pose, back, args.depth)
    wall = time.perf_counter() - t_start
    if cam2 is not None:
        cam2.close()

    if audio is not None:
        audio.stop()
    wr.q.put(None)
    wr.join()
    sound = None
    if audio is not None and back.t0 is not None:
        sound = add_audio(args.out, audio, back.t0, args.audio_delay)
    if disp is not None:
        disp.stop = True
        disp.join(1)
    n = back.n
    fps_live = np.array(back.rec["fps"][int(src.cam_fps):] or [0])     # after the first second
    rep = {
        "mode": mode,
        "camera_fps": src.cam_fps, "camera_frames": src.produced, "processed": n, "dropped": src.produced - n,
        "processed_fps": round(n / wall, 1),
        "fps_on_screen": {"mean": round(float(fps_live.mean()), 1), "min": round(float(fps_live.min()), 1)},
        "ms_per_frame": {k_: round(v / n * 1000, 2) for k_, v in back.stage.items()},
        "pose_npu_core_ms": round(float(np.mean(back.rec["npu_ms"])), 2),
        "pose_infer_latency_ms": round(float(np.mean(back.rec["infer_ms"])), 2),
        "classifier_npu_ms_per_call": round(back.clf.t_infer / max(1, n // 2) * 1000, 2) if back.clf else None,
        "latency_ms": {"median": round(float(np.median(back.lat)) * 1000, 1),
                       "p95": round(float(np.percentile(back.lat, 95)) * 1000, 1)},
        "writer_dropped": wr.dropped,
    }
    if sound is not None:
        rep["audio"] = sound
    if cam2 is not None:
        rep["two_cameras"] = {"x_detector": args.x_detector, "switches": back.switches, "camera_b_frames_decoded": cam2.decoded}
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    stem = args.out.rsplit(".", 1)[0]
    json.dump(rep, open(stem + "_report.json", "w"), ensure_ascii=False, indent=1)
    np.savez_compressed(stem + "_frames.npz", labels=np.array(labels),
                        **{k_: np.array(v) for k_, v in back.rec.items()})


if __name__ == "__main__":
    main()
