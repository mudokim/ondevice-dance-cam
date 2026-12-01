"""Motion mode: camera moves driven only by joint motion (no move classifier).

Works for any dance because it reads generic body signals, all in torso lengths:
  tilt    : feet pushed to one side of the hip            -> roll toward that side
  swing   : fast wrist motion relative to the hip          -> camera shifts in that direction, then drifts back
  impact  : hip or a foot moving down fast, then stopping  -> quick dip toward the floor and back (jump landing, stomp)
  energy  : average joint speed                            -> slight zoom-in while the dance is intense
Deadzones, thresholds and a cooldown keep the camera still during small movements.
Values live in presets/motion.json.
"""
import json
import math
from collections import deque

import numpy as np

from .effects import VirtualCamera, _ema

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 9, 10, 11, 12, 15, 16
BODY = list(range(5, 17))          # shoulders .. ankles (face points are noisy)

DEFAULT = {
    "base_zoom": 1.12,             # leaves room to move the crop
    "tilt_max_deg": 12, "tilt_deadzone": 0.15, "tilt_full": 0.6, "tilt_tau": 0.10,
    "swing_on": 7.0, "swing_gain": 0.12, "swing_return_s": 0.4, "swing_max_shift": 0.10, "swing_y_ratio": 0.5,
    "impact_speed": 2.8, "impact_stop": 0.6, "impact_window_s": 0.15, "impact_cooldown_s": 0.45,
    "impact_dip": 0.06, "impact_zoom": 0.06, "impact_attack_s": 0.04, "impact_release_s": 0.25,
    "energy_low": 1.6, "energy_high": 2.7, "energy_zoom": 0.10, "energy_tau": 0.4,
    "follow_tau": 0.5, "move_tau": 0.08, "kpt_tau": 0.03,
    # a jump bigger than this between two frames is an edit cut / another person, not motion
    "cut_hip_jump": 1.2, "cut_scale": 0.35, "cut_scale_hip": 0.5, "cut_hold_s": 0.2,
    "min_conf": 0.35,              # joints below this confidence do not drive effects
}


class MotionCamera(VirtualCamera):
    def __init__(self, width, height, preset_path=None):
        self.W, self.H = width, height
        self.cfg = dict(DEFAULT)
        if preset_path:
            self.cfg.update(json.load(open(preset_path, encoding="utf-8")))
        self.z, self.theta = self.cfg["base_zoom"], 0.0
        self.cx, self.cy = width / 2, height / 2
        self.fx, self.fy = width / 2, height / 2        # slow framing point (follows the dancer)
        self.k = self.k_prev = None
        self.s = None
        self.t_prev = None
        self.pan = np.zeros(2)                           # swing offset, -1..1 (x, y)
        self.energy = 0.0
        self.down_hist = deque()                         # (t, max downward speed) for impact
        self.impact_t = -1e9
        self.signals = {}
        self.last_signal = 0.0
        self.raw = None                                  # (hip, torso) of the previous raw frame
        self.quiet_until = -1e9

    def _pulse(self, t):
        a, r = self.cfg["impact_attack_s"], self.cfg["impact_release_s"]
        age = t - self.impact_t
        if age < 0 or age > a + r:
            return 0.0
        if age < a:
            return math.sin(age / a * math.pi / 2)
        return (1 + math.cos(math.pi * (age - a) / r)) / 2

    def update(self, t, kpts, label=None, conf=None):
        c = self.cfg
        dt = 1 / 30 if self.t_prev is None else min(0.2, max(1e-3, t - self.t_prev))
        self.t_prev = t
        tilt_target, events = 0.0, []
        if kpts is not None and np.isfinite(kpts).all():
            kp = np.asarray(kpts, np.float32)
            ok = np.ones(17, bool) if conf is None else np.asarray(conf) >= c["min_conf"]
            raw_hip = (kp[L_HIP] + kp[R_HIP]) / 2
            raw_torso = float(np.linalg.norm((kp[L_SH] + kp[R_SH]) / 2 - raw_hip)) or 1.0
            if self.raw is not None:
                jump = float(np.linalg.norm(raw_hip - self.raw[0])) / max(self.raw[1], 1.0)
                ratio = raw_torso / max(self.raw[1], 1.0)
                scale_jump = abs(math.log(ratio)) > math.log(1 + c["cut_scale"])
                # a body-size change alone happens when bending; a cut also moves the hip
                if jump > c["cut_hip_jump"] or (scale_jump and jump > c["cut_scale_hip"]):
                    self.k = self.s = None                    # restart: no velocity across the cut
                    self.down_hist.clear()
                    self.pan[:] = 0
                    self.quiet_until = t + c["cut_hold_s"]
                    self.fx, self.fy = float(raw_hip[0]), float(raw_hip[1] - raw_torso / 2)
                    self.cx, self.cy = self.fx, self.fy
                    events.append("cut")
            self.raw = (raw_hip, raw_torso)
            self.k_prev = self.k
            self.k = kp if self.k is None else self.k + (1 - math.exp(-dt / c["kpt_tau"])) * (kp - self.k)
            k = self.k
            hip = (k[L_HIP] + k[R_HIP]) / 2
            sh = (k[L_SH] + k[R_SH]) / 2
            s_now = float(np.linalg.norm(sh - hip)) or 1.0
            self.s = s_now if self.s is None else _ema(self.s, s_now, dt, 0.5)
            s = self.s
            self.fx = _ema(self.fx, hip[0], dt, c["follow_tau"])
            self.fy = _ema(self.fy, (sh[1] + hip[1]) / 2, dt, c["follow_tau"])

            # tilt: feet to one side of the hip
            leg = ((k[L_ANK, 0] - hip[0]) + (k[R_ANK, 0] - hip[0])) / s
            if not (ok[L_ANK] and ok[R_ANK]):               # feet out of frame: no tilt
                leg = 0.0
            u = max(0.0, min(1.0, (abs(leg) - c["tilt_deadzone"]) / (c["tilt_full"] - c["tilt_deadzone"])))
            tilt_target = math.copysign(u, leg) * c["tilt_max_deg"]

            if self.k_prev is not None and t >= self.quiet_until:
                v = (k - self.k_prev) / dt / s                         # torso lengths per second
                v_hip = (v[L_HIP] + v[R_HIP]) / 2
                # swing: the faster wrist, relative to the hip
                rel = np.stack([(v[j] - v_hip) * float(ok[j]) for j in (L_WR, R_WR)])
                w = rel[int(np.argmax(np.linalg.norm(rel, axis=1)))]
                speed = float(np.linalg.norm(w))
                if speed > c["swing_on"]:
                    push = (speed - c["swing_on"]) / speed * w
                    self.pan += c["swing_gain"] * push * dt * np.array([1.0, c["swing_y_ratio"]])
                    events.append("swing")
                self.pan *= math.exp(-dt / c["swing_return_s"])
                self.pan = np.clip(self.pan, -1, 1)
                # impact: something moved down fast and then stopped
                down = max([v_hip[1]] + [v[j, 1] for j in (L_ANK, R_ANK) if ok[j]])
                self.down_hist.append((t, down))
                while self.down_hist and self.down_hist[0][0] < t - c["impact_window_s"]:
                    self.down_hist.popleft()
                peak = max(d for _, d in self.down_hist)
                if peak > c["impact_speed"] and down < c["impact_stop"] and t - self.impact_t > c["impact_cooldown_s"]:
                    self.impact_t = t
                    self.down_hist.clear()
                    events.append("impact")
                # energy: average body joint speed
                body = [j for j in BODY if ok[j]] or [L_HIP, R_HIP]
                e = float(np.mean(np.linalg.norm(v[body], axis=1)))
                self.energy = _ema(self.energy, e, dt, c["energy_tau"])
            self.signals = {"leg": round(float(leg), 3), "pan_x": round(float(self.pan[0]), 3),
                            "pan_y": round(float(self.pan[1]), 3), "energy": round(self.energy, 2), "events": events}
            self.last_signal = float(leg)
        else:
            self.pan *= math.exp(-dt / c["swing_return_s"])
            self.signals = {"events": []}

        pulse = self._pulse(t)
        u_e = max(0.0, min(1.0, (self.energy - c["energy_low"]) / (c["energy_high"] - c["energy_low"])))
        self.theta = _ema(self.theta, tilt_target, dt, c["tilt_tau"])
        tz = c["base_zoom"] + c["energy_zoom"] * u_e
        self.z = _ema(self.z, tz, dt, 0.3)
        tcx = self.fx + self.pan[0] * c["swing_max_shift"] * self.W
        tcy = self.fy + self.pan[1] * c["swing_max_shift"] * self.H
        self.cx = _ema(self.cx, tcx, dt, c["move_tau"])
        self.cy = _ema(self.cy, tcy, dt, c["move_tau"])
        # the impact dip bypasses smoothing so it hits on time
        z = max(self.z + c["impact_zoom"] * pulse, self._min_zoom(self.theta))
        cx, cy = self._clamp_center(self.cx, self.cy + c["impact_dip"] * self.H * pulse, z, self.theta)
        self.signals["impact"] = round(pulse, 2)
        return z, self.theta, cx, cy, "motion"
