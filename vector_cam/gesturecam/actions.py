"""One action at a time: classify the body motion first, then move the camera by its vector.

  state       body motion                      screen (only this one)
  ----------  -------------------------------  ----------------------------------------
  TILT        leg stretched to one side        roll, proportional to how far
  SIT         hips drop toward the feet        pan down, proportional
  ARM LEFT    one elbow out to the side        pan to that side, proportional
  ARM RIGHT
  ARM UP      elbow above the shoulder         pan up, proportional
  OPEN        both arms spread                 zoom in, proportional
  SLAM        raised wrist moving down fast    short punch (fixed length)
  SWITCH      arms crossed in an X, held       cut to the other camera

LEFT / RIGHT are screen directions. A state starts only after the motion is seen for
`enter_s`, lasts at least `min_hold_s`, and the next one waits `rest_s` so the camera
returns to neutral first. Distances are in torso lengths (shoulder centre - hip centre).
"""
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

from .command import Command

LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA = range(5, 17)

DEFAULTS = {
    # arbitration
    "enter_s": 0.15, "min_hold_s": 0.5, "release_s": 0.18, "rest_s": 0.30, "open_upgrade_s": 0.35,
    "pose_timeout_s": 0.22, "kpt_tau": 0.04, "amount_tau": 0.08,
    "arm_min_conf": 0.30, "leg_min_conf": 0.35, "x_min_conf": 0.25,
    # enter = value needed to start, exit = value below which it ends, full = 100 %
    "tilt_enter": 0.45, "tilt_exit": 0.28, "tilt_full": 0.85,
    "side_enter": 0.34, "side_exit": 0.26, "side_full": 0.52, "side_max_drop": 0.40,
    "up_enter": 0.25, "up_exit": 0.15, "up_full": 0.48,
    "open_enter": 0.85, "open_exit": 0.60, "open_full": 1.30, "open_max_height": 0.65,
    "sit_enter": 0.18, "sit_enter_bent": 0.10, "sit_exit": 0.08, "sit_full": 0.40, "sit_knee_deg": 25.0,
    "sit_baseline_s": 6.0,
    # slam: wrist was well above the shoulder, then moved down this far, this fast, mostly vertically
    "slam_memory_s": 0.8, "slam_raise": 0.35, "slam_drop": 0.80, "slam_speed": 4.0, "slam_window_s": 0.25,
    "slam_side_ratio": 0.7,       # sideways travel allowed, as a share of the drop
    "slam_len_s": 0.35, "slam_cooldown_s": 1.0, "slam_enabled": True,
    # X switch
    "x_cross": 0.20, "x_block_s": 0.12, "x_hold_s": 0.5, "x_gap_s": 0.12, "x_release_s": 0.3,
    "x_cooldown_s": 1.5, "x_label_s": 0.5,
    # How the pose models really report an X: they do not swap the wrists, they put both near the
    # middle. So also accept elbows apart, forearms pointing in and up, wrists meeting high up.
    "x_merge_gap": -0.13, "x_merge_top": -0.60, "x_merge_bottom": 0.06,
    "x_elbows": 0.40, "x_inward": 0.15, "x_center": 0.50,
    # X detector: "rule" (the geometry above) or "model" (trained CNN, xmodel.py)
    "x_detector": "rule", "x_model": "models/xswitch.dxnn", "x_model_thr": 0.80, "x_model_hold_s": 0.20,
    # After a switch the X counts as still held while both wrists stay together and high, even if
    # the model output dips (it can for about half a second). Lowering or opening the hands
    # releases it (x_release_s).
    "x_model_keep_thr": 0.30, "x_model_keep_gap": 0.50, "x_model_keep_height": 0.30,
    # who counts as a person: stops empty scenes (coats, chairs) from driving the camera
    "person_conf": 0.60, "person_joints": 8, "person_keep_conf": 0.45, "person_keep_joints": 6,
    "person_acquire_s": 0.40,
    # screen
    "action_zoom": 1.18, "open_zoom": 1.22, "slam_zoom": 1.18, "tilt_max_deg": 8.0, "roll_tau": 0.10,
    "arm_pan_sign": 1,          # 1: camera moves toward the arm, -1: opposite
    # vector mode (vector.py): deadzone / full scale of the distance from the standing pose
    "vec_dz": 0.15, "vec_full": 0.4, "vec_tilt_dz": 0.30, "vec_tilt_full": 0.7,
    "vec_sit_dz": 0.12, "vec_sit_full": 0.32, "vec_tau": 0.22, "vec_focus": 4,
    "vec_baseline_tau": 2.0, "vec_still_speed": 0.6,
    "vec_zoom": 1.32, "vec_open_zoom": 1.45, "vec_tilt_deg": 12.0,      # how strong the screen effects are
    "vec_keep_head": True,          # limit the zoom so the head stays in the picture
    # read by the camera
    "base_zoom": 1.0, "zoom_tau": 0.14, "camera_tau": 0.12, "point_zoom_tau": 0.12, "point_camera_tau": 0.10,
}

NAMES = {"TILT": "LEG TILT", "SIT": "SIT", "ARM_L": "ARM LEFT", "ARM_R": "ARM RIGHT", "ARM_UP": "ARM UP",
         "OPEN": "OPEN", "SLAM": "SLAM", "X_HOLD": "X HOLD", "SWITCH": "SWITCH", "IDLE": "IDLE"}


def _ema(cur, target, dt, tau):
    return target if tau <= 0 else cur + (1 - math.exp(-dt / tau)) * (target - cur)


def _clip01(v):
    return min(1.0, max(0.0, v))


class ActionController:
    point_mode = "vector"

    def __init__(self, width, height, config=None, point_mode="hold"):
        self.W, self.H = width, height
        if config is None:
            config = Path(__file__).resolve().parents[1] / "presets/actions.json"
        supplied = config if isinstance(config, dict) else json.loads(Path(config).read_text(encoding="utf-8"))
        unknown = set(supplied) - set(DEFAULTS) - {"_comment"}
        if unknown:
            raise ValueError(f"unknown keys in the action preset: {sorted(unknown)}")
        self.cfg = {**DEFAULTS, **supplied}
        self.virtual_shots = False       # kept for gesture_cam.py compatibility
        self.xmodel = None
        if self.cfg["x_detector"] == "model":
            from .xmodel import XModel
            self.xmodel = XModel(self.cfg["x_model"])
            self.cfg["x_hold_s"] = self.cfg["x_model_hold_s"]     # the window already spans 0.33 s
        elif self.cfg["x_detector"] != "rule":
            raise ValueError("x_detector must be 'rule' or 'model'")
        self.reset()

    def set_point_mode(self, mode):      # old 0/1/2 keys: nothing to change
        pass

    def reset(self):
        self.t_prev = self.last_seen = None
        self.good_since = None           # since when a believable person has been in view
        self.k = None
        if self.xmodel is not None:
            self.xmodel.reset()
        self.scale = None
        self.heights = deque()           # (t, leg height / torso) while not sitting
        self.base_height = None
        self.wrist = [deque(), deque()]
        self.raised_at = [-1e9, -1e9]
        self._end_action(-1e9)
        self.next_allowed = -1e9
        self.last_slam = -1e9
        self.x_since = self.x_seen = self.x_clear_since = None
        self.x_latched = False
        self.last_switch = -1e9
        self.roll = 0.0
        self.signals = {}
        self.last_command = self._command("NO POSE")

    def _end_action(self, t):
        self.state, self.start, self.lost_since = "IDLE", t, None
        self.amount, self.sign = 0.0, 0.0
        self.pending = {}

    # --- measurements -----------------------------------------------------
    def _measure(self, t, k, conf, dt):
        c = self.cfg
        hip, sh = (k[LH] + k[RH]) / 2, (k[LS] + k[RS]) / 2
        s_now = max(5.0, float(np.linalg.norm(sh - hip)))
        self.scale = s_now if self.scale is None else _ema(self.scale, s_now, dt, 0.5)
        s = self.scale
        m = {"arms": [], "leg": None, "drop": 0.0, "knee": None, "x": False, "wrists": []}

        for sho, el, wr in ((LS, LE, LW), (RS, RE, RW)):
            arm = None
            if conf[sho] >= c["arm_min_conf"] and conf[el] >= c["arm_min_conf"]:
                d = (k[el] - k[sho]) / s
                out = float(np.sign(k[sho, 0] - sh[0]))                  # away from the body
                arm = {"ext": float(d[0] * out), "dir": out, "dy": float(d[1]), "wx": None, "wy": None}
                if conf[wr] >= c["arm_min_conf"]:
                    arm["wx"] = float((k[wr, 0] - sh[0]) / s)
                    arm["wy"] = float((k[wr, 1] - sh[1]) / s)
            m["arms"].append(arm)
            m["wrists"].append(tuple((k[wr] - sh) / s) if conf[wr] >= c["arm_min_conf"] else None)

        ankles = min(conf[LA], conf[RA]) >= c["leg_min_conf"]
        if ankles:
            m["leg"] = float(((k[LA, 0] - hip[0]) + (k[RA, 0] - hip[0])) / s)

        # sit: hip height above the feet, compared with the recent standing height
        if ankles and abs(k[LA, 1] - k[RA, 1]) / s < 0.20:
            height = float((k[[LA, RA], 1].mean() - hip[1]) / s)
            bends = []
            for h, kn, an in ((LH, LK, LA), (RH, RK, RA)):
                if conf[kn] >= c["leg_min_conf"]:
                    u, v = k[h] - k[kn], k[an] - k[kn]
                    cos = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8))
                    bends.append(180 - math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
            if len(bends) == 2:
                m["knee"] = min(bends)
            if self.base_height:
                m["drop"] = float((self.base_height - height) / self.base_height)
            # The baseline follows the recent heights in BOTH directions (the dancer may walk
            # closer or farther). Samples taken while sitting are left out.
            if height > 0.3 and m["drop"] < c["sit_exit"] and self.state != "SIT":
                self.heights.append((t, height))
            while len(self.heights) > 1 and self.heights[0][0] < t - c["sit_baseline_s"]:
                self.heights.popleft()
            if len(self.heights) >= 5:
                self.base_height = float(np.median([h for _, h in self.heights]))

        # X: wrists swapped sides, in front of the chest, forearms pointing up (not folded arms)
        if min(conf[[LW, RW, LE, RE]]) >= c["x_min_conf"]:
            facing = 1.0 if k[LS, 0] >= k[RS, 0] else -1.0               # -1: back turned
            gap = facing * (k[RW, 0] - k[LW, 0]) / s                     # > 0: wrists swapped sides
            heights = [(k[w, 1] - sh[1]) / s for w in (LW, RW)]
            upward = all((k[e, 1] - k[w, 1]) / s > 0.08 for e, w in ((LE, LW), (RE, RW)))
            swapped = gap > c["x_cross"] and all(-0.40 < y < 0.60 for y in heights)
            inward = (facing * (k[LE, 0] - k[LW, 0]) / s > c["x_inward"]
                      and facing * (k[RW, 0] - k[RE, 0]) / s > c["x_inward"])
            merged = (gap > c["x_merge_gap"] and inward
                      and all(c["x_merge_top"] < y < c["x_merge_bottom"] for y in heights)
                      and facing * (k[LE, 0] - k[RE, 0]) / s > c["x_elbows"]
                      and abs((k[LW, 0] + k[RW, 0]) / 2 - sh[0]) / s < c["x_center"])
            m["x"] = bool(upward and (swapped or merged))
        return m

    def _candidates(self, m, active):
        """{state: (strength used to rank, amount 0..1, sign)} for motions seen now."""
        c = self.cfg
        found = {}

        def add(name, value, key, sign=1.0, enter=None):
            enter = c[key + "_enter"] if enter is None else enter
            exit_, full = c[key + "_exit"], c[key + "_full"]
            if value > (exit_ if name == active else enter):
                strength = (value - enter) / (full - enter)
                if name not in found or strength > found[name][0]:
                    found[name] = (strength, _clip01((value - exit_) / (full - exit_)), sign)

        if m["leg"] is not None:
            add("TILT", abs(m["leg"]), "tilt", math.copysign(1.0, m["leg"]))
        bent = m["knee"] is not None and m["knee"] >= c["sit_knee_deg"]
        add("SIT", m["drop"], "sit", enter=c["sit_enter_bent"] if bent else c["sit_enter"])

        arms = m["arms"]
        sides, ups = [], []
        for arm in arms:
            if arm is None:
                continue
            up_value = -arm["dy"]
            up_limit = c["up_exit"] if active == "ARM_UP" else c["up_enter"]
            if up_value > up_limit and up_value >= 0.8 * abs(arm["ext"]):
                ups.append(up_value)
            elif arm["dy"] < c["side_max_drop"]:
                sides.append(arm)

        spread = False
        if all(a is not None and a["wx"] is not None for a in arms):
            limit = c["open_exit"] if active == "OPEN" else c["open_enter"]
            if (arms[0]["wx"] * arms[1]["wx"] < 0
                    and min(abs(a["wx"]) for a in arms) > limit
                    and all(abs(a["wy"]) < c["open_max_height"] for a in arms)):
                spread = True
                add("OPEN", float(np.mean([abs(a["wx"]) for a in arms])), "open")
        if ups and not spread:
            add("ARM_UP", max(ups), "up")
        if not spread:
            by_dir = {}
            for a in sides:
                name = "ARM_R" if a["dir"] > 0 else "ARM_L"
                limit = c["side_exit"] if active == name else c["side_enter"]
                if a["ext"] > limit:
                    by_dir[name] = a
            if len(by_dir) == 1:                       # both elbows out = no single direction
                name, a = next(iter(by_dir.items()))
                add(name, a["ext"], "side", a["dir"])
        return found

    def _slam(self, t, m):
        c = self.cfg
        hit = False
        for i, wrist in enumerate(m["wrists"]):
            history = self.wrist[i]
            if wrist is None:
                history.clear()
                continue
            x, y = float(wrist[0]), float(wrist[1])
            history.append((t, y, x))
            while history and history[0][0] < t - c["slam_window_s"]:
                history.popleft()
            if y < -c["slam_raise"]:
                self.raised_at[i] = t
            top_t, top_y, top_x = min(history, key=lambda p: p[1])
            drop = y - top_y
            if (t - self.raised_at[i] <= c["slam_memory_s"] and drop > c["slam_drop"] and y > 0.3
                    and drop / max(t - top_t, 1 / 60) > c["slam_speed"] and abs(x - top_x) < c["slam_side_ratio"] * drop
                    and t - self.last_slam > c["slam_cooldown_s"]):
                hit = True
                self.raised_at[i] = -1e9
                history.clear()
        if hit:
            self.last_slam = t
        return hit

    def _x_switch(self, t, crossed):
        """Returns (blocking, fired)."""
        c = self.cfg
        if crossed:
            self.x_seen, self.x_clear_since = t, None
            if self.x_since is None:
                self.x_since = t
        else:
            if self.x_seen is None or t - self.x_seen > c["x_gap_s"]:
                self.x_since = None
            if self.x_clear_since is None:
                self.x_clear_since = t
            if t - self.x_clear_since >= c["x_release_s"]:
                self.x_latched = False
        fired = False
        if (crossed and not self.x_latched and t - self.x_since >= c["x_hold_s"] - 1e-6
                and t - self.last_switch >= c["x_cooldown_s"]):
            fired, self.x_latched, self.last_switch = True, True, t
        blocking = (self.x_latched or t - self.last_switch < c["x_label_s"]
                    or (self.x_since is not None and t - self.x_since >= c["x_block_s"]))
        return blocking, fired

    # --- arbitration ------------------------------------------------------
    def _arbitrate(self, t, m):
        c = self.cfg
        if self.state == "SLAM":
            if t - self.start < c["slam_len_s"]:
                return
            self._end_action(t)
            self.next_allowed = t + c["rest_s"]
        if self.state != "IDLE":
            found = self._candidates(m, self.state)
            if self.state in ("ARM_L", "ARM_R") and "OPEN" in found and t - self.start < c["open_upgrade_s"]:
                self.state = "OPEN"              # the second arm arrived a moment later
            if self.state in found:
                _, self.target, self.sign = found[self.state]
                self.lost_since = None
            else:
                self.lost_since = t if self.lost_since is None else self.lost_since
                if t - self.start >= c["min_hold_s"] and t - self.lost_since >= c["release_s"] - 1e-6:
                    self._end_action(t)
                    self.next_allowed = t + c["rest_s"]
            return
        found = self._candidates(m, None)
        self.pending = {name: self.pending.get(name, t) for name in found}
        if t < self.next_allowed:
            return
        ready = [n for n in found if t - self.pending[n] >= c["enter_s"] - 1e-6]
        if ready:
            name = max(ready, key=lambda n: found[n][0])
            self.state, self.start, self.lost_since = name, t, None
            _, self.target, self.sign = found[name]
            self.amount = 0.0
            self.pending = {}

    # --- output -----------------------------------------------------------
    def _command(self, state, **extra):
        cmd = Command(1.0, label=NAMES.get(state, state), mode=state, motion="normal")
        cmd.roll_deg, cmd.cut, cmd.shot, cmd.squat, cmd.amount = 0.0, False, 0, 0.0, 0.0
        for key, value in extra.items():
            setattr(cmd, key, value)
        return cmd

    def _screen(self, t, state, dt):
        c = self.cfg
        cmd = self._command(state)
        # Zoom toward the bottom edge so the feet stay in the picture (the camera clamps the crop
        # inside the frame). ARM UP is the exception: it moves up on purpose.
        cmd.anchor_y = 0.5 if state == "ARM_UP" else 1.0
        u = self.amount

        def pan(zoom):                           # the most the crop can move at this zoom
            return 0.5 - 0.5 / zoom

        roll_target = 0.0
        if state in ("ARM_L", "ARM_R"):
            cmd.zoom, cmd.motion = c["action_zoom"], "point"
            screen_dir = self.sign * c["arm_pan_sign"]
            cmd.pan_x = float(screen_dir * u * pan(cmd.zoom))
            cmd.direction = "LEFT" if state == "ARM_L" else "RIGHT"
        elif state == "ARM_UP":
            cmd.zoom, cmd.motion, cmd.direction = c["action_zoom"], "point", "UP"
            cmd.pan_y = float(-u * pan(cmd.zoom))
        elif state == "SIT":                      # deeper sit = moves further down
            cmd.zoom, cmd.motion, cmd.direction = 1.0 + (c["action_zoom"] - 1.0) * (0.3 + 0.7 * u), "point", "DOWN"
            cmd.squat = u
        elif state == "OPEN":
            cmd.zoom, cmd.motion = 1.0 + (c["open_zoom"] - 1.0) * (0.3 + 0.7 * u), "point"
        elif state == "SLAM":
            age = t - self.start
            attack = 0.06
            u = math.sin(min(age, attack) / attack * math.pi / 2)
            if age > attack:
                u = (1 + math.cos(math.pi * _clip01((age - attack) / (c["slam_len_s"] - attack)))) / 2
            cmd.zoom, cmd.motion = 1.0 + (c["slam_zoom"] - 1.0) * u, "impact"
        elif state == "TILT":
            th = math.radians(c["tilt_max_deg"])
            cmd.zoom, cmd.motion = math.cos(th) + max(self.H / self.W, self.W / self.H) * math.sin(th), "point"
            roll_target = self.sign * u * c["tilt_max_deg"]
        self.roll = 0.0 if state in ("SLAM", "SWITCH", "X_HOLD") else _ema(self.roll, roll_target, dt, c["roll_tau"])
        cmd.roll_deg = float(self.roll)
        cmd.amount = float(u)
        return cmd

    def _hands_still_up(self, k, conf):
        if self.scale is None or min(conf[LW], conf[RW]) < self.cfg["x_min_conf"]:
            return False
        sh = (k[LS] + k[RS]) / 2
        together = np.linalg.norm(k[LW] - k[RW]) / self.scale < self.cfg["x_model_keep_gap"]
        return bool(together and max(k[LW, 1], k[RW, 1]) - sh[1] < self.cfg["x_model_keep_height"] * self.scale)

    def _decide(self, t, m, dt, conf):
        """Turn this frame's measurements into a camera command (replaced in vector mode)."""
        c = self.cfg
        blocking, fired = self._x_switch(t, m["x"])
        slammed = self._slam(t, m) and c["slam_enabled"]
        events = []
        self.target = getattr(self, "target", 0.0)
        if blocking:
            if self.state != "IDLE":
                self._end_action(t)
            self.pending = {}
            self.next_allowed = t + c["rest_s"]
            shown = "SWITCH" if t - self.last_switch < c["x_label_s"] else "X_HOLD" if not self.x_latched else "IDLE"
            if fired:
                events.append("SWITCH")
        else:
            if slammed:
                self._end_action(t)
                self.state = "SLAM"
                events.append("SLAM")
            else:
                before = self.state
                self._arbitrate(t, m)
                if self.state != before and self.state != "IDLE":
                    events.append(self.state)
            shown = self.state
        if self.state != "IDLE":
            self.amount = _ema(self.amount, self.target, dt, c["amount_tau"])
        else:
            self.amount = 0.0
        cmd = self._screen(t, shown, dt)
        cmd.events, cmd.cut = events, fired
        return cmd

    def update(self, t, keypoints, confidence=None):
        c = self.cfg
        dt = 1 / 30 if self.t_prev is None else max(0.001, min(0.2, t - self.t_prev))
        self.t_prev = t
        raw = None if keypoints is None else np.asarray(keypoints, float)
        conf = np.ones(17) if confidence is None else np.asarray(confidence, float)
        root = (raw is not None and raw.shape == (17, 2) and np.isfinite(raw[[LS, RS, LH, RH]]).all()
                and min(conf[[LS, RS, LH, RH]]) >= 0.3)
        tracked = self.last_seen is not None and t - self.last_seen <= c["pose_timeout_s"]
        if root:
            key = "person_keep_" if tracked else "person_"
            root = (float(np.mean(conf[[LS, RS, LH, RH]])) >= c[key + "conf"]
                    and int((conf >= 0.5).sum()) >= c[key + "joints"])
        if root and not tracked:
            # a new person has to stay believable for a moment before the camera reacts
            self.good_since = t if self.good_since is None else self.good_since
            if t - self.good_since < c["person_acquire_s"] - 1e-6:
                self.last_command = self._command("NO POSE")
                return self.last_command
        if not root:
            if self.last_seen is None or t - self.last_seen > c["pose_timeout_s"]:
                last_switch, latched = self.last_switch, self.x_latched
                self.reset()
                self.t_prev, self.last_switch, self.x_latched = t, last_switch, latched
                return self.last_command
            held = self.last_command
            return self._command(held.mode, zoom=held.zoom, pan_x=held.pan_x, pan_y=held.pan_y, label=held.label,
                                 motion=held.motion, direction=held.direction, roll_deg=held.roll_deg)
        reacquired = self.last_seen is None or t - self.last_seen > c["pose_timeout_s"]
        self.last_seen = t
        finite = np.isfinite(raw).all(1)
        if reacquired or self.k is None:
            self.k = np.where(finite[:, None], raw, 0.0)
        else:
            self.k[finite] = _ema(self.k[finite], raw[finite], dt, c["kpt_tau"])
        conf = np.where(finite, conf, 0.0)
        m = self._measure(t, self.k, conf, dt)
        if self.xmodel is not None:      # the model sees the unsmoothed joints, as in training
            p = self.xmodel(t, raw, conf)
            held = self.x_latched and (p > c["x_model_keep_thr"] or self._hands_still_up(self.k, conf))
            m["x"] = p > c["x_model_thr"] or held

        cmd = self._decide(t, m, dt, conf)
        self.signals = {"leg": None if m["leg"] is None else round(m["leg"], 3), "drop": round(m["drop"], 3),
                        "knee": None if m["knee"] is None else round(m["knee"], 1), "x": m["x"],
                        "x_prob": None if self.xmodel is None else round(self.xmodel.probability, 3),
                        "elbow": [None if a is None else [round(a["ext"], 2), round(a["dy"], 2)] for a in m["arms"]]}
        self.last_command = cmd
        return cmd
