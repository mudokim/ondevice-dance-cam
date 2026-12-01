"""Vector mode: no motion names. The camera follows how far the joints are from the standing pose.

Positions are measured from the hip centre in torso lengths, in screen coordinates.
  arms move to one side (elbow or whole arm)  -> pan that way, as far as the arm went
  arms rise above the shoulders               -> pan up
  both arms move apart                        -> zoom in
  feet move to one side of the hips           -> roll
  hips drop toward the feet                   -> zoom toward the bottom
When several are present the strongest takes most of the weight (no stacked effects).
Arms crossed in an X and held is the only discrete command (camera switch).

The standing pose starts from typical values and adapts while the dancer stands still.
R restarts it.
"""
import math

import numpy as np

from .actions import LA, LE, LH, LS, LW, RA, RE, RH, RS, RW, ActionController, _clip01, _ema

# standing pose relative to the hip centre (torso lengths); x is for the side on screen right
PRIOR = {"elbow": (0.41, -0.48), "wrist": (0.42, -0.02), "ankle": (0.24, 1.38)}
BARS = ("x", "up", "zoom", "tilt", "sit")


class VectorController(ActionController):
    point_mode = "vector-continuous"

    def recalibrate(self):
        """Forget the learned standing pose."""
        self.base = {(part, side): np.array((side * x, y)) for part, (x, y) in PRIOR.items() for side in (-1, 1)}

    def reset(self):
        super().reset()
        if not hasattr(self, "base"):         # kept when the person is briefly lost
            self.recalibrate()
        self.out = dict.fromkeys(BARS, 0.0)
        self.previous = None
        self.head_limit = None

    def _joints(self, k, conf, dt):
        """Hip-relative joints grouped by screen side (+1 right, -1 left)."""
        hip = (k[LH] + k[RH]) / 2
        left_is_screen_right = k[LS, 0] >= k[RS, 0]
        sides = ((LS, LE, LW, LA), (RS, RE, RW, RA))
        if not left_is_screen_right:
            sides = sides[::-1]
        found = {}
        for side, ids in zip((1, -1), sides):
            for part, j in zip(("shoulder", "elbow", "wrist", "ankle"), ids):
                limit = self.cfg["leg_min_conf"] if part == "ankle" else self.cfg["arm_min_conf"]
                if conf[j] >= limit:
                    found[part, side] = (k[j] - hip) / self.scale
        return found

    def _learn_standing(self, joints, dt):
        c = self.cfg
        if any((p, s) not in joints for p in ("shoulder", "elbow", "wrist", "ankle") for s in (-1, 1)):
            self.previous = None
            return
        now = np.array([joints[p, s] for p in ("elbow", "wrist", "ankle") for s in (-1, 1)])
        still = self.previous is not None and np.abs(now - self.previous).max() / dt < c["vec_still_speed"]
        self.previous = now
        hanging = all(joints["wrist", s][1] > -0.25 and joints["elbow", s][1] > joints["shoulder", s][1] + 0.3
                      and abs(joints["wrist", s][0]) < 0.75 and joints["ankle", s][1] > 1.0 for s in (-1, 1))
        feet = abs(joints["ankle", 1][0] + joints["ankle", -1][0]) < 0.35
        if not (still and hanging and feet):
            return
        for (part, side), value in self.base.items():
            prior = np.array((side * PRIOR[part][0], PRIOR[part][1]))
            learned = _ema(value, joints[part, side], dt, c["vec_baseline_tau"])
            self.base[part, side] = np.clip(learned, prior - 0.25, prior + 0.25)

    def _targets(self, joints, m):
        c = self.cfg

        def ramp(value, key):
            low, high = c[key + "_dz"], c[key + "_full"]
            return _clip01((value - low) / (high - low))

        side_move, outward, ups = 0.0, {}, []
        for side in (1, -1):
            moves, heights = [], []
            for part, weight in (("elbow", 1.0), ("wrist", 0.55)):    # the wrist travels about twice as far
                if (part, side) not in joints:
                    continue
                moves.append(float(joints[part, side][0] - self.base[part, side][0]) * side * weight)
                if ("shoulder", side) in joints:
                    heights.append(float(joints["shoulder", side][1] - joints[part, side][1]) * weight)
            if not moves:
                continue
            outward[side] = max(moves, key=abs)
            side_move += outward[side] * side
            ups.append(max(heights + [0.0]))
        x = math.copysign(ramp(abs(side_move), "vec"), side_move)
        up = ramp(max(ups, default=0.0), "vec")
        spread = ramp(max(0.0, min(outward.values())), "vec") if len(outward) == 2 else 0.0
        tilt = 0.0
        if m["leg"] is not None:
            leg = m["leg"] - float(self.base["ankle", 1][0] + self.base["ankle", -1][0])
            tilt = math.copysign(ramp(abs(leg), "vec_tilt"), leg)
        sit = ramp(m["drop"], "vec_sit")

        # soft winner-take-all between the four kinds of movement
        strength = {"move": min(1.0, math.hypot(x, up)), "zoom": spread, "tilt": abs(tilt), "sit": sit}
        powered = {key: value ** c["vec_focus"] for key, value in strength.items()}
        total = sum(powered.values()) or 1.0
        w = {key: value / total for key, value in powered.items()}
        return {"x": x * w["move"], "up": up * w["move"], "zoom": spread * w["zoom"],
                "tilt": tilt * w["tilt"], "sit": sit * w["sit"]}

    def _decide(self, t, m, dt, conf):
        c = self.cfg
        blocking, fired = self._x_switch(t, m["x"])
        joints = self._joints(self.k, conf, dt)
        if blocking:
            self.previous = None
            target = dict.fromkeys(BARS, 0.0)
        else:
            self._learn_standing(joints, dt)
            target = self._targets(joints, m)
        for key in BARS:
            self.out[key] = 0.0 if fired else _ema(self.out[key], target[key], dt, c["vec_tau"])
        o = self.out
        if blocking:
            mode = "SWITCH" if t - self.last_switch < c["x_label_s"] else "X_HOLD" if not self.x_latched else "IDLE"
        else:
            mode = "VECTOR" if max(abs(v) for v in o.values()) > 0.05 else "IDLE"

        th = math.radians(c["vec_tilt_deg"])
        roll_zoom = math.cos(th) + max(self.H / self.W, self.W / self.H) * math.sin(th)
        move = min(1.0, math.hypot(o["x"], o["up"]))
        zoom = max(1.0 + (c["vec_zoom"] - 1.0) * min(1.0, move / 0.5),
                   1.0 + (c["vec_open_zoom"] - 1.0) * o["zoom"],
                   1.0 + (c["vec_zoom"] - 1.0) * o["sit"])
        if c["vec_keep_head"] and conf[0] >= c["arm_min_conf"]:
            # the crop is anchored at the bottom, so the head limits how far we can zoom
            head_top = float(self.k[0, 1]) - 0.45 * self.scale
            limit = self.H / max(1.0, self.H - max(0.0, head_top))
            self.head_limit = limit if self.head_limit is None else _ema(self.head_limit, limit, dt, 0.25)
            zoom = min(zoom, max(1.0, self.head_limit + (c["vec_zoom"] - 1.0) * o["up"] * 2))
        zoom = max(zoom, 1.0 + (roll_zoom - 1.0) * min(1.0, abs(o["tilt"]) / 0.5))
        cmd = self._command(mode, zoom=zoom, motion="point")
        cmd.pan_x = float(c["arm_pan_sign"] * o["x"] * (0.5 - 0.5 / zoom))
        # neutral keeps the bottom edge (feet); raising the arms moves the crop toward the top
        cmd.anchor_y = float((1.0 - 0.5 / zoom) - o["up"] * (1.0 - 1.0 / zoom))
        cmd.roll_deg = float(o["tilt"] * c["vec_tilt_deg"])
        cmd.squat, cmd.amount = o["sit"], max(abs(v) for v in o.values())
        cmd.channels = {key: round(float(value), 3) for key, value in o.items()}
        cmd.events, cmd.cut = (["SWITCH"] if fired else []), fired
        return cmd
