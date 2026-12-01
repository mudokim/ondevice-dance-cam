"""One-action-at-a-time controller, checked with synthetic poses (720x1280, facing the camera)."""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gesturecam.actions import ActionController  # noqa: E402
from gesturecam.vector import VectorController  # noqa: E402
from gesturecam.camera import Camera  # noqa: E402

W, H = 720, 1280
BASE = {0: (360, 300), 1: (370, 290), 2: (350, 290), 3: (385, 300), 4: (335, 300),
        5: (430, 420), 6: (290, 420), 7: (450, 540), 8: (270, 540), 9: (460, 650), 10: (260, 650),
        11: (400, 660), 12: (320, 660), 13: (405, 860), 14: (315, 860), 15: (410, 1060), 16: (310, 1060)}


def pose(**moved):
    p = {**BASE, **{int(k[1:]): v for k, v in moved.items()}}
    return np.array([p[i] for i in range(17)], float)


STAND = pose()
RIGHT = pose(j7=(538, 440), j9=(450, 470))            # one elbow out, wrist stays at the chest
RIGHT_SMALL = pose(j7=(521, 460), j9=(450, 470))
LEFT = pose(j8=(182, 440), j10=(270, 470))
UP = pose(j7=(450, 300), j9=(450, 200))
OPEN = pose(j7=(540, 430), j8=(180, 430), j9=(660, 430), j10=(60, 430))
HIPS = pose(j7=(540, 490), j8=(180, 490), j9=(430, 640), j10=(290, 640))
TILT_R = pose(j15=(650, 1040))
TILT_L = pose(j16=(70, 1040))
SIT = np.array([STAND[i] + (0, 130) if i < 13 else STAND[i] for i in range(17)], float)
SIT[13], SIT[14] = (480, 900), (240, 900)
X = pose(j7=(440, 520), j8=(280, 520), j9=(300, 430), j10=(420, 430))
# what the pose models report for a real X: both wrists at one point on the midline, high on the chest
X_MERGED = pose(j7=(450, 500), j8=(270, 500), j9=(362, 415), j10=(358, 415))
HANDS_LOWER = pose(j7=(450, 520), j8=(270, 520), j9=(362, 450), j10=(358, 450))
FOLDED = pose(j7=(450, 540), j8=(270, 540), j9=(300, 540), j10=(420, 540))
LOW = pose(j7=(450, 520), j9=(455, 620))


class Runner:
    def __init__(self, kind=ActionController, **cfg):
        self.ctrl = kind(W, H, cfg)
        self.t = 0.0

    def __call__(self, kpts, seconds):
        out = []
        for _ in range(round(seconds * 30)):
            self.t += 1 / 30
            out.append(self.ctrl.update(self.t, kpts, np.ones(17) if kpts is not None else None))
        return out


def modes(commands):
    return [c.mode for c in commands]


def switches(commands):
    return sum("SWITCH" in c.events for c in commands)


class OneActionTests(unittest.TestCase):
    def started(self, **cfg):
        run = Runner(**cfg)
        run(STAND, 1.0)
        return run

    def test_standing_is_idle(self):
        out = Runner()(STAND, 3.0)[15:]                          # the first moment confirms the person
        self.assertEqual(set(modes(out)), {"IDLE"})
        self.assertTrue(all(c.zoom == 1 and c.pan_x == 0 and c.roll_deg == 0 for c in out))

    def test_each_motion_gets_its_own_state(self):
        for kpts, name in ((RIGHT, "ARM_R"), (LEFT, "ARM_L"), (UP, "ARM_UP"), (OPEN, "OPEN"),
                           (TILT_R, "TILT"), (SIT, "SIT")):
            with self.subTest(name):
                out = self.started()(kpts, 1.0)
                self.assertEqual(out[-1].mode, name)
                self.assertEqual(set(modes(out)) - {"IDLE"}, {name})

    def test_elbow_vector_is_proportional_and_directed(self):
        small = self.started()(RIGHT_SMALL, 1.0)[-1]
        big = self.started()(RIGHT, 1.0)[-1]
        left = self.started()(LEFT, 1.0)[-1]
        self.assertGreater(big.pan_x, small.pan_x + 0.01)
        self.assertGreater(small.pan_x, 0)
        self.assertLess(left.pan_x, 0)
        flipped = self.started(arm_pan_sign=-1)(RIGHT, 1.0)[-1]
        self.assertAlmostEqual(flipped.pan_x, -big.pan_x, places=5)

    def test_hands_on_hips_does_nothing(self):
        self.assertEqual(set(modes(self.started()(HIPS, 1.5))), {"IDLE"})

    def test_only_one_effect_when_leg_and_arm_move_together(self):
        both = pose(j7=(538, 440), j9=(450, 470), j15=(650, 1040))
        for c in self.started()(both, 1.5):
            if c.mode != "TILT":
                self.assertAlmostEqual(c.roll_deg, 0, delta=0.01)
            else:
                self.assertEqual((c.pan_x, c.pan_y), (0, 0))

    def test_next_action_waits_for_neutral(self):
        run = self.started()
        run(RIGHT, 1.0)
        seq = modes(run(LEFT, 1.2))
        first_left = seq.index("ARM_L")
        self.assertIn("IDLE", seq[:first_left])
        self.assertGreaterEqual(seq[:first_left].count("IDLE"), 6)

    def test_tilt_direction_follows_the_leg(self):
        self.assertGreater(self.started()(TILT_R, 1.0)[-1].roll_deg, 3)
        self.assertLess(self.started()(TILT_L, 1.0)[-1].roll_deg, -3)

    def test_short_flicker_is_ignored(self):
        run = self.started()
        out = run(RIGHT, 0.1) + run(STAND, 1.0)
        self.assertEqual(set(modes(out)), {"IDLE"})

    def test_walking_closer_is_not_a_sit(self):
        run = self.started()
        near = (STAND - (360, 660)) * 1.2 + (360, 660)
        self.assertNotIn("SIT", modes(run(near, 2.0) + run(STAND, 2.0)))

    def test_baseline_follows_down_again(self):
        run = self.started()
        tall = STAND.copy()
        tall[[15, 16], 1] += 50
        run(tall, 8.0)
        out = run(STAND, 14.0)
        self.assertEqual(out[-1].mode, "IDLE")

    def test_slam(self):
        run = self.started()
        run(UP, 0.6)
        out = run(LOW, 0.8)
        self.assertEqual(sum("SLAM" in c.events for c in out), 1)
        self.assertEqual(out[-1].mode, "IDLE")

    def test_lowering_the_arm_slowly_is_not_a_slam(self):
        run = self.started()
        out = run(UP, 0.6)
        for a in np.linspace(0, 1, 30):
            out += run(UP + a * (LOW - UP), 1 / 30)
        self.assertEqual(sum("SLAM" in c.events for c in out), 0)


class SwitchTests(unittest.TestCase):
    def started(self):
        run = Runner()
        run(STAND, 1.0)
        return run

    def test_held_x_switches_exactly_once(self):
        run = self.started()
        out = run(X, 4.0)
        self.assertEqual(switches(out), 1)
        first = next(i for i, c in enumerate(out) if "SWITCH" in c.events)
        self.assertGreaterEqual(first, 14)                      # held for about 0.5 s
        self.assertTrue(out[first].cut)
        self.assertTrue(all(c.pan_x == 0 and c.roll_deg == 0 for c in out))

    def test_release_then_x_again(self):
        run = self.started()
        out = run(X, 1.0) + run(STAND, 1.5) + run(X, 1.0)
        self.assertEqual(switches(out), 2)

    def test_short_x_and_folded_arms_do_not_switch(self):
        run = self.started()
        self.assertEqual(switches(run(X, 0.3) + run(STAND, 1.0)), 0)
        self.assertEqual(switches(self.started()(FOLDED, 3.0)), 0)

    def test_x_as_the_model_sees_it_switches_once(self):
        self.assertEqual(switches(self.started()(X_MERGED, 3.0)), 1)

    def test_hands_together_lower_on_the_chest_do_not_switch(self):
        self.assertEqual(switches(self.started()(HANDS_LOWER, 3.0)), 0)

    def test_x_with_back_turned(self):
        mirrored = X.copy()
        mirrored[:, 0] = W - mirrored[:, 0]
        self.assertEqual(switches(self.started()(mirrored, 1.5)), 1)

    def test_lost_pose_does_not_repeat_the_switch(self):
        run = self.started()
        self.assertEqual(switches(run(X, 0.6) + run(None, 0.2) + run(X, 1.0)), 1)
        self.assertEqual(switches(run(None, 1.0)), 0)


ELBOW_ONLY = pose(j7=(538, 450), j9=(450, 480))
SIDE_FULL = pose(j7=(545, 430), j9=(665, 430))
SIDE_HALF = pose(j7=(515, 515), j9=(590, 560))


class VectorTests(unittest.TestCase):
    def held(self, kpts, seconds=1.5, **cfg):
        run = Runner(VectorController, **cfg)
        run(STAND, 1.5)
        return run(kpts, seconds)

    def test_standing_does_not_move(self):
        run = Runner(VectorController)
        out = run(STAND, 3.0)[15:]
        self.assertEqual(set(modes(out)), {"IDLE"})
        self.assertTrue(all(abs(c.zoom - 1) < 1e-6 and abs(c.pan_x) < 1e-6 and abs(c.roll_deg) < 1e-6 for c in out))

    def test_elbow_and_full_side_raise_pan_the_same_way(self):
        elbow, full = self.held(ELBOW_ONLY)[-1], self.held(SIDE_FULL)[-1]
        self.assertGreater(elbow.pan_x, 0.02)
        self.assertGreater(full.pan_x, 0.02)
        self.assertLess(full.channels["up"], 0.1)                # a side raise is not "up"
        self.assertLess(self.held(LEFT)[-1].pan_x, -0.02)

    def test_amount_grows_with_the_arm(self):
        values = [self.held(p)[-1].channels["x"] for p in (SIDE_HALF, SIDE_FULL)]
        self.assertGreater(values[1], values[0] + 0.1)
        self.assertGreater(values[0], 0)

    def test_up_spread_leg_sit(self):
        self.assertGreater(self.held(UP)[-1].channels["up"], 0.8)
        both = self.held(OPEN)[-1]
        self.assertGreater(both.channels["zoom"], 0.8)
        self.assertAlmostEqual(both.pan_x, 0, places=3)
        self.assertGreater(self.held(TILT_R)[-1].roll_deg, 3)
        self.assertLess(self.held(TILT_L)[-1].roll_deg, -3)
        self.assertGreater(self.held(SIT)[-1].channels["sit"], 0.7)

    def test_x_still_switches_once_and_stops_the_camera(self):
        out = self.held(X, 4.0)
        self.assertEqual(switches(out), 1)
        self.assertAlmostEqual(out[-1].pan_x, 0, places=3)

    def test_returns_to_neutral(self):
        run = Runner(VectorController)
        run(SIDE_FULL, 1.0)
        last = run(STAND, 2.0)[-1]
        self.assertEqual(last.mode, "IDLE")
        self.assertLess(abs(last.zoom - 1), 0.01)

    def test_output_never_shows_outside_the_source(self):
        random.seed(1)
        run = Runner(VectorController)
        cam = Camera(W, H, run.ctrl.cfg)
        corners = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], float).T
        for _ in range(120):
            for c in run(random.choice([STAND, SIDE_FULL, LEFT, UP, OPEN, TILT_R, SIT, X]), random.uniform(0.1, 0.9)):
                matrix, _ = cam.update(run.t, c)
                src = np.linalg.inv(np.vstack([matrix, [0, 0, 1]])) @ corners
                self.assertGreaterEqual(src[:2].min(), -1e-6)
                self.assertLessEqual(src[0].max(), W + 1e-6)
                self.assertLessEqual(src[1].max(), H + 1e-6)


class PersonFilterTests(unittest.TestCase):
    def feed(self, ctrl, kpts, conf, seconds, t=0.0):
        out = []
        for i in range(round(seconds * 30)):
            out.append(ctrl.update(t + (i + 1) / 30, kpts, conf))
        return out

    def test_weak_detection_in_an_empty_scene_never_moves_the_camera(self):
        junk = np.full(17, 0.05)
        junk[[5, 6, 11, 12, 7, 9]] = 0.45                       # like a coat on a chair
        for kind in (ActionController, VectorController):
            out = self.feed(kind(W, H), SIDE_FULL, junk, 3.0)
            self.assertEqual(set(modes(out)), {"NO POSE"})
            self.assertTrue(all(c.zoom == 1 and c.pan_x == 0 and c.roll_deg == 0 for c in out))

    def test_a_new_person_is_confirmed_before_the_camera_moves(self):
        out = self.feed(VectorController(W, H), SIDE_FULL, np.ones(17), 1.5)
        self.assertEqual(set(modes(out[:11])), {"NO POSE"})
        self.assertGreater(out[-1].pan_x, 0.02)

    def test_one_frame_glitch_is_ignored(self):
        ctrl = VectorController(W, H)
        out = []
        for i in range(60):
            conf = np.ones(17) if i % 10 == 0 else np.zeros(17)
            out.append(ctrl.update((i + 1) / 30, SIDE_FULL, conf))
        self.assertEqual(set(modes(out)), {"NO POSE"})


class ModelDetectorTests(unittest.TestCase):
    def setUp(self):
        try:
            self.ctrl = VectorController(W, H, {"x_detector": "model"})
        except ImportError as error:
            self.skipTest(f"no runtime for the model: {error}")

    def test_standing_never_switches(self):
        out = [self.ctrl.update((i + 1) / 30, STAND, np.ones(17)) for i in range(90)]
        self.assertEqual(switches(out), 0)

    def test_a_dip_while_the_hands_stay_up_does_not_switch_twice(self):
        class Fake:
            probability = value = 0.0

            def reset(self):
                pass

            def __call__(self, *args):
                return self.value

        self.ctrl.xmodel = fake = Fake()
        clock = [0.0]

        def feed(kpts, probability, frames):
            fake.value = probability
            out = []
            for _ in range(frames):
                clock[0] += 1 / 30
                out.append(self.ctrl.update(clock[0], kpts, np.ones(17)))
            return switches(out)

        self.assertEqual(feed(STAND, 0.0, 30), 0)
        held = feed(X_MERGED, 0.95, 60) + feed(X_MERGED, 0.05, 18) + feed(X_MERGED, 0.95, 60)
        self.assertEqual(held, 1)
        self.assertEqual(feed(STAND, 0.0, 20) + feed(X_MERGED, 0.95, 30), 1)

    def test_unknown_detector_is_rejected(self):
        with self.assertRaises(ValueError):
            ActionController(W, H, {"x_detector": "magic"})


class CameraTests(unittest.TestCase):
    def test_output_never_shows_outside_the_source(self):
        random.seed(0)
        run = Runner()
        cam = Camera(W, H, run.ctrl.cfg)
        corners = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], float).T
        poses = [STAND, RIGHT, LEFT, UP, OPEN, TILT_R, TILT_L, SIT, X, LOW]
        for _ in range(120):
            kpts = random.choice(poses)
            for c in run(kpts, random.uniform(0.1, 0.9)):
                matrix, _ = cam.update(run.t, c)
                src = np.linalg.inv(np.vstack([matrix, [0, 0, 1]])) @ corners
                self.assertGreaterEqual(src[:2].min(), -1e-6)
                self.assertLessEqual(src[0].max(), W + 1e-6)
                self.assertLessEqual(src[1].max(), H + 1e-6)

    def test_preset_rejects_unknown_keys(self):
        with self.assertRaises(ValueError):
            ActionController(W, H, {"clap_close_torso": 0.3})


if __name__ == "__main__":
    unittest.main()
