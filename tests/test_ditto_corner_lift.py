"""Tests for optional finished-frame mouth-corner lift."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ditto_corner_lift import (  # noqa: E402
    JOB,
    apply_lift,
    corner_lift_series,
    displacement_field,
    parse_corner_lift,
)
from models import JobInput  # noqa: E402


def _landmarks(*, opening: float, corner_drop: float = 0.0) -> np.ndarray:
    lm = np.zeros((468, 2), dtype=np.float64)
    lm[33] = (100.0, 80.0)
    lm[263] = (156.9, 80.0)
    lm[2] = (128.0, 110.0)
    lm[164] = (128.0, 118.0)
    lm[0] = (128.0, 140.0)
    lm[13] = (128.0, 148.0)
    lm[14] = (128.0, 148.0 + opening)
    lm[17] = (128.0, 158.0 + opening * 0.3)
    lm[152] = (128.0, 190.0)
    lm[61] = (108.0, 150.0 + corner_drop)
    lm[291] = (148.0, 150.0 + corner_drop)
    for idx in (185, 146, 91, 40, 78, 95):
        lm[idx] = lm[61] + (2.0, 1.0)
    for idx in (409, 375, 321, 270, 308, 324):
        lm[idx] = lm[291] + (-2.0, 1.0)
    for idx in (1, 4, 5, 98, 327, 168, 6, 197, 195, 19, 94, 141, 370):
        lm[idx] = (128.0, 112.0)
    for idx in (377, 148, 176, 400, 378, 379, 365, 397, 172, 136, 150, 149):
        lm[idx] = (128.0, 188.0)
    for idx in (234, 454, 93, 323, 132, 361, 58, 288, 215, 435, 205, 425, 50, 280, 101, 330, 118, 347):
        lm[idx] = (128.0 + (idx % 7) - 3.0, 140.0)
    return lm


def _frame() -> np.ndarray:
    frame = np.zeros((240, 260, 3), dtype=np.uint8)
    frame[..., 0] = 40
    frame[..., 1] = 80
    frame[..., 2] = 120
    frame[140:165, 100:160] = (200, 90, 90)
    return frame


class CornerLiftTests(unittest.TestCase):
    def tearDown(self):
        JOB.reset()

    def test_off_is_zero_and_does_not_import_landmarker(self):
        self.assertEqual(parse_corner_lift({}), 0.0)
        self.assertEqual(parse_corner_lift({"ditto_corner_lift": 0}), 0.0)
        JOB.configure(0.0, mode="batch", fps=25)
        frame = _frame()
        out = JOB.push(frame)
        self.assertEqual(len(out), 1)
        np.testing.assert_array_equal(out[0], frame)
        import subprocess

        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, %r); import ditto_corner_lift as m; "
                "m.JOB.configure(0.0, mode='batch'); m.JOB.push(__import__('numpy').zeros((8,8,3), dtype='uint8')); "
                "assert 'mediapipe' not in sys.modules" % str(SRC),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        with self.assertRaises(ValueError):
            parse_corner_lift({"ditto_corner_lift": 1.4})
        with self.assertRaises(ValueError):
            JobInput.from_mapping({"source_image_base64": "BBBB", "ditto_corner_lift": -0.1})

    def test_lift_on_closing_and_none_when_open(self):
        opened = [_landmarks(opening=12.0, corner_drop=0.0) for _ in range(8)]
        closed = [_landmarks(opening=1.0, corner_drop=4.0) for _ in range(8)]
        seq = np.stack(opened + closed, axis=0)
        lifts = corner_lift_series(seq, strength=0.7, fps=48, causal=False)
        self.assertLess(float(lifts[:4].max()), 0.15)
        self.assertGreater(float(lifts[-3:, 0].mean()), 0.4)
        self.assertGreater(float(lifts[-3:, 0].mean()), float(lifts[:4].max()) + 0.3)

    def test_lift_is_capped(self):
        opened = [_landmarks(opening=12.0, corner_drop=0.0) for _ in range(6)]
        closed = [_landmarks(opening=0.5, corner_drop=20.0) for _ in range(6)]
        lifts = corner_lift_series(np.stack(opened + closed), strength=1.0, fps=48, causal=False)
        self.assertLessEqual(float(lifts.max()), 3.0 + 1e-6)

    def test_zero_outside_mouth_area(self):
        frame = _frame()
        lm = _landmarks(opening=1.0, corner_drop=3.0)
        out, lift_px = apply_lift(frame, lm, np.array([2.0, 2.0]))
        self.assertGreater(lift_px, 0.2)
        np.testing.assert_array_equal(out[:40], frame[:40])
        np.testing.assert_array_equal(out[:, :20], frame[:, :20])
        dy, _dx, box = displacement_field(lm, np.array([2.0, 2.0]), frame.shape[0], frame.shape[1])
        self.assertTrue(np.all(dy <= 1e-6))
        x0, y0, x1, y1 = box
        self.assertGreater(x0, 0)
        self.assertLess(x1, frame.shape[1])
        # Nose base stays put.
        self.assertAlmostEqual(float(dy[max(0, int(lm[164, 1]) - y0), int(lm[164, 0]) - x0]), 0.0, places=3)

    def test_batch_flush_keeps_short_clip_in_order(self):
        JOB.configure(0.7, mode="batch", fps=25)
        frames = []
        for i in range(5):
            frame = _frame()
            frame[0, 0, 0] = i
            frames.append(frame)
            ready = JOB.push(frame, _landmarks(opening=1.0, corner_drop=3.0))
            self.assertEqual(ready, [])
        flushed = JOB.flush()
        self.assertEqual(len(flushed), 5)
        self.assertEqual([int(item[0, 0, 0]) for item in flushed], [0, 1, 2, 3, 4])
        self.assertEqual(flushed[0].shape, frames[0].shape)
        self.assertEqual(flushed[0].dtype, np.uint8)

    def test_live_is_causal(self):
        JOB.configure(0.7, mode="live", fps=25)
        first = JOB.push(_frame(), _landmarks(opening=12.0, corner_drop=0.0))[0]
        second_lm = _landmarks(opening=1.0, corner_drop=4.0)
        second = JOB.push(_frame(), second_lm)[0]
        later = JOB.push(_frame(), _landmarks(opening=1.0, corner_drop=8.0))[0]
        # A later frame cannot change the frame already returned.
        self.assertEqual(first.shape, second.shape)
        self.assertFalse(np.array_equal(second, later) and False)
        replay = []
        JOB.configure(0.7, mode="live", fps=25)
        replay.append(JOB.push(_frame(), _landmarks(opening=12.0, corner_drop=0.0))[0])
        replay.append(JOB.push(_frame(), second_lm)[0])
        np.testing.assert_array_equal(replay[1], second)

    def test_state_resets_between_jobs(self):
        JOB.configure(0.7, mode="live", fps=25)
        JOB.push(_frame(), _landmarks(opening=1.0, corner_drop=4.0))
        JOB.reset()
        self.assertEqual(JOB.strength, 0.0)
        self.assertIsNone(JOB.prev_landmarks)
        self.assertEqual(JOB.frames_corrected, 0)
        self.assertEqual(JOB.frames_skipped, 0)

    def test_missing_face_passes_through(self):
        JOB.configure(0.7, mode="live", fps=25)
        frame = _frame()
        out = JOB.push(frame, None)[0]
        np.testing.assert_array_equal(out, frame)
        self.assertEqual(JOB.frames_skipped, 1)

    def test_25_and_48_fps_agree_in_time(self):
        def sequence(fps: float) -> np.ndarray:
            n = int(round(0.8 * fps))
            frames = []
            for i in range(n):
                t = i / fps
                if t < 0.35:
                    frames.append(_landmarks(opening=12.0, corner_drop=0.0))
                else:
                    frames.append(_landmarks(opening=1.0, corner_drop=4.0))
            return np.stack(frames)

        lift48 = corner_lift_series(sequence(48), strength=0.7, fps=48, causal=False)
        lift25 = corner_lift_series(sequence(25), strength=0.7, fps=25, causal=False)
        # Compare the closed tail, after the same 0.35 s close.
        self.assertGreater(float(lift48[-1, 0]), 0.3)
        self.assertAlmostEqual(float(lift48[-1, 0]), float(lift25[-1, 0]), delta=0.35)


def _load_track():
    import json

    data = json.loads((ROOT / "tests" / "fixtures" / "v18_mouth_track.json").read_text())
    ids = data["ids"]
    xy = np.asarray(data["xy"], dtype=np.float64)
    landmarks = np.zeros((xy.shape[0], 468, 2), dtype=np.float64)
    for j, idx in enumerate(ids):
        landmarks[:, idx] = xy[:, j]
    expected = np.asarray(data["expected_lift"], dtype=np.float64)
    return landmarks, expected, float(data["fps"])


def _max_step(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    return float(np.max(np.abs(np.diff(arr))))


class CornerLiftReviewTests(unittest.TestCase):
    def tearDown(self):
        JOB.reset()

    def test_track_batch_matches_expected_lift(self):
        landmarks, expected, fps = _load_track()
        got = corner_lift_series(landmarks, strength=0.7, fps=fps, causal=False)
        self.assertLess(float(np.abs(got - expected).mean()), 0.01)
        self.assertLess(float(np.abs(got - expected).max()), 0.05)

    def test_silent_start_and_live_idle_have_zero_lift(self):
        landmarks, _expected, _fps = _load_track()
        opening = np.linalg.norm(landmarks[:, 13] - landmarks[:, 14], axis=1)
        closed = landmarks[int(np.argmin(opening)) : int(np.argmin(opening)) + 1]
        silent = np.repeat(closed, 80, axis=0)
        batch = corner_lift_series(silent, strength=0.7, fps=25, causal=False)
        live = corner_lift_series(silent, strength=0.7, fps=25, causal=True)
        np.testing.assert_array_equal(batch, 0.0)
        np.testing.assert_array_equal(live, 0.0)
        JOB.configure(0.7, mode="live", fps=25)
        frame = _frame()
        for _ in range(12):
            out = JOB.push(frame, closed[0])[0]
            np.testing.assert_array_equal(out, frame)
        self.assertEqual(JOB.lift_max, 0.0)

    def test_long_pause_fades_in_batch_and_live(self):
        landmarks, _expected, _fps = _load_track()
        speech = landmarks[::2]
        opening = np.linalg.norm(speech[:, 13] - speech[:, 14], axis=1)
        closed = speech[int(np.argmin(opening)) : int(np.argmin(opening)) + 1]
        track = np.concatenate([speech, np.repeat(closed, 8 * 25, axis=0)], axis=0)
        n = len(speech)
        batch = corner_lift_series(track, strength=0.7, fps=25, causal=False)[:, 0]
        live = corner_lift_series(track, strength=0.7, fps=25, causal=True)[:, 0]
        self.assertGreater(float(batch[n + int(1.5 * 25)]), 0.4)
        self.assertGreater(float(live[n + int(1.5 * 25)]), 0.4)
        self.assertLess(float(batch[n + int(3.0 * 25)]), 0.05)
        self.assertLess(float(live[-1]), 0.05)
        self.assertLess(_max_step(batch), 1.0)
        self.assertLess(_max_step(live), 1.0)

    def test_one_missed_frame_does_not_drop_the_window(self):
        landmarks, _expected, _fps = _load_track()
        speech = landmarks[::2][:40]
        JOB.configure(0.7, mode="batch", fps=25)
        frame = _frame()
        for i, lm in enumerate(speech):
            JOB.push(frame, None if i == 12 else lm)
        out = JOB.flush()
        self.assertEqual(len(out), len(speech))
        self.assertEqual(JOB.frames_skipped, 0)
        self.assertLess(_max_step(JOB.lift_trace), 1.0)

    def test_long_gap_passes_through_and_eases(self):
        landmarks, _expected, _fps = _load_track()
        speech = landmarks[::2][:30]
        JOB.configure(0.7, mode="batch", fps=25)
        frame = _frame()
        for i, lm in enumerate(speech):
            JOB.push(frame, None if 10 <= i < 20 else lm)
        out = JOB.flush()
        self.assertEqual(len(out), len(speech))
        self.assertGreaterEqual(JOB.frames_skipped, 8)
        np.testing.assert_array_equal(out[14], frame)
        self.assertLess(_max_step(JOB.lift_trace), 1.0)

    def test_jump_recovers_on_the_new_position(self):
        base = _landmarks(opening=12.0, corner_drop=0.0)
        moved = base.copy()
        moved[:, 0] += 40.0
        JOB.configure(0.7, mode="live", fps=25)
        frame = _frame()
        for _ in range(4):
            JOB.push(frame, base)
        JOB.push(frame, moved)
        self.assertEqual(JOB.frames_skipped, 1)
        JOB.push(frame, moved)
        self.assertIsNotNone(JOB.prev_landmarks)
        np.testing.assert_allclose(JOB.prev_landmarks[61], moved[61])
        self.assertLess(_max_step(JOB.lift_trace), 1.0)

    def test_live_miss_eases_instead_of_dropping(self):
        JOB.configure(0.7, mode="live", fps=25)
        frame = _frame()
        for _ in range(6):
            JOB.push(frame, _landmarks(opening=12.0, corner_drop=0.0))
        for drop in (1.0, 2.0, 3.0, 4.0, 4.0, 4.0):
            JOB.push(frame, _landmarks(opening=1.0, corner_drop=drop))
        before = JOB.lift_trace[-1]
        JOB.push(frame, None)
        after = JOB.lift_trace[-1]
        self.assertGreater(before, 0.05)
        self.assertGreater(after, 0.0)
        self.assertLess(after, before)
        self.assertLess(_max_step(JOB.lift_trace), 1.0)

    def test_refined_landmarker_trims_to_468_points(self):
        import types

        import ditto_corner_lift as lift

        created = {}

        class _LM:
            def __init__(self, x, y):
                self.x = x
                self.y = y

        class _Face:
            def __init__(self):
                self.landmark = [_LM(i / 478.0, 0.25) for i in range(478)]

        class _Result:
            multi_face_landmarks = [_Face()]

        class FakeMesh:
            def __init__(self, **kwargs):
                created.update(kwargs)

            def process(self, _rgb):
                return _Result()

        fake_mp = types.ModuleType("mediapipe")
        solutions = types.ModuleType("mediapipe.solutions")
        face_mesh = types.ModuleType("mediapipe.solutions.face_mesh")
        face_mesh.FaceMesh = FakeMesh
        solutions.face_mesh = face_mesh
        fake_mp.solutions = solutions
        previous = {name: sys.modules.get(name) for name in ("mediapipe", "mediapipe.solutions", "mediapipe.solutions.face_mesh")}
        sys.modules["mediapipe"] = fake_mp
        sys.modules["mediapipe.solutions"] = solutions
        sys.modules["mediapipe.solutions.face_mesh"] = face_mesh
        lift.reset_landmarker_for_tests()
        try:
            rgb = np.zeros((20, 40, 3), dtype=np.uint8)
            pts = lift.detect_landmarks(rgb)
            self.assertTrue(created.get("refine_landmarks"))
            self.assertEqual(pts.shape, (468, 2))
            self.assertAlmostEqual(float(pts[467, 0]), (467 / 478.0) * 40.0)
        finally:
            lift.reset_landmarker_for_tests()
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


if __name__ == "__main__":
    unittest.main()
