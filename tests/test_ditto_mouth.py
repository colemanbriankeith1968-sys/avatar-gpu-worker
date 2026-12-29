"""Unit tests for optional Ditto mouth-opening and pause-closure controls."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ditto_likeness import DITTO_LIP_KEYPOINT_INDICES  # noqa: E402
from ditto_mouth import (  # noqa: E402
    apply_mouth_controls,
    lip_horizontal_span,
    lip_step_max,
    lip_vertical_span,
    parse_mouth_settings,
    pause_close_weights,
    smooth_lip_sequence,
    smooth_lip_sequence_chunked,
    speech_gate,
)
from models import JobInput  # noqa: E402

NON_LIP = tuple(i for i in range(21) if i not in DITTO_LIP_KEYPOINT_INDICES)
FPS = 25
SR = 16000
HOP = SR // FPS


def _exp(seed: float = 0.0) -> np.ndarray:
    base = (np.arange(63, dtype=np.float32) * np.float32(0.001) + np.float32(seed)).reshape(1, 21, 3)
    return base


def _set_lips(exp: np.ndarray, *, x_span: float, y_values: list[float], z: float = 0.0) -> np.ndarray:
    out = np.array(exp, copy=True)
    kps = out.reshape(21, 3)
    xs = np.linspace(-x_span / 2.0, x_span / 2.0, len(DITTO_LIP_KEYPOINT_INDICES), dtype=np.float32)
    for i, idx in enumerate(DITTO_LIP_KEYPOINT_INDICES):
        kps[idx, 0] = xs[i]
        kps[idx, 1] = np.float32(y_values[i])
        kps[idx, 2] = np.float32(z)
    return out.reshape(exp.shape)


def _tone(n_frames: int, amp: float = 0.2) -> np.ndarray:
    t = np.arange(n_frames * HOP, dtype=np.float32) / SR
    return (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def _silence(n_frames: int) -> np.ndarray:
    return np.zeros(n_frames * HOP, dtype=np.float32)


class DefaultsUnchangedTests(unittest.TestCase):
    def test_unset_keys_are_not_requested(self):
        settings = parse_mouth_settings({})
        self.assertFalse(settings["requested"])
        self.assertFalse(settings["any_key_set"])
        self.assertEqual(settings["ditto_mouth_open_scale"], 1.0)
        self.assertIsNone(settings["ditto_mouth_open_cap"])
        self.assertEqual(settings["ditto_pause_close"], 0.0)

    def test_job_input_accepts_request_without_mouth_keys(self):
        job = JobInput.from_mapping({"source_image_base64": "BBBB"})
        applied = job.apply_to({"source_image_base64": "BBBB"})
        self.assertNotIn("ditto_mouth_open_scale", applied)
        self.assertNotIn("ditto_pause_close", applied)

    def test_scale_one_and_pause_zero_do_not_request_edits(self):
        settings = parse_mouth_settings(
            {"ditto_mouth_open_scale": 1.0, "ditto_pause_close": 0.0}
        )
        self.assertTrue(settings["any_key_set"])
        self.assertFalse(settings["requested"])

    def test_apply_with_inactive_settings_keeps_expression(self):
        driving = _set_lips(_exp(0.2), x_span=0.08, y_values=[-0.04, -0.02, 0.00, 0.03, 0.05, 0.01])
        closed = _set_lips(_exp(0.0), x_span=0.05, y_values=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        out = apply_mouth_controls(driving, closed, open_scale=1.0, open_cap=None, pause_weight=0.0)
        np.testing.assert_array_equal(out, driving)


class BoundsValidationTests(unittest.TestCase):
    def test_rejects_open_scale_outside_unit_interval(self):
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_mouth_open_scale": 1.2})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_mouth_open_scale": -0.1})
        with self.assertRaises(ValueError):
            JobInput.from_mapping({"source_image_base64": "BBBB", "ditto_mouth_open_scale": 2})

    def test_rejects_bad_pause_and_timing_values(self):
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_pause_close": 1.5})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_pause_close": 0.8, "ditto_pause_attack_ms": 0})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_pause_close": 0.8, "ditto_pause_release_ms": 5000})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_pause_close": 0.8, "ditto_pause_min_ms": -1})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_mouth_open_cap": 0})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_mouth_open_scale": "wide"})

    def test_accepts_valid_mouth_keys(self):
        settings = parse_mouth_settings(
            {
                "ditto_mouth_open_scale": 0.7,
                "ditto_mouth_open_cap": 0.04,
                "ditto_pause_close": 0.9,
                "ditto_pause_attack_ms": 80,
                "ditto_pause_release_ms": 60,
                "ditto_pause_min_ms": 120,
                "ditto_closed_mouth_image_base64": "AAAA",
            }
        )
        self.assertTrue(settings["requested"])
        self.assertEqual(settings["ditto_mouth_open_scale"], 0.7)
        self.assertEqual(settings["ditto_closed_mouth_image_base64"], "AAAA")


class OpeningControlTests(unittest.TestCase):
    def test_opening_scale_reduces_vertical_span_and_keeps_width(self):
        driving = _set_lips(
            _exp(0.3),
            x_span=0.10,
            y_values=[-0.05, -0.03, -0.01, 0.02, 0.04, 0.06],
            z=0.01,
        )
        closed = _set_lips(
            _exp(0.0),
            x_span=0.06,
            y_values=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            z=0.0,
        )
        before_w = lip_horizontal_span(driving)
        before_h = lip_vertical_span(driving)
        out = apply_mouth_controls(driving, closed, open_scale=0.5, pause_weight=0.0)
        self.assertLess(lip_vertical_span(out), before_h)
        self.assertAlmostEqual(lip_vertical_span(out), before_h * 0.5, places=5)
        self.assertAlmostEqual(lip_horizontal_span(out), before_w, places=6)
        src = driving.reshape(21, 3)
        got = out.reshape(21, 3)
        np.testing.assert_array_equal(got[list(NON_LIP)], src[list(NON_LIP)])
        np.testing.assert_array_equal(got[list(DITTO_LIP_KEYPOINT_INDICES), 0], src[list(DITTO_LIP_KEYPOINT_INDICES), 0])
        np.testing.assert_array_equal(got[list(DITTO_LIP_KEYPOINT_INDICES), 2], src[list(DITTO_LIP_KEYPOINT_INDICES), 2])
        np.testing.assert_array_equal(driving, _set_lips(
            _exp(0.3),
            x_span=0.10,
            y_values=[-0.05, -0.03, -0.01, 0.02, 0.04, 0.06],
            z=0.01,
        ))

    def test_open_cap_limits_vertical_span_without_changing_width(self):
        driving = _set_lips(_exp(0.1), x_span=0.12, y_values=[-0.06, -0.04, 0.0, 0.03, 0.05, 0.07])
        closed = _set_lips(_exp(0.0), x_span=0.04, y_values=[0.0] * 6)
        out = apply_mouth_controls(driving, closed, open_scale=1.0, open_cap=0.04, pause_weight=0.0)
        self.assertLessEqual(lip_vertical_span(out), 0.04 + 1e-5)
        self.assertAlmostEqual(lip_horizontal_span(out), lip_horizontal_span(driving), places=6)


class PauseClosureTests(unittest.TestCase):
    def test_long_silence_closes_lips_toward_closed_pose(self):
        wav = np.concatenate([_tone(20), _silence(20), _tone(20)])
        weights = pause_close_weights(
            wav,
            60,
            strength=1.0,
            attack_ms=80,
            release_ms=80,
            min_pause_ms=120,
        )
        self.assertGreater(float(weights[28:36].mean()), 0.8)
        driving = _set_lips(_exp(0.4), x_span=0.09, y_values=[-0.04, -0.02, 0.01, 0.03, 0.05, 0.02])
        closed = _set_lips(_exp(0.0), x_span=0.05, y_values=[0.0] * 6)
        opened = apply_mouth_controls(driving, closed, pause_weight=0.0)
        closed_now = apply_mouth_controls(driving, closed, pause_weight=float(weights[32]))
        np.testing.assert_array_equal(opened, driving)
        lip = list(DITTO_LIP_KEYPOINT_INDICES)
        np.testing.assert_allclose(
            closed_now.reshape(21, 3)[lip],
            closed.reshape(21, 3)[lip],
            atol=1e-5,
        )
        np.testing.assert_array_equal(
            closed_now.reshape(21, 3)[list(NON_LIP)],
            driving.reshape(21, 3)[list(NON_LIP)],
        )

    def test_short_gap_between_words_is_ignored(self):
        # 80 ms gap = 2 frames, still under the 120 ms default minimum.
        wav = np.concatenate([_tone(12), _silence(2), _tone(12)])
        weights = pause_close_weights(
            wav,
            26,
            strength=1.0,
            attack_ms=80,
            release_ms=60,
            min_pause_ms=120,
        )
        self.assertEqual(float(weights.max()), 0.0)

    def test_pause_weights_have_no_large_frame_steps(self):
        wav = np.concatenate([_tone(15), _silence(25), _tone(15)])
        weights = pause_close_weights(
            wav,
            55,
            strength=1.0,
            attack_ms=80,
            release_ms=80,
            min_pause_ms=120,
        )
        steps = np.abs(np.diff(weights.astype(np.float64)))
        self.assertLessEqual(float(steps.max()), 0.55)
        self.assertGreater(float(weights.max()), 0.9)
        # Reopening starts before the next speech frame.
        speech_return = 40
        self.assertLess(float(weights[speech_return - 1]), float(weights[speech_return - 3]))
        self.assertEqual(float(weights[speech_return]), 0.0)

    def test_speech_gate_separates_tone_from_silence(self):
        wav = np.concatenate([_tone(10), _silence(10)])
        gate = speech_gate(wav, 20)
        self.assertGreater(float(gate[:10].mean()), 0.7)
        self.assertLess(float(gate[10:].mean()), 0.3)


class LowerLipRaiseTests(unittest.TestCase):
    def _open_and_closed(self):
        driving = _set_lips(
            _exp(0.25),
            x_span=0.10,
            y_values=[-0.04, -0.02, -0.03, 0.06, 0.01, -0.01],
            z=0.02,
        )
        closed = _set_lips(
            _exp(0.0),
            x_span=0.06,
            y_values=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            z=0.0,
        )
        return driving, closed

    def test_default_raise_matches_previous_mouth_controls(self):
        driving, closed = self._open_and_closed()
        baseline = apply_mouth_controls(driving, closed, open_scale=0.8, open_cap=0.05, pause_weight=0.2)
        with_default = apply_mouth_controls(
            driving,
            closed,
            open_scale=0.8,
            open_cap=0.05,
            pause_weight=0.2,
            lower_lip_raise=0.0,
        )
        np.testing.assert_array_equal(with_default, baseline)
        settings = parse_mouth_settings({})
        self.assertEqual(settings["ditto_lower_lip_raise"], 0.0)
        self.assertEqual(settings["ditto_lower_lip_keypoints"], [17])
        self.assertFalse(settings["requested"])

    def test_only_chosen_keypoint_y_changes(self):
        driving, closed = self._open_and_closed()
        out = apply_mouth_controls(
            driving,
            closed,
            lower_lip_raise=0.5,
            lower_lip_keypoints=[17],
        )
        src = driving.reshape(21, 3)
        got = out.reshape(21, 3)
        self.assertNotAlmostEqual(float(got[17, 1]), float(src[17, 1]))
        np.testing.assert_array_equal(got[17, [0, 2]], src[17, [0, 2]])
        for idx in range(21):
            if idx == 17:
                continue
            np.testing.assert_array_equal(got[idx], src[idx])

    def test_full_pause_weight_leaves_pause_close_unchanged(self):
        driving, closed = self._open_and_closed()
        paused = apply_mouth_controls(driving, closed, pause_weight=1.0, lower_lip_raise=0.0)
        raised = apply_mouth_controls(driving, closed, pause_weight=1.0, lower_lip_raise=1.0)
        np.testing.assert_array_equal(raised, paused)

    def test_raise_never_passes_closed_y(self):
        driving, closed = self._open_and_closed()
        out = apply_mouth_controls(driving, closed, lower_lip_raise=1.0, lower_lip_keypoints=[17])
        closed_y = float(closed.reshape(21, 3)[17, 1])
        open_y = float(driving.reshape(21, 3)[17, 1])
        got_y = float(out.reshape(21, 3)[17, 1])
        self.assertAlmostEqual(got_y, closed_y, places=6)
        lo, hi = sorted((open_y, closed_y))
        self.assertGreaterEqual(got_y, lo - 1e-6)
        self.assertLessEqual(got_y, hi + 1e-6)

        already_closed = closed.copy()
        same = apply_mouth_controls(already_closed, closed, lower_lip_raise=1.0)
        np.testing.assert_array_equal(same, already_closed)

    def test_raise_is_smooth_as_pause_weight_eases(self):
        driving, closed = self._open_and_closed()
        wav = np.concatenate([_tone(12), _silence(20), _tone(12)])
        weights = pause_close_weights(
            wav,
            44,
            strength=1.0,
            attack_ms=80,
            release_ms=80,
            min_pause_ms=120,
        )
        ys = []
        applied = []
        for weight in weights:
            bucket: list[float] = []
            frame = apply_mouth_controls(
                driving,
                closed,
                pause_weight=float(weight),
                lower_lip_raise=0.8,
                applied_raise=bucket,
            )
            ys.append(float(frame.reshape(21, 3)[17, 1]))
            applied.append(bucket[-1])
        y_steps = np.abs(np.diff(np.asarray(ys, dtype=np.float64)))
        raise_steps = np.abs(np.diff(np.asarray(applied, dtype=np.float64)))
        self.assertLessEqual(float(y_steps.max()), 0.04)
        self.assertLessEqual(float(raise_steps.max()), 0.55)
        self.assertGreater(max(applied), 0.5)
        self.assertEqual(min(applied), 0.0)

    def test_lower_lip_input_validation(self):
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lower_lip_raise": 1.2})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lower_lip_raise": -0.01})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lower_lip_raise": "up"})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lower_lip_keypoints": [17, 3]})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lower_lip_keypoints": []})
        with self.assertRaises(ValueError):
            JobInput.from_mapping({"source_image_base64": "BBBB", "ditto_lower_lip_raise": 2})
        settings = parse_mouth_settings(
            {"ditto_lower_lip_raise": 0.4, "ditto_lower_lip_keypoints": [17, 19]}
        )
        self.assertTrue(settings["requested"])
        self.assertEqual(settings["ditto_lower_lip_keypoints"], [17, 19])


def _lip_frame(open_y: float, other: float = 0.0) -> np.ndarray:
    exp = np.zeros((1, 63), dtype=np.float32)
    kps = exp.reshape(21, 3)
    # Lip set [6, 12, 14, 17, 19, 20]. Y span tracks `open_y`.
    kps[6, 1] = -open_y
    kps[12, 1] = -0.5 * open_y
    kps[14, 1] = 0.0
    kps[17, 1] = open_y
    kps[19, 1] = 0.25 * open_y
    kps[20, 1] = 0.1 * open_y
    kps[0, 0] = other
    kps[3, 1] = other
    return exp


class LipSmoothTests(unittest.TestCase):
    def test_default_smooth_is_noop_and_validated(self):
        settings = parse_mouth_settings({})
        self.assertEqual(settings["ditto_lip_smooth"], 0.0)
        self.assertFalse(settings["requested"])
        frames = [_lip_frame(0.08), _lip_frame(0.0), _lip_frame(0.08)]
        out = smooth_lip_sequence(frames, strength=0.0, radius=3)
        for src, got in zip(frames, out):
            np.testing.assert_array_equal(got, src)
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lip_smooth": 1.4})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lip_smooth": 0.5, "ditto_lip_smooth_lookahead": 0})
        with self.assertRaises(ValueError):
            JobInput.from_mapping({"source_image_base64": "BBBB", "ditto_lip_smooth": -0.2})
        on = parse_mouth_settings({"ditto_lip_smooth": 0.6})
        self.assertTrue(on["requested"])

    def test_one_frame_snap_spreads_and_keeps_closure(self):
        frames = [_lip_frame(0.10) for _ in range(4)]
        frames[2] = _lip_frame(0.0)
        out = smooth_lip_sequence(frames, strength=1.0, radius=3)
        np.testing.assert_allclose(out[2], frames[2], atol=1e-6)
        before = lip_step_max(frames)
        after = lip_step_max(out)
        self.assertGreater(before, 0.09)
        self.assertLess(after, before)
        # Neighbours moved toward the closure instead of staying fully open.
        self.assertLess(lip_vertical_span(out[1]), lip_vertical_span(frames[1]) - 1e-4)
        self.assertLess(lip_vertical_span(out[3]), lip_vertical_span(frames[3]) - 1e-4)
        # Non-lip keypoints stay put.
        np.testing.assert_array_equal(out[1].reshape(21, 3)[0], frames[1].reshape(21, 3)[0])
        np.testing.assert_array_equal(out[1].reshape(21, 3)[3], frames[1].reshape(21, 3)[3])

    def test_back_to_back_closures_and_long_pause_stay_closed(self):
        frames = [_lip_frame(0.09), _lip_frame(0.0), _lip_frame(0.0), _lip_frame(0.09)]
        out = smooth_lip_sequence(frames, strength=0.8, radius=3)
        np.testing.assert_allclose(out[1], frames[1], atol=1e-6)
        np.testing.assert_allclose(out[2], frames[2], atol=1e-6)
        pause = [_lip_frame(0.08)] + [_lip_frame(0.0) for _ in range(8)] + [_lip_frame(0.08)]
        paused = smooth_lip_sequence(pause, strength=1.0, radius=3)
        for i in range(1, 9):
            self.assertLess(lip_vertical_span(paused[i]), 0.02)

    def test_symmetric_signal_has_no_lag(self):
        opens = [0.02, 0.04, 0.06, 0.08, 0.06, 0.04, 0.02]
        frames = [_lip_frame(v) for v in opens]
        out = smooth_lip_sequence(frames, strength=0.7, radius=2)
        spans = [lip_vertical_span(exp) for exp in out]
        self.assertEqual(int(np.argmax(spans)), 3)

    def test_live_window_matches_full_clip_smooth(self):
        frames = [
            _lip_frame(0.10),
            _lip_frame(0.09),
            _lip_frame(0.08),
            _lip_frame(0.0),
            _lip_frame(0.07),
            _lip_frame(0.06),
            _lip_frame(0.02),
            _lip_frame(0.09),
            _lip_frame(0.0),
            _lip_frame(0.08),
        ]
        full = smooth_lip_sequence(frames, strength=0.9, radius=2)
        live = smooth_lip_sequence_chunked(frames, strength=0.9, radius=2, chunk=3)
        self.assertEqual(len(full), len(live))
        for a, b in zip(full, live):
            np.testing.assert_allclose(a, b, atol=1e-5)


class LipSmoothWorkerTests(unittest.TestCase):
    def _run_worker(self, smooth: bool):
        import queue
        import threading
        from types import SimpleNamespace

        import ditto_mouth

        class FakeSDK:
            def _motion_stitch_worker(self):
                while not self.stop_event.is_set():
                    item = self.motion_stitch_queue.get(timeout=1)
                    if item is None:
                        self.warp_f3d_queue.put(None)
                        break
                    frame_idx, x_d_info, ctrl_kwargs = item
                    x_s_info = self.source_info["x_s_info_lst"][frame_idx]
                    x_s, x_d = self.motion_stitch(x_s_info, x_d_info, **ctrl_kwargs)
                    self.warp_f3d_queue.put([frame_idx, x_s, x_d])

        ditto_mouth._STITCH_HOOKED = False
        FakeSDK._lip_smooth_hooked = False
        ditto_mouth.install_lip_smooth_hook(FakeSDK)
        sdk = FakeSDK()
        sdk.stop_event = threading.Event()
        sdk.motion_stitch_queue = queue.Queue()
        sdk.warp_f3d_queue = queue.Queue()
        sdk.source_info = {"x_s_info_lst": [{"id": i} for i in range(4)]}
        seen = []

        def stitch(x_s_info, x_d_info, **ctrl):
            seen.append((x_s_info["id"], int(x_d_info["exp"].reshape(-1)[0]), dict(ctrl)))
            return x_s_info, x_d_info

        sdk.motion_stitch = stitch
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.smooth_mode = "batch"
        if smooth:
            settings = parse_mouth_settings({"ditto_lip_smooth": 0.8, "ditto_lip_smooth_lookahead": 2})
            ditto_mouth.JOB.configure(settings, None, np.zeros(4, dtype=np.float32), None)
        else:
            ditto_mouth.JOB.settings = parse_mouth_settings({})
            ditto_mouth.JOB.smooth_enabled = False
            ditto_mouth.JOB.stitch_ready = True
        for i in range(4):
            exp = np.zeros((1, 63), dtype=np.float32)
            exp.reshape(-1)[0] = i + 1
            sdk.motion_stitch_queue.put([i, {"exp": exp}, {"fid": i}])
        sdk.motion_stitch_queue.put(None)
        sdk._motion_stitch_worker()
        out = []
        while True:
            item = sdk.warp_f3d_queue.get_nowait()
            if item is None:
                break
            out.append(item[0])
        ditto_mouth.JOB.reset()
        return out, seen

    def test_hooked_worker_keeps_queued_frame_order(self):
        for smooth in (False, True):
            order, seen = self._run_worker(smooth)
            self.assertEqual(order, [0, 1, 2, 3])
            self.assertEqual(len(seen), 4)
            self.assertEqual([row[0] for row in seen], [0, 1, 2, 3])
            self.assertEqual([row[2]["fid"] for row in seen], [0, 1, 2, 3])

    def test_smoothing_off_calls_original_worker(self):
        import queue
        import threading

        import ditto_mouth

        calls = {"n": 0}

        class FakeSDK:
            def _motion_stitch_worker(self):
                calls["n"] += 1
                item = self.motion_stitch_queue.get()
                self.warp_f3d_queue.put(item)

        ditto_mouth._STITCH_HOOKED = False
        FakeSDK._lip_smooth_hooked = False
        ditto_mouth.install_lip_smooth_hook(FakeSDK)
        sdk = FakeSDK()
        sdk.stop_event = threading.Event()
        sdk.motion_stitch_queue = queue.Queue()
        sdk.warp_f3d_queue = queue.Queue()
        sdk.motion_stitch_queue.put("frame0")
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.stitch_ready = True
        ditto_mouth.JOB.smooth_enabled = False
        sdk._motion_stitch_worker()
        self.assertEqual(calls["n"], 1)
        self.assertEqual(sdk.warp_f3d_queue.get_nowait(), "frame0")
        ditto_mouth.JOB.reset()

    def test_smoothing_error_surfaces(self):
        import queue
        import threading

        import ditto_mouth

        class FakeSDK:
            def _motion_stitch_worker(self):
                return None

        ditto_mouth._STITCH_HOOKED = False
        FakeSDK._lip_smooth_hooked = False
        ditto_mouth.install_lip_smooth_hook(FakeSDK)
        sdk = FakeSDK()
        sdk.stop_event = threading.Event()
        sdk.motion_stitch_queue = queue.Queue()
        sdk.warp_f3d_queue = queue.Queue()
        sdk.source_info = {"x_s_info_lst": [{"id": 0}]}

        def stitch(*_a, **_k):
            raise RuntimeError("stitch failed")

        sdk.motion_stitch = stitch
        settings = parse_mouth_settings({"ditto_lip_smooth": 0.5})
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.configure(settings, None, np.zeros(1, dtype=np.float32), None)
        ditto_mouth.JOB.smooth_mode = "batch"
        sdk.motion_stitch_queue.put([0, {"exp": np.zeros((1, 63), dtype=np.float32)}, {}])
        sdk.motion_stitch_queue.put(None)
        with self.assertRaises(RuntimeError):
            sdk._motion_stitch_worker()
        ditto_mouth.JOB.reset()


class LivePauseRefreshTests(unittest.TestCase):
    def test_later_chunk_pause_still_closes_lips(self):
        import ditto_mouth

        hop = 640
        speech = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(12 * hop) / 16000.0)).astype(np.float32)
        silence = np.zeros(12 * hop, dtype=np.float32)
        first = speech
        both = np.concatenate([speech, silence])
        settings = parse_mouth_settings({"ditto_pause_close": 1.0, "ditto_pause_min_ms": 120})
        early = pause_close_weights(first, 12, strength=1.0, min_pause_ms=120)
        self.assertEqual(float(early.max()), 0.0)
        later = pause_close_weights(both, 24, strength=1.0, min_pause_ms=120)
        self.assertGreater(float(later[16:22].mean()), 0.8)

        closed = _lip_frame(0.0)
        driving = _lip_frame(0.08)
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.configure(settings, closed, early, "test")
        before = ditto_mouth.JOB.lip_step_max_before
        ditto_mouth.JOB.update_weights(later)
        self.assertEqual(ditto_mouth.JOB.lip_step_max_before, before)
        self.assertTrue(ditto_mouth.JOB.stitch_ready)
        weight = ditto_mouth.JOB.weight_for_frame(18)
        self.assertGreater(weight, 0.8)
        closed_now = apply_mouth_controls(driving, closed, pause_weight=weight)
        self.assertLess(lip_vertical_span(closed_now), 0.03)
        ditto_mouth.JOB.reset()

    def test_smooth_request_fails_when_hook_missing(self):
        import handler

        previous = handler._STATE.get("lip_smooth_hook")
        handler._STATE["lip_smooth_hook"] = False
        try:
            with self.assertRaises(RuntimeError):
                handler._configure_mouth_controls(None, {"ditto_lip_smooth": 0.5}, np.zeros(1600, dtype=np.float32), 3)
        finally:
            handler._STATE["lip_smooth_hook"] = previous
            handler._reset_mouth_job_state()


if __name__ == "__main__":
    unittest.main()
