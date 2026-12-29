"""Unit tests for optional Ditto mouth-opening and pause-closure controls."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = ROOT / "tests"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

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


def _frame_info(exp: np.ndarray, *, yaw: float = 0.0, pitch: float = 0.0) -> dict:
    return {
        "kp": np.zeros((1, 63), dtype=np.float32),
        "exp": np.asarray(exp, dtype=np.float32).reshape(1, 63),
        "pitch": np.array([pitch], dtype=np.float32),
        "yaw": np.array([yaw], dtype=np.float32),
        "roll": np.array([0.0], dtype=np.float32),
        "t": np.zeros((1, 3), dtype=np.float32),
        "scale": np.array([[1.0]], dtype=np.float32),
    }


def _install_faithful_motion_stitch():
    import types

    import faithful_motion_stitch as fms

    core = sys.modules.get("core") or types.ModuleType("core")
    atomic = sys.modules.get("core.atomic_components") or types.ModuleType("core.atomic_components")
    sys.modules["core"] = core
    sys.modules["core.atomic_components"] = atomic
    sys.modules["core.atomic_components.motion_stitch"] = fms
    core.atomic_components = atomic
    atomic.motion_stitch = fms
    return fms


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
        seen = []
        if smooth:
            fms = _install_faithful_motion_stitch()
            sdk.source_info = {"x_s_info_lst": [_frame_info(_lip_frame(0.04 + 0.01 * i)) for i in range(4)]}

            def net(x_s, x_d):
                seen.append((len(seen), int(np.asarray(x_d).reshape(-1)[0]), {}))
                return x_d

            stitch = fms.MotionStitch({"net": net})
            stitch.setup(
                relative_d=True,
                drive_eye=False,
                is_image_flag=False,
                flag_stitching=True,
                use_d_keys={"exp": 1.0},
            )
            sdk.motion_stitch = stitch
        else:
            sdk.source_info = {"x_s_info_lst": [{"id": i} for i in range(4)]}

            def stitch(x_s_info, x_d_info, **ctrl):
                seen.append((x_s_info["id"], int(x_d_info["exp"].reshape(-1)[0]), dict(ctrl)))
                return x_s_info, x_d_info

            sdk.motion_stitch = stitch
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.smooth_mode = "batch"
        if smooth:
            settings = parse_mouth_settings({"ditto_lip_smooth": 0.8, "ditto_lip_smooth_lookahead": 2})
            ditto_mouth.JOB.configure(settings, None, np.zeros(4, dtype=np.float32), None)
            ditto_mouth.JOB.stitch_ready = True
        else:
            ditto_mouth.JOB.settings = parse_mouth_settings({})
            ditto_mouth.JOB.smooth_enabled = False
            ditto_mouth.JOB.stitch_ready = True
        for i in range(4):
            if smooth:
                info = _frame_info(_lip_frame(0.05 + 0.01 * i))
                sdk.motion_stitch_queue.put([i, info, {"fid": i}])
            else:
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
            if smooth:
                self.assertEqual([row[0] for row in seen], [0, 1, 2, 3])
            else:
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
        fms = _install_faithful_motion_stitch()
        sdk.source_info = {"x_s_info_lst": [_frame_info(_lip_frame(0.04))]}

        def net(*_a, **_k):
            raise RuntimeError("stitch failed")

        stitch = fms.MotionStitch({"net": net})
        stitch.setup(relative_d=True, drive_eye=False, is_image_flag=False, use_d_keys={"exp": 1.0})
        sdk.motion_stitch = stitch
        settings = parse_mouth_settings({"ditto_lip_smooth": 0.5})
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.configure(settings, None, np.zeros(1, dtype=np.float32), None)
        ditto_mouth.JOB.smooth_mode = "batch"
        ditto_mouth.JOB.stitch_ready = True
        sdk.motion_stitch_queue.put([0, _frame_info(_lip_frame(0.05)), {}])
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
        self.assertFalse(ditto_mouth.JOB.stitch_ready)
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


class MotionStitchOrderTests(unittest.TestCase):
    def _setup_pair(self):
        import ditto_mouth
        from ditto_smile import smile_delta

        fms = _install_faithful_motion_stitch()
        ditto_mouth.install_mouth_hook()
        n = 18
        sources = []
        driving = []
        for i in range(n):
            src_open = 0.03 + 0.02 * ((i % 5) / 4.0)
            drv_open = 0.02 + 0.05 * ((i % 7) / 6.0)
            sources.append(_frame_info(_lip_frame(src_open, other=0.01 * i), yaw=0.4 * i, pitch=-0.2 * i))
            driving.append(_frame_info(_lip_frame(drv_open, other=0.02), yaw=1.5, pitch=0.8))
        closed = _lip_frame(0.0)
        weights = np.zeros(n, dtype=np.float32)
        weights[8:15] = 1.0
        settings = parse_mouth_settings(
            {
                "ditto_mouth_open_scale": 0.9,
                "ditto_pause_close": 1.0,
                "ditto_lip_smooth": 0.6,
                "ditto_lip_smooth_lookahead": 3,
            }
        )
        use_d = {"exp": 1.35, "pitch": 0.55, "yaw": 0.55, "roll": 0.55, "t": 0.0}
        smile = smile_delta(0.10)

        def make():
            stitch = fms.MotionStitch({"net": lambda x_s, x_d: x_d})
            stitch.setup(
                relative_d=True,
                drive_eye=False,
                is_image_flag=False,
                flag_stitching=True,
                use_d_keys=dict(use_d),
            )
            return stitch

        return ditto_mouth, sources, driving, closed, weights, settings, smile, make

    def _run_main(self, ditto_mouth, sources, driving, closed, weights, settings, smile, stitch):
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.configure(settings, closed, weights, "test")
        ditto_mouth.JOB.lips_presmoothed = False
        out = []
        for i, (src, drv) in enumerate(zip(sources, driving)):
            drv_copy = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in drv.items()}
            src_copy = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in src.items()}
            _x_s, x_d = stitch(src_copy, drv_copy, delta_exp=smile.copy())
            out.append(np.asarray(x_d).copy())
        return out, stitch.d0

    def _run_smooth(self, ditto_mouth, sources, driving, closed, weights, settings, smile, stitch, strength):
        settings = dict(settings)
        settings["ditto_lip_smooth"] = strength
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.configure(settings, closed, weights, "test")
        ditto_mouth.JOB.lips_presmoothed = True
        prepared = []
        for src, drv in zip(sources, driving):
            drv_copy = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in drv.items()}
            src_copy = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in src.items()}
            prepared.append(
                ditto_mouth.prepare_driving_frame(stitch, src_copy, drv_copy, {"delta_exp": smile.copy()})
            )
        smoothed = smooth_lip_sequence(
            [item["exp"] for item in prepared],
            strength=strength,
            radius=3,
        )
        out = []
        exps = []
        for src, info, exp in zip(sources, prepared, smoothed):
            info["exp"] = exp
            exps.append(np.asarray(exp).copy())
            _x_s, x_d = ditto_mouth.finish_driving_frame(stitch, src, info)
            out.append(np.asarray(x_d).copy())
        ditto_mouth.JOB.lips_presmoothed = False
        return out, stitch.d0, exps, prepared

    def test_near_zero_strength_matches_main_keypoints(self):
        ditto_mouth, sources, driving, closed, weights, settings, smile, make = self._setup_pair()
        main_kp, main_d0 = self._run_main(
            ditto_mouth, sources, driving, closed, weights, settings, smile, make()
        )
        smooth_kp, smooth_d0, _exps, _prepared = self._run_smooth(
            ditto_mouth, sources, driving, closed, weights, settings, smile, make(), 1e-6
        )
        self.assertEqual(len(main_kp), len(smooth_kp))
        for a, b in zip(main_kp, smooth_kp):
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
        for key in ("exp", "pitch", "yaw", "roll", "t"):
            np.testing.assert_allclose(main_d0[key], smooth_d0[key], atol=0, rtol=0)
        ditto_mouth.JOB.reset()

    def test_long_pause_lands_on_closed_pose(self):
        ditto_mouth, sources, driving, closed, weights, settings, smile, make = self._setup_pair()
        _kp, _d0, exps, _prepared = self._run_smooth(
            ditto_mouth, sources, driving, closed, weights, settings, smile, make(), 0.6
        )
        closed_lips = np.asarray(closed).reshape(21, 3)[list(DITTO_LIP_KEYPOINT_INDICES)]
        # Frames 10..12 sit inside the pause, away from the eased edges.
        for idx in (10, 11, 12):
            lips = np.asarray(exps[idx]).reshape(21, 3)[list(DITTO_LIP_KEYPOINT_INDICES)]
            np.testing.assert_allclose(lips, closed_lips, atol=1e-5)
        ditto_mouth.JOB.reset()

    def test_non_lip_and_pose_match_main_at_strength(self):
        import faithful_motion_stitch as fms

        ditto_mouth, sources, driving, closed, weights, settings, smile, make = self._setup_pair()
        main_pose = []
        smooth_pose = []
        hooked_transform = fms.transform_keypoint

        def record(bucket):
            def wrapped(kp_info):
                bucket.append(
                    {
                        "pitch": np.array(kp_info["pitch"], copy=True),
                        "yaw": np.array(kp_info["yaw"], copy=True),
                        "roll": np.array(kp_info["roll"], copy=True),
                        "exp": np.array(kp_info["exp"], copy=True),
                    }
                )
                return hooked_transform(kp_info)

            return wrapped

        fms.transform_keypoint = record(main_pose)
        try:
            main_kp, main_d0 = self._run_main(
                ditto_mouth, sources, driving, closed, weights, settings, smile, make()
            )
        finally:
            fms.transform_keypoint = hooked_transform
        fms.transform_keypoint = record(smooth_pose)
        try:
            smooth_kp, smooth_d0, _exps, _prepared = self._run_smooth(
                ditto_mouth, sources, driving, closed, weights, settings, smile, make(), 0.6
            )
        finally:
            fms.transform_keypoint = hooked_transform

        # transform is called for source and driving; keep the driving calls.
        main_drv = main_pose[1::2]
        smooth_drv = smooth_pose[1::2]
        self.assertEqual(len(main_drv), len(sources))
        self.assertEqual(len(smooth_drv), len(sources))
        for a, b in zip(main_drv, smooth_drv):
            for key in ("pitch", "yaw", "roll"):
                np.testing.assert_allclose(a[key], b[key], atol=0, rtol=0)
            np.testing.assert_allclose(
                np.asarray(a["exp"]).reshape(21, 3)[list(NON_LIP)],
                np.asarray(b["exp"]).reshape(21, 3)[list(NON_LIP)],
                atol=0,
                rtol=0,
            )
        for key in ("exp", "pitch", "yaw", "roll"):
            np.testing.assert_allclose(main_d0[key], smooth_d0[key], atol=0, rtol=0)
        for a, b in zip(main_kp, smooth_kp):
            np.testing.assert_allclose(
                np.asarray(a).reshape(21, 3)[list(NON_LIP)],
                np.asarray(b).reshape(21, 3)[list(NON_LIP)],
                atol=1e-5,
            )
        ditto_mouth.JOB.reset()


class LiveModeReleaseTests(unittest.TestCase):
    def test_live_mode_is_visible_before_worker_release(self):
        import inspect
        import queue
        import threading
        import time

        import ditto_mouth
        import handler

        source = inspect.getsource(handler.handle_live)
        configured = source[source.find("_configure_mouth_controls") :]
        mode_at = configured.find('MOUTH_JOB.smooth_mode = "live"')
        ready_at = configured.find("MOUTH_JOB.stitch_ready = True")
        self.assertGreater(mode_at, 0)
        self.assertGreater(ready_at, mode_at)

        fms = _install_faithful_motion_stitch()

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
        sdk.source_info = {"x_s_info_lst": [_frame_info(_lip_frame(0.04)) for _ in range(8)]}
        stitch = fms.MotionStitch({"net": lambda x_s, x_d: x_d})
        stitch.setup(relative_d=True, drive_eye=False, is_image_flag=False, use_d_keys={"exp": 1.0})
        sdk.motion_stitch = stitch
        settings = parse_mouth_settings({"ditto_lip_smooth": 0.6, "ditto_lip_smooth_lookahead": 2})
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.configure(settings, None, np.zeros(8, dtype=np.float32), None)
        self.assertEqual(ditto_mouth.JOB.smooth_mode, "batch")
        self.assertFalse(ditto_mouth.JOB.stitch_ready)
        for i in range(6):
            sdk.motion_stitch_queue.put([i, _frame_info(_lip_frame(0.03 + 0.01 * i)), {}])
        thread = threading.Thread(target=sdk._motion_stitch_worker)
        thread.start()
        time.sleep(0.05)
        self.assertTrue(sdk.warp_f3d_queue.empty())
        ditto_mouth.JOB.smooth_mode = "live"
        ditto_mouth.JOB.stitch_ready = True
        deadline = time.time() + 2.0
        got = None
        while time.time() < deadline:
            try:
                got = sdk.warp_f3d_queue.get(timeout=0.05)
                break
            except queue.Empty:
                continue
        sdk.stop_event.set()
        sdk.motion_stitch_queue.put(None)
        thread.join(timeout=2)
        ditto_mouth.JOB.reset()
        self.assertIsNotNone(got)
        self.assertEqual(got[0], 0)


class CornerHoldAndOffsetTests(unittest.TestCase):
    def _closed(self):
        return _lip_frame(0.0)

    def _open(self, amount=0.08, corner_y=0.02):
        exp = _lip_frame(amount)
        kps = exp.reshape(21, 3)
        kps[14, 1] = corner_y
        kps[20, 1] = corner_y
        kps[14, 0] = -0.04
        kps[20, 0] = 0.04
        kps[17, 2] = 0.01
        return exp

    def test_new_keys_off_match_previous_controls(self):
        driving = self._open()
        closed = self._closed()
        base = apply_mouth_controls(
            driving, closed, open_scale=0.9, pause_weight=0.4, lower_lip_raise=0.5
        )
        same = apply_mouth_controls(
            driving,
            closed,
            open_scale=0.9,
            pause_weight=0.4,
            lower_lip_raise=0.5,
            corner_hold=0.0,
            lip_offsets={},
        )
        np.testing.assert_array_equal(base, same)
        settings = parse_mouth_settings({})
        self.assertFalse(settings["requested"])
        self.assertEqual(settings["ditto_corner_hold"], 0.0)
        self.assertEqual(settings["ditto_lip_offsets"], {})
        smoothed = smooth_lip_sequence([base, same], strength=0.0, radius=3)
        np.testing.assert_array_equal(smoothed[0], base)

    def test_corner_hold_alone_is_requested(self):
        settings = parse_mouth_settings({"ditto_corner_hold": 0.7})
        self.assertTrue(settings["requested"])
        offsets = parse_mouth_settings({"ditto_lip_offsets": {"17": [0.0, 0.01, 0.0]}})
        self.assertTrue(offsets["requested"])
        zero = parse_mouth_settings({"ditto_corner_hold": 0.0, "ditto_lip_offsets": {"17": [0, 0, 0]}})
        self.assertFalse(zero["requested"])

    def test_corner_hold_leaves_other_keypoints_and_axes(self):
        from ditto_mouth import CornerHoldState

        closed = self._closed()
        state = CornerHoldState()
        first = self._open(corner_y=0.03)
        apply_mouth_controls(first, closed, corner_hold=1.0, corner_state=state)
        driving = self._open(corner_y=-0.01)
        out = apply_mouth_controls(driving, closed, corner_hold=1.0, corner_state=state)
        src = driving.reshape(21, 3)
        got = out.reshape(21, 3)
        np.testing.assert_array_equal(got[list(NON_LIP)], src[list(NON_LIP)])
        for idx in DITTO_LIP_KEYPOINT_INDICES:
            self.assertEqual(float(got[idx, 0]), float(src[idx, 0]))
            self.assertEqual(float(got[idx, 2]), float(src[idx, 2]))
            if idx not in (14, 20):
                self.assertEqual(float(got[idx, 1]), float(src[idx, 1]))
        self.assertNotEqual(float(got[14, 1]), float(src[14, 1]))

    def test_non_corner_lips_reach_closed_on_long_pause(self):
        from ditto_mouth import CornerHoldState

        closed = self._closed()
        state = CornerHoldState()
        speaking = self._open(corner_y=0.03)
        apply_mouth_controls(speaking, closed, pause_weight=0.0, corner_hold=1.0, corner_state=state)
        paused = apply_mouth_controls(
            speaking, closed, pause_weight=1.0, corner_hold=1.0, corner_state=state
        )
        got = paused.reshape(21, 3)
        ref = closed.reshape(21, 3)
        for idx in DITTO_LIP_KEYPOINT_INDICES:
            if idx in (14, 20):
                np.testing.assert_allclose(got[idx, [0, 2]], ref[idx, [0, 2]], atol=1e-6)
                continue
            np.testing.assert_allclose(got[idx], ref[idx], atol=1e-6)

    def test_corner_y_stays_near_baseline_through_close_and_open(self):
        from ditto_mouth import CornerHoldState

        closed = self._closed()
        state = CornerHoldState()
        baseline_y = 0.03
        apply_mouth_controls(
            self._open(corner_y=baseline_y), closed, corner_hold=1.0, corner_state=state
        )
        held = []
        for weight, corner_y in ((0.0, 0.03), (1.0, -0.02), (1.0, -0.02), (0.0, 0.025)):
            out = apply_mouth_controls(
                self._open(corner_y=corner_y),
                closed,
                pause_weight=weight,
                corner_hold=1.0,
                corner_state=state,
            )
            held.append(float(out.reshape(21, 3)[14, 1]))
        for value in held:
            self.assertLess(abs(value - baseline_y), 0.01)

    def test_first_frame_has_no_corner_jump(self):
        from ditto_mouth import CornerHoldState

        driving = self._open(corner_y=0.04)
        closed = self._closed()
        state = CornerHoldState()
        plain = apply_mouth_controls(driving, closed, open_scale=0.8)
        held = apply_mouth_controls(
            driving, closed, open_scale=0.8, corner_hold=1.0, corner_state=state
        )
        np.testing.assert_array_equal(plain, held)

    def test_corner_state_resets_between_jobs(self):
        import ditto_mouth

        closed = self._closed()
        settings = parse_mouth_settings({"ditto_corner_hold": 1.0, "ditto_pause_close": 1.0})
        ditto_mouth.JOB.reset()
        ditto_mouth.JOB.configure(settings, closed, np.zeros(2, dtype=np.float32), "test")
        first = {"exp": self._open(corner_y=0.04)}
        ditto_mouth.JOB.apply_to_driving_info(first, 0)
        ditto_mouth.JOB.reset()
        self.assertFalse(ditto_mouth.JOB.corner_state.ready)
        ditto_mouth.JOB.configure(settings, closed, np.zeros(2, dtype=np.float32), "test")
        again = {"exp": self._open(corner_y=-0.03)}
        plain = apply_mouth_controls(again["exp"], closed)
        ditto_mouth.JOB.apply_to_driving_info(again, 0)
        np.testing.assert_array_equal(again["exp"], plain)
        ditto_mouth.JOB.reset()

    def test_batch_and_live_corner_hold_agree(self):
        from ditto_mouth import CornerHoldState

        closed = self._closed()
        frames = [self._open(corner_y=0.01 * i) for i in range(6)]
        weights = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]

        def run(chunks):
            state = CornerHoldState()
            out = []
            for start, end in chunks:
                for i in range(start, end):
                    out.append(
                        apply_mouth_controls(
                            frames[i],
                            closed,
                            pause_weight=weights[i],
                            corner_hold=0.8,
                            corner_window_ms=800,
                            corner_state=state,
                        )
                    )
            return out

        batch = run([(0, 6)])
        live = run([(0, 2), (2, 4), (4, 6)])
        for a, b in zip(batch, live):
            np.testing.assert_allclose(a, b, atol=0, rtol=0)

    def test_corner_and_offset_validation(self):
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_corner_hold": 1.2})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_corner_hold": 0.5, "ditto_corner_keypoints": [3]})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_corner_hold_window_ms": 10})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lip_offsets": {"3": [0, 0, 0]}})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lip_offsets": {"17": [0.2, 0, 0]}})
        with self.assertRaises(ValueError):
            parse_mouth_settings({"ditto_lip_offsets": {"17": [0, float("nan"), 0]}})
        parsed = parse_mouth_settings({"ditto_lip_offsets": '{"19": [0.01, -0.02, 0.005]}'})
        self.assertEqual(parsed["ditto_lip_offsets"]["19"], [0.01, -0.02, 0.005])

    def test_offsets_are_zero_when_closed_or_fully_paused(self):
        closed = self._closed()
        offsets = {"17": [0.01, 0.02, 0.005]}
        closed_out = apply_mouth_controls(closed, closed, lip_offsets=offsets, pause_weight=0.0)
        np.testing.assert_array_equal(closed_out, closed)
        speaking = self._open()
        paused = apply_mouth_controls(speaking, closed, lip_offsets=offsets, pause_weight=1.0)
        plain = apply_mouth_controls(speaking, closed, pause_weight=1.0)
        np.testing.assert_array_equal(paused, plain)
        opened = apply_mouth_controls(speaking, closed, lip_offsets=offsets, pause_weight=0.0)
        self.assertFalse(np.array_equal(opened, speaking))


if __name__ == "__main__":
    unittest.main()
