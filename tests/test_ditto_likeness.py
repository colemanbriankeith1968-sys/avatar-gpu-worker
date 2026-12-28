"""Unit tests for Ditto likeness modes, JobInput validation, and mask switching."""
from __future__ import annotations

import base64
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ditto_likeness import (  # noqa: E402
    DITTO_LIP_KEYPOINT_INDICES,
    apply_putback_mask,
    build_ditto_lower_face_mask,
    driving_target_exp_with_neutral_lips,
    likeness_setup_kwargs,
    neutralize_source_info_lips,
    replace_lip_keypoints,
    select_neutral_lip_exp,
    snapshot_default_mask,
    x_s_info_for_driving_mix,
)
from models import JobInput  # noqa: E402


NON_LIP_KEYPOINT_INDICES = tuple(i for i in range(21) if i not in DITTO_LIP_KEYPOINT_INDICES)


def _keypoints(seed: float = 0.0) -> np.ndarray:
    base = np.arange(63, dtype=np.float32).reshape(21, 3)
    return (base + np.float32(seed)).astype(np.float32)


def _exp(shape, seed: float = 0.0) -> np.ndarray:
    kps = _keypoints(seed)
    if shape == (21, 3):
        return kps.copy()
    if shape == (1, 21, 3):
        return kps.reshape(1, 21, 3).copy()
    if shape == (1, 63):
        return kps.reshape(1, 63).copy()
    if shape == (63,):
        return kps.reshape(63).copy()
    raise ValueError(shape)


def _with_lip_y(exp: np.ndarray, y_values) -> np.ndarray:
    out = np.array(exp, copy=True)
    kps = out.reshape(-1, 21, 3)
    for i, idx in enumerate(DITTO_LIP_KEYPOINT_INDICES):
        kps[:, idx, 1] = np.float32(y_values[i])
    return out.reshape(exp.shape)


class LowerFaceMaskTests(unittest.TestCase):
    def test_mask_shape_dtype_range_and_regions(self):
        mask = build_ditto_lower_face_mask(size=512, y_start=0.51, y_end=0.59)
        self.assertEqual(mask.shape, (512, 512))
        self.assertEqual(mask.dtype, np.float32)
        self.assertTrue(mask.flags["C_CONTIGUOUS"])
        self.assertGreaterEqual(float(mask.min()), 0.0)
        self.assertLessEqual(float(mask.max()), 1.0)
        self.assertTrue(np.all(mask[0:241, :] == 0.0))
        mouth = mask[320:411, 200:312]
        self.assertGreaterEqual(float(mouth.min()), 0.95)
        self.assertTrue(np.all(mask[0, :] == 0.0))
        self.assertTrue(np.all(mask[511, :] == 0.0))
        self.assertTrue(np.all(mask[:, 0] == 0.0))
        self.assertTrue(np.all(mask[:, 511] == 0.0))


class JobInputValidationTests(unittest.TestCase):
    def test_accepts_source_video_alone(self):
        job = JobInput.from_mapping({"source_video_base64": "AAAA"})
        self.assertEqual(job.source_video_base64, "AAAA")
        self.assertIsNone(job.source_image_base64)
        self.assertEqual(job.ditto_likeness_mode, "default")
        self.assertEqual(job.ditto_mask_y_start, 0.51)
        self.assertEqual(job.ditto_mask_y_end, 0.59)
        self.assertEqual(job.ditto_pose_scale, 0.20)
        self.assertEqual(job.ditto_exp_scale, 0.90)

    def test_accepts_source_image_alone(self):
        job = JobInput.from_mapping({"source_image_base64": "BBBB"})
        self.assertEqual(job.source_image_base64, "BBBB")
        self.assertIsNone(job.source_video_base64)

    def test_rejects_neither_source(self):
        with self.assertRaises(ValueError):
            JobInput.from_mapping({"mode": "batch"})

    def test_validates_likeness_mode(self):
        job = JobInput.from_mapping(
            {"source_image_base64": "BBBB", "ditto_likeness_mode": "lower_face"}
        )
        self.assertEqual(job.ditto_likeness_mode, "lower_face")
        job = JobInput.from_mapping(
            {"source_video_base64": "AAAA", "ditto_likeness_mode": "full_tuned"}
        )
        self.assertEqual(job.ditto_likeness_mode, "full_tuned")
        with self.assertRaises(ValueError):
            JobInput.from_mapping(
                {"source_image_base64": "BBBB", "ditto_likeness_mode": "eyes_only"}
            )

    def test_image_b64_remains_backward_compatible(self):
        job = JobInput.from_mapping({"image_b64": "CCCC", "sampling_timesteps": 15})
        self.assertEqual(job.source_image_base64, "CCCC")
        applied = job.apply_to({"image_b64": "CCCC", "sampling_timesteps": 15})
        self.assertEqual(applied["image_b64"], "CCCC")
        self.assertEqual(applied["ditto_likeness_mode"], "default")
        self.assertFalse(job.neutralize_source_lips)
        self.assertIsNone(job.neutral_mouth_image_base64)
        self.assertFalse(applied["neutralize_source_lips"])

    def test_accepts_neutralize_source_lips_and_neutral_mouth_image(self):
        job = JobInput.from_mapping(
            {
                "source_video_base64": "AAAA",
                "neutralize_source_lips": True,
                "neutral_mouth_image_base64": "POSTER",
            }
        )
        self.assertTrue(job.neutralize_source_lips)
        self.assertEqual(job.neutral_mouth_image_base64, "POSTER")
        applied = job.apply_to(
            {
                "source_video_base64": "AAAA",
                "neutralize_source_lips": True,
                "neutral_mouth_image_base64": "POSTER",
            }
        )
        self.assertTrue(applied["neutralize_source_lips"])
        self.assertEqual(applied["neutral_mouth_image_base64"], "POSTER")
        default_job = JobInput.from_mapping({"source_video_base64": "AAAA"})
        self.assertFalse(default_job.neutralize_source_lips)


class MaskSwitchingTests(unittest.TestCase):
    def _sdk(self, mask: np.ndarray):
        inner = SimpleNamespace(mask_ori_float=np.ascontiguousarray(mask.copy()))
        proxy = SimpleNamespace(_inner=inner, mask_ori_float=inner.mask_ori_float)
        return SimpleNamespace(putback=inner), inner

    def test_lower_face_then_default_and_full_tuned_restore_original_mask(self):
        original = np.linspace(0, 1, 512 * 512, dtype=np.float32).reshape(512, 512)
        original = np.ascontiguousarray(original)
        sdk, putback = self._sdk(original)
        saved = snapshot_default_mask(sdk)
        np.testing.assert_array_equal(saved, original)

        apply_putback_mask(sdk, {"ditto_likeness_mode": "lower_face"}, saved)
        self.assertEqual(putback.mask_ori_float.shape, (512, 512))
        self.assertFalse(np.array_equal(putback.mask_ori_float, original))
        self.assertTrue(np.all(putback.mask_ori_float[0:241, :] == 0.0))

        apply_putback_mask(sdk, {"ditto_likeness_mode": "default"}, saved)
        np.testing.assert_array_equal(putback.mask_ori_float, original)

        apply_putback_mask(sdk, {"ditto_likeness_mode": "lower_face"}, saved)
        apply_putback_mask(sdk, {"ditto_likeness_mode": "full_tuned"}, saved)
        np.testing.assert_array_equal(putback.mask_ori_float, original)

    def test_timing_proxy_putback_mask_is_updated_on_inner(self):
        original = np.ones((512, 512), dtype=np.float32)
        inner = SimpleNamespace(mask_ori_float=original.copy())

        class Proxy:
            def __init__(self, wrapped):
                self._inner = wrapped

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def __setattr__(self, name, value):
                if name == "_inner":
                    object.__setattr__(self, name, value)
                    return
                setattr(self._inner, name, value)

        sdk = SimpleNamespace(putback=Proxy(inner))
        saved = snapshot_default_mask(sdk)
        apply_putback_mask(sdk, {"ditto_likeness_mode": "lower_face"}, saved)
        self.assertFalse(np.array_equal(inner.mask_ori_float, original))
        apply_putback_mask(sdk, {"ditto_likeness_mode": "default"}, saved)
        np.testing.assert_array_equal(inner.mask_ori_float, original)


class LikenessSetupKwargsTests(unittest.TestCase):
    def test_default_leaves_setup_kwargs_unchanged(self):
        self.assertEqual(likeness_setup_kwargs({"ditto_likeness_mode": "default"}), {})

    def test_lower_face_keeps_source_head_pose(self):
        kwargs = likeness_setup_kwargs({"ditto_likeness_mode": "lower_face"})
        self.assertEqual(kwargs["drive_eye"], False)
        self.assertEqual(kwargs["relative_d"], True)
        self.assertEqual(kwargs["flag_stitching"], True)
        self.assertEqual(kwargs["use_d_keys"], ("exp",))

    def test_full_tuned_scales_pose_and_expression(self):
        kwargs = likeness_setup_kwargs(
            {
                "ditto_likeness_mode": "full_tuned",
                "ditto_pose_scale": 0.20,
                "ditto_exp_scale": 0.90,
            }
        )
        self.assertEqual(
            kwargs["use_d_keys"],
            {"exp": 0.90, "pitch": 0.20, "yaw": 0.20, "roll": 0.20, "t": 0.0},
        )


class SourceInfoCacheTests(unittest.TestCase):
    def test_video_source_info_cache_copies_mutable_lists(self):
        import handler

        handler._SOURCE_INFO_CACHE.clear()
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        source_info = {
            "img_rgb_lst": [frame, frame.copy()],
            "M_c2o_lst": [np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)],
            "x_s_info_lst": [{"exp": np.ones((1, 63), dtype=np.float32)}],
            "is_image_flag": False,
        }
        calls = {"n": 0}

        def original(source_path, max_dim=1920, n_frames=-1, **kwargs):
            calls["n"] += 1
            return {
                "img_rgb_lst": list(source_info["img_rgb_lst"]),
                "M_c2o_lst": list(source_info["M_c2o_lst"]),
                "x_s_info_lst": [dict(source_info["x_s_info_lst"][0])],
                "is_image_flag": False,
            }

        sdk = SimpleNamespace(avatar_registrar=original)
        handler._wrap_avatar_registrar(sdk)

        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "source.mp4"
            video.write_bytes(b"fake-mp4-bytes")
            first = sdk.avatar_registrar(str(video), max_dim=1920, n_frames=-1)
            first["img_rgb_lst"].append(frame)
            first["x_s_info_lst"][0]["exp"] = np.zeros((1, 63), dtype=np.float32)
            second = sdk.avatar_registrar(str(video), max_dim=1920, n_frames=-1)

        self.assertEqual(calls["n"], 1)
        self.assertEqual(len(second["img_rgb_lst"]), 2)
        np.testing.assert_array_equal(second["x_s_info_lst"][0]["exp"], np.ones((1, 63), dtype=np.float32))
        self.assertIsNot(second["img_rgb_lst"], first["img_rgb_lst"])


class HandlerVideoSourceTests(unittest.TestCase):
    def test_batch_passes_decoded_mp4_to_ditto(self):
        import handler

        seen = {}

        def fake_ditto(face, audio, out, inp=None):
            seen["face"] = Path(face)
            seen["suffix"] = Path(face).suffix
            seen["mode"] = (inp or {}).get("ditto_likeness_mode")
            Path(out).write_bytes(b"ditto-mp4")
            return {
                "setup_ms": 1,
                "audio_load_ms": 1,
                "run_ms": 1,
                "close_ms": 1,
                "mux_ms": 1,
                "face_cache_hit": False,
                "encoder": "ultrafast",
                "frames_generated": 4,
                "ditto_likeness_mode": (inp or {}).get("ditto_likeness_mode") or "default",
                "source_kind": "video",
            }

        video_b64 = base64.b64encode(b"fake-idle-smooth-mp4").decode("ascii")
        audio_b64 = base64.b64encode(b"RIFF....WAVEfmt ").decode("ascii")
        with mock.patch.object(handler, "load_backend"), mock.patch.object(
            handler, "run_ditto_batch", side_effect=fake_ditto
        ):
            payload = list(
                handler.handler(
                    {
                        "input": {
                            "mode": "batch",
                            "source_video_base64": video_b64,
                            "audio_b64": audio_b64,
                            "ditto_likeness_mode": "lower_face",
                            "return_video_base64": False,
                        }
                    }
                )
            )[0]
        self.assertEqual(seen["suffix"], ".mp4")
        self.assertEqual(seen["mode"], "lower_face")
        self.assertEqual(payload["ditto_likeness_mode"], "lower_face")
        self.assertEqual(payload["telemetry"]["ditto_likeness_mode"], "lower_face")
        self.assertEqual(payload["telemetry"]["source_kind"], "video")
        self.assertFalse(payload["neutralize_source_lips"])
        self.assertFalse(payload["telemetry"]["neutralize_source_lips"])

    def test_batch_echoes_neutralize_source_lips(self):
        import handler

        def fake_ditto(face, audio, out, inp=None):
            Path(out).write_bytes(b"ditto-mp4")
            return {
                "setup_ms": 1,
                "audio_load_ms": 1,
                "run_ms": 1,
                "close_ms": 1,
                "mux_ms": 1,
                "face_cache_hit": False,
                "encoder": "ultrafast",
                "frames_generated": 4,
                "ditto_likeness_mode": "default",
                "source_kind": "video",
                "neutralize_source_lips": bool((inp or {}).get("neutralize_source_lips")),
            }

        video_b64 = base64.b64encode(b"fake-talking-smooth-mp4").decode("ascii")
        audio_b64 = base64.b64encode(b"RIFF....WAVEfmt ").decode("ascii")
        with mock.patch.object(handler, "load_backend"), mock.patch.object(
            handler, "run_ditto_batch", side_effect=fake_ditto
        ):
            payload = list(
                handler.handler(
                    {
                        "input": {
                            "mode": "batch",
                            "source_video_base64": video_b64,
                            "audio_b64": audio_b64,
                            "neutralize_source_lips": True,
                            "return_video_base64": False,
                        }
                    }
                )
            )[0]
        self.assertTrue(payload["neutralize_source_lips"])
        self.assertTrue(payload["telemetry"]["neutralize_source_lips"])


class NeutralizeSourceLipsTests(unittest.TestCase):
    def test_lip_indices_match_ditto_motion_stitch(self):
        self.assertEqual(DITTO_LIP_KEYPOINT_INDICES, (6, 12, 14, 17, 19, 20))
        self.assertEqual(len(NON_LIP_KEYPOINT_INDICES), 15)

    def _assert_only_lips_replaced(self, original: np.ndarray, neutralized: np.ndarray, neutral: np.ndarray):
        self.assertEqual(neutralized.shape, original.shape)
        self.assertEqual(neutralized.dtype, original.dtype)
        orig_kps = original.reshape(-1, 21, 3)
        neu_kps = neutralized.reshape(-1, 21, 3)
        ref_kps = neutral.reshape(-1, 21, 3)
        np.testing.assert_array_equal(neu_kps[:, list(DITTO_LIP_KEYPOINT_INDICES), :], ref_kps[:, list(DITTO_LIP_KEYPOINT_INDICES), :])
        np.testing.assert_array_equal(
            neu_kps[:, list(NON_LIP_KEYPOINT_INDICES), :],
            orig_kps[:, list(NON_LIP_KEYPOINT_INDICES), :],
        )

    def test_flattened_and_keypoint_shapes_preserve_dtype_without_mutating(self):
        for shape in ((1, 63), (1, 21, 3), (21, 3)):
            original = _exp(shape, seed=1.0)
            neutral = _exp(shape, seed=50.0)
            original_copy = original.copy()
            replaced = replace_lip_keypoints(original, neutral)
            self._assert_only_lips_replaced(original, replaced, neutral)
            np.testing.assert_array_equal(original, original_copy)
            self.assertIsNot(replaced, original)

            source_info = {
                "x_s_info_lst": [
                    {"exp": original, "kp": np.ones((1, 63), dtype=np.float32)},
                    {"exp": _exp(shape, seed=3.0), "kp": np.ones((1, 63), dtype=np.float32)},
                ],
                "f_s_lst": ["frame0", "frame1"],
                "is_image_flag": False,
            }
            cached_exp = source_info["x_s_info_lst"][0]["exp"]
            neutralized_info = neutralize_source_info_lips(source_info, neutral_exp=neutral)
            self.assertIsNot(neutralized_info, source_info)
            self.assertIsNot(neutralized_info["x_s_info_lst"], source_info["x_s_info_lst"])
            self.assertIsNot(neutralized_info["x_s_info_lst"][0], source_info["x_s_info_lst"][0])
            self.assertIs(neutralized_info["f_s_lst"], source_info["f_s_lst"])
            np.testing.assert_array_equal(cached_exp, original_copy)
            self._assert_only_lips_replaced(
                source_info["x_s_info_lst"][0]["exp"],
                neutralized_info["x_s_info_lst"][0]["exp"],
                neutral,
            )

    def test_fallback_selects_most_closed_mouth_frame(self):
        open_exp = _with_lip_y(_exp((1, 63), seed=1.0), [0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
        closed_exp = _with_lip_y(_exp((1, 63), seed=2.0), [0.10, 0.11, 0.10, 0.12, 0.11, 0.10])
        mid_exp = _with_lip_y(_exp((1, 63), seed=3.0), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        frames = [{"exp": open_exp}, {"exp": closed_exp}, {"exp": mid_exp}]
        chosen = select_neutral_lip_exp(frames)
        np.testing.assert_array_equal(chosen, closed_exp)
        source_info = {"x_s_info_lst": frames, "f_s_lst": [0, 1, 2]}
        neutralized = neutralize_source_info_lips(source_info)
        for original, frame in zip(frames, neutralized["x_s_info_lst"]):
            self._assert_only_lips_replaced(original["exp"], frame["exp"], closed_exp)
        np.testing.assert_array_equal(frames[0]["exp"], open_exp)

    def test_driving_target_keeps_source_non_lips_and_audio_lips(self):
        talking = _exp((1, 63), seed=4.0)
        closed = _exp((1, 63), seed=80.0)
        audio = _exp((1, 63), seed=20.0)
        d0 = _exp((1, 63), seed=10.0)
        talking_before = talking.copy()
        target = driving_target_exp_with_neutral_lips(talking, audio, d0, closed)
        np.testing.assert_array_equal(talking, talking_before)

        tgt = target.reshape(21, 3)
        src = talking.reshape(21, 3)
        neu = closed.reshape(21, 3)
        aud = audio.reshape(21, 3)
        ref = d0.reshape(21, 3)
        for idx in DITTO_LIP_KEYPOINT_INDICES:
            np.testing.assert_allclose(tgt[idx], neu[idx] + (aud[idx] - ref[idx]))
            self.assertFalse(np.allclose(tgt[idx], src[idx] + (aud[idx] - ref[idx])))
        for idx in NON_LIP_KEYPOINT_INDICES:
            np.testing.assert_array_equal(tgt[idx], src[idx])

    def test_kp_source_is_not_corrupted_when_f_s_is_per_frame(self):
        talking = _exp((1, 21, 3), seed=5.0)
        closed = _exp((1, 21, 3), seed=90.0)
        x_s_info = {
            "exp": talking,
            "kp": np.arange(63, dtype=np.float32).reshape(1, 63),
            "scale": np.array([[1.0]], dtype=np.float32),
        }
        talking_before = talking.copy()
        mix_info = x_s_info_for_driving_mix(x_s_info, closed)
        self.assertIsNot(mix_info, x_s_info)
        self.assertIs(mix_info["kp"], x_s_info["kp"])
        np.testing.assert_array_equal(x_s_info["exp"], talking_before)
        self._assert_only_lips_replaced(talking, mix_info["exp"], closed)
        # warp_f3d kp_source must keep the true talking-mouth geometry of f_s.
        np.testing.assert_array_equal(x_s_info["exp"], talking_before)

    def test_registrar_selects_closed_mouth_without_mutating_cached_source(self):
        import handler

        handler._SOURCE_INFO_CACHE.clear()
        handler._reset_neutral_lip_job_state()
        open_exp = _with_lip_y(_exp((1, 63), seed=1.0), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        closed_exp = _with_lip_y(_exp((1, 63), seed=2.0), [0.2, 0.21, 0.2, 0.19, 0.2, 0.21])
        source_info = {
            "x_s_info_lst": [{"exp": open_exp.copy()}, {"exp": closed_exp.copy()}],
            "f_s_lst": ["f0", "f1"],
            "is_image_flag": False,
        }

        def original(source_path, max_dim=1920, n_frames=-1, **kwargs):
            return {
                "x_s_info_lst": [
                    {"exp": source_info["x_s_info_lst"][0]["exp"]},
                    {"exp": source_info["x_s_info_lst"][1]["exp"]},
                ],
                "f_s_lst": list(source_info["f_s_lst"]),
                "is_image_flag": False,
            }

        sdk = SimpleNamespace(avatar_registrar=original)
        handler._wrap_avatar_registrar(sdk)
        handler._JOB_NEUTRALIZE_SOURCE_LIPS = True
        handler._JOB_NEUTRAL_EXP = None

        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "talking_smooth.mp4"
            video.write_bytes(b"fake-talking-smooth")
            result = sdk.avatar_registrar(str(video), max_dim=1920, n_frames=-1)

        np.testing.assert_array_equal(result["x_s_info_lst"][0]["exp"], open_exp)
        np.testing.assert_array_equal(result["x_s_info_lst"][1]["exp"], closed_exp)
        np.testing.assert_array_equal(handler._JOB_NEUTRAL_EXP, closed_exp)
        cached = next(iter(handler._SOURCE_INFO_CACHE.values()))
        np.testing.assert_array_equal(cached["x_s_info_lst"][0]["exp"], open_exp)
        handler._reset_neutral_lip_job_state()

    def test_warm_worker_restores_when_neutralize_source_lips_is_false(self):
        import handler

        handler._JOB_NEUTRALIZE_SOURCE_LIPS = True
        handler._JOB_NEUTRAL_EXP = _exp((1, 63), seed=7.0)
        sdk = SimpleNamespace(avatar_registrar=lambda *a, **k: {})
        enabled = handler._configure_neutral_lips(sdk, {"neutralize_source_lips": False})
        self.assertFalse(enabled)
        self.assertFalse(handler._JOB_NEUTRALIZE_SOURCE_LIPS)
        self.assertIsNone(handler._JOB_NEUTRAL_EXP)

    def test_portrait_reference_extracts_closed_mouth_exp(self):
        import handler

        closed = _exp((1, 63), seed=11.0)
        seen = {}

        def registrar(source_path, max_dim=1920, n_frames=-1, **kwargs):
            seen["path"] = source_path
            seen["n_frames"] = n_frames
            seen["bytes"] = Path(source_path).read_bytes()
            return {"x_s_info_lst": [{"exp": closed.copy()}]}

        sdk = SimpleNamespace(avatar_registrar=registrar)
        portrait = base64.b64encode(b"\x89PNG\r\nclosed-mouth").decode("ascii")
        enabled = handler._configure_neutral_lips(
            sdk,
            {
                "neutralize_source_lips": True,
                "neutral_mouth_image_base64": portrait,
            },
        )
        self.assertTrue(enabled)
        self.assertTrue(handler._JOB_NEUTRALIZE_SOURCE_LIPS)
        np.testing.assert_array_equal(handler._JOB_NEUTRAL_EXP, closed)
        self.assertEqual(seen["n_frames"], 1)
        self.assertEqual(seen["bytes"], b"\x89PNG\r\nclosed-mouth")
        handler._reset_neutral_lip_job_state()

    def test_mix_hook_neutralizes_driving_copy_only(self):
        import sys
        import types

        import handler

        talking = _exp((1, 63), seed=6.0)
        closed = _exp((1, 63), seed=60.0)
        x_s_info = {"exp": talking, "kp": np.zeros((1, 63), dtype=np.float32)}
        seen = {}

        def original_mix(x_s_info_arg, x_d_info, use_d_keys=("exp",), d0=None):
            seen["mix_exp"] = np.array(x_s_info_arg["exp"], copy=True)
            seen["mix_id"] = id(x_s_info_arg)
            return x_d_info

        fake_core = types.ModuleType("core")
        fake_atomic = types.ModuleType("core.atomic_components")
        fake_ms = types.ModuleType("core.atomic_components.motion_stitch")
        fake_ms._mix_s_d_info = original_mix
        previous = {
            name: sys.modules.get(name)
            for name in (
                "core",
                "core.atomic_components",
                "core.atomic_components.motion_stitch",
            )
        }
        sys.modules["core"] = fake_core
        sys.modules["core.atomic_components"] = fake_atomic
        sys.modules["core.atomic_components.motion_stitch"] = fake_ms

        handler._NEUTRAL_LIP_MIX_HOOKED = False
        try:
            handler._install_neutral_lip_mix_hook()
            handler._JOB_NEUTRALIZE_SOURCE_LIPS = True
            handler._JOB_NEUTRAL_EXP = closed
            fake_ms._mix_s_d_info(x_s_info, {"exp": talking.copy()})
            np.testing.assert_array_equal(x_s_info["exp"], talking)
            self.assertNotEqual(seen["mix_id"], id(x_s_info))
            mixed = seen["mix_exp"].reshape(21, 3)
            src = talking.reshape(21, 3)
            neu = closed.reshape(21, 3)
            np.testing.assert_array_equal(
                mixed[list(DITTO_LIP_KEYPOINT_INDICES)],
                neu[list(DITTO_LIP_KEYPOINT_INDICES)],
            )
            np.testing.assert_array_equal(
                mixed[list(NON_LIP_KEYPOINT_INDICES)],
                src[list(NON_LIP_KEYPOINT_INDICES)],
            )

            handler._configure_neutral_lips(SimpleNamespace(), {"neutralize_source_lips": False})
            fake_ms._mix_s_d_info(x_s_info, {"exp": talking.copy()})
            np.testing.assert_array_equal(seen["mix_exp"], talking)
            self.assertEqual(seen["mix_id"], id(x_s_info))
        finally:
            handler._reset_neutral_lip_job_state()
            handler._NEUTRAL_LIP_MIX_HOOKED = False
            for name, mod in previous.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod


if __name__ == "__main__":
    unittest.main()
