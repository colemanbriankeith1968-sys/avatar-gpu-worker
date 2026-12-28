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
    apply_putback_mask,
    build_ditto_lower_face_mask,
    likeness_setup_kwargs,
    snapshot_default_mask,
)
from models import JobInput  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
