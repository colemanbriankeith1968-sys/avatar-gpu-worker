"""Local unit tests for MuseTalk 1.5 weight lookup, blending, and handler routing."""
from __future__ import annotations

import os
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

import models  # noqa: E402
import musetalk_engine  # noqa: E402


def _write_markers(root: Path) -> None:
    for marker in models.MUSETALK_MARKERS:
        path = root / marker
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"marker")


def _synthetic_landmarks(width: int = 200, height: int = 240) -> np.ndarray:
    """Build a 468-point FaceMesh stand-in with a simple oval face."""
    pts = np.zeros((468, 2), dtype=np.float32)
    cx, cy = width * 0.5, height * 0.48
    rx, ry = width * 0.28, height * 0.34
    for i in range(468):
        ang = (i / 468.0) * 2.0 * np.pi
        pts[i] = (cx + rx * np.cos(ang), cy + ry * np.sin(ang))
    pts[1] = (cx, cy - ry * 0.05)  # nose tip
    # Jaw contour left -> chin -> right, matching LOWER_FACE_JAW order.
    jaw = musetalk_engine.LOWER_FACE_JAW
    for n, idx in enumerate(jaw):
        t = n / (len(jaw) - 1)
        ang = np.pi * (1.0 - t)  # pi -> 0, left to right across the bottom
        pts[idx] = (cx + rx * np.cos(ang), cy + ry * np.sin(ang) * 0.95 + ry * 0.15)
    pts[152] = (cx, cy + ry)  # chin
    return pts


class EnsureMuseTalkTests(unittest.TestCase):
    def test_detects_volume_markers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "volume"
            cache = Path(td) / "cache"
            dest = root / "musetalk"
            _write_markers(dest)
            env = {
                "MODEL_ROOT": str(root),
                "MODEL_CACHE": str(cache),
                "ALLOW_MODEL_DOWNLOAD": "0",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                path, source, elapsed = models.ensure_musetalk()
            self.assertEqual(path, dest)
            self.assertEqual(source, "volume")
            self.assertGreaterEqual(elapsed, 0)

    def test_detects_cache_markers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "volume"
            cache = Path(td) / "cache"
            dest = cache / "musetalk"
            _write_markers(dest)
            env = {
                "MODEL_ROOT": str(root),
                "MODEL_CACHE": str(cache),
                "ALLOW_MODEL_DOWNLOAD": "0",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                path, source, _ = models.ensure_musetalk()
            self.assertEqual(path, dest)
            self.assertEqual(source, "cache")

    def test_missing_without_download_raises(self):
        with tempfile.TemporaryDirectory() as td:
            env = {
                "MODEL_ROOT": str(Path(td) / "volume"),
                "MODEL_CACHE": str(Path(td) / "cache"),
                "ALLOW_MODEL_DOWNLOAD": "0",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                with self.assertRaises(FileNotFoundError):
                    models.ensure_musetalk()

    def test_downloads_three_inference_repos(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "cache"
            env = {
                "MODEL_ROOT": str(Path(td) / "volume"),
                "MODEL_CACHE": str(cache),
                "ALLOW_MODEL_DOWNLOAD": "1",
            }
            calls = []

            def fake_download(repo_id, local_dir, allow_patterns=None):
                calls.append((repo_id, local_dir, tuple(allow_patterns or ())))
                dest = Path(local_dir)
                dest.mkdir(parents=True, exist_ok=True)
                if repo_id == "TMElyralab/MuseTalk":
                    (dest / "musetalkV15").mkdir(parents=True, exist_ok=True)
                    (dest / "musetalkV15" / "unet.pth").write_bytes(b"unet")
                    (dest / "musetalkV15" / "musetalk.json").write_text("{}", encoding="utf-8")
                elif repo_id == "stabilityai/sd-vae-ft-mse":
                    (dest / "config.json").write_text("{}", encoding="utf-8")
                    (dest / "diffusion_pytorch_model.bin").write_bytes(b"vae")
                elif repo_id == "openai/whisper-tiny":
                    (dest / "config.json").write_text("{}", encoding="utf-8")
                    (dest / "pytorch_model.bin").write_bytes(b"whisper")
                    (dest / "preprocessor_config.json").write_text("{}", encoding="utf-8")

            fake_hub = mock.Mock()
            fake_hub.snapshot_download.side_effect = fake_download
            with mock.patch.dict(os.environ, env, clear=False):
                with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                    path, source, _ = models.ensure_musetalk()
            self.assertEqual(source, "download")
            self.assertEqual(path, cache / "musetalk")
            self.assertEqual(
                [c[0] for c in calls],
                ["TMElyralab/MuseTalk", "stabilityai/sd-vae-ft-mse", "openai/whisper-tiny"],
            )
            self.assertEqual(
                calls[0][2],
                ("musetalkV15/musetalk.json", "musetalkV15/unet.pth"),
            )
            self.assertTrue((path / "sd-vae" / "config.json").is_file())
            self.assertTrue((path / "whisper" / "config.json").is_file())


class LandmarkConversionTests(unittest.TestCase):
    def test_landmarks_to_pixels_accepts_non_subscriptable_xy_objects(self):
        landmarks = [
            SimpleNamespace(x=0.25, y=0.5),
            SimpleNamespace(x=0.0, y=1.0),
        ]
        pixels = musetalk_engine.landmarks_to_pixels(landmarks, 200, 100)
        self.assertEqual(pixels.shape, (2, 2))
        self.assertEqual(pixels.dtype, np.float32)
        np.testing.assert_allclose(pixels, [[50.0, 50.0], [0.0, 100.0]])

    def test_landmarks_to_pixels_still_accepts_xy_pairs(self):
        pixels = musetalk_engine.landmarks_to_pixels([(0.25, 0.5), (0.0, 1.0)], 200, 100)
        np.testing.assert_allclose(pixels, [[50.0, 50.0], [0.0, 100.0]])


class MaskBlendTests(unittest.TestCase):
    def setUp(self):
        musetalk_engine.clear_face_cache()

    def test_lower_face_mask_leaves_eyes_and_background_untouched(self):
        height, width = 240, 200
        landmarks = _synthetic_landmarks(width, height)
        bbox = musetalk_engine.face_bbox_from_landmarks(landmarks, width, height)
        mask = musetalk_engine.build_lower_face_mask(landmarks, height, width, bbox=bbox)
        self.assertEqual(mask.shape, (height, width))
        self.assertGreater(float(mask.max()), 0.5)
        nose_y = int(landmarks[1, 1])
        self.assertTrue(np.all(mask[: max(0, nose_y - 1), :] == 0.0))
        x1, y1, x2, y2 = bbox
        outside = np.ones((height, width), dtype=bool)
        outside[y1:y2, x1:x2] = False
        self.assertTrue(np.all(mask[outside] == 0.0))
        self.assertEqual(bbox[3] - bbox[1] > 0, True)
        # Default lower-jaw margin is face-height proportional, then clamped.
        self.assertLessEqual(bbox[3], height)
        legacy = musetalk_engine.face_bbox_from_landmarks(
            landmarks, width, height, extra_margin=10
        )
        self.assertGreaterEqual(legacy[3], bbox[3])

    def test_paste_back_preserves_unmasked_pixels(self):
        height, width = 240, 200
        orig = np.zeros((height, width, 3), dtype=np.uint8)
        orig[:] = (10, 20, 30)
        orig[40:80, 40:80] = (200, 10, 10)  # eye region
        landmarks = _synthetic_landmarks(width, height)
        bbox = musetalk_engine.face_bbox_from_landmarks(landmarks, width, height)
        mask = musetalk_engine.build_lower_face_mask(landmarks, height, width, bbox=bbox)
        decoded = np.full((256, 256, 3), 90, dtype=np.uint8)
        blended = musetalk_engine.blend_decoded_face(orig, decoded, bbox, mask)
        untouched = mask <= 0.0
        np.testing.assert_array_equal(blended[untouched], orig[untouched])
        np.testing.assert_array_equal(blended[40:80, 40:80], orig[40:80, 40:80])
        self.assertFalse(np.array_equal(blended, orig))

    def test_face_cache_is_bounded_and_reports_hits(self):
        musetalk_engine.clear_face_cache()
        for i in range(musetalk_engine.FACE_CACHE_MAX + 3):
            musetalk_engine.put_cached_face(f"k{i}", {"i": i})
        self.assertEqual(len(musetalk_engine._FACE_CACHE), musetalk_engine.FACE_CACHE_MAX)
        self.assertIsNone(musetalk_engine.get_cached_face("k0"))
        hit = musetalk_engine.get_cached_face(f"k{musetalk_engine.FACE_CACHE_MAX + 2}")
        self.assertIsNotNone(hit)
        self.assertEqual(hit["i"], musetalk_engine.FACE_CACHE_MAX + 2)


def _full_body_portrait_landmarks() -> np.ndarray:
    """468-point stand-in for a 480x640 full-body portrait with a ~90px face."""
    pts = np.zeros((468, 2), dtype=np.float32)
    cx = 240.0
    top, bot = 80.0, 170.0
    left, right = 195.0, 285.0
    pts[:] = (cx, 125.0)
    pts[0] = (left, top)
    pts[2] = (right, bot)
    pts[10] = (cx, top)
    pts[1] = (cx, 128.0)  # nose tip
    pts[152] = (cx, bot)  # chin
    jaw = musetalk_engine.LOWER_FACE_JAW
    for n, idx in enumerate(jaw):
        t = n / (len(jaw) - 1)
        ang = np.pi * (1.0 - t)
        pts[idx] = (cx + 45.0 * np.cos(ang), 120.0 + 50.0 * np.sin(ang))
    pts[152] = (cx, bot)
    pts[234] = (left, 120.0)
    pts[454] = (right, 120.0)
    return pts


class FullBodyMaskRegressionTests(unittest.TestCase):
    def test_full_body_90px_face_keeps_mouth_solid_and_eyes_clear(self):
        height, width = 640, 480
        landmarks = _full_body_portrait_landmarks()
        self.assertAlmostEqual(float(landmarks[:, 1].min()), 80.0)
        self.assertAlmostEqual(float(landmarks[:, 1].max()), 170.0)
        self.assertAlmostEqual(float(landmarks[1, 1]), 128.0)
        bbox = musetalk_engine.face_bbox_from_landmarks(landmarks, width, height)
        mask = musetalk_engine.build_lower_face_mask(landmarks, height, width, bbox=bbox)
        # Upper lip y=140 through chin-side mouth y=155 must stay fully opaque.
        mouth = mask[140:155, 220:260]
        self.assertGreaterEqual(float(mouth.min()), 0.99)
        self.assertTrue(np.all(mask[110, :] == 0.0))
        self.assertTrue(np.all(mask[:129, :] == 0.0))
        x1, y1, x2, y2 = bbox
        outside = np.ones((height, width), dtype=bool)
        outside[y1:y2, x1:x2] = False
        self.assertTrue(np.all(mask[outside] == 0.0))
        # Face-relative kernel is ~7px on a 90px face, never the old 51px frame blur.
        row = mask[146]
        nonzero = np.where(row > 0.0)[0]
        solid = np.where(row >= 0.99)[0]
        self.assertGreater(len(nonzero), 0)
        self.assertGreater(len(solid), 0)
        left_feather = int(solid[0] - nonzero[0])
        right_feather = int(nonzero[-1] - solid[-1])
        self.assertLessEqual(left_feather, 16)
        self.assertLessEqual(right_feather, 16)
        self.assertLess(left_feather, 25)
        chin_col = mask[:, 240]
        chin_nz = np.where(chin_col > 0.0)[0]
        chin_solid = np.where(chin_col >= 0.99)[0]
        self.assertLessEqual(int(chin_nz[-1] - chin_solid[-1]), 16)

    def test_tensor_roi_blend_matches_cpu_blend_and_preserves_outside_bbox(self):
        import torch

        height, width = 640, 480
        orig = np.zeros((height, width, 3), dtype=np.uint8)
        orig[:] = (12, 34, 56)
        orig[100:120, 220:260] = (200, 10, 10)
        landmarks = _full_body_portrait_landmarks()
        bbox = musetalk_engine.face_bbox_from_landmarks(landmarks, width, height)
        mask = musetalk_engine.build_lower_face_mask(landmarks, height, width, bbox=bbox)
        decoded = np.full((256, 256, 3), 90, dtype=np.uint8)
        cpu = musetalk_engine.blend_decoded_face(orig, decoded, bbox, mask)

        x1, y1, x2, y2 = bbox
        decoded_t = torch.from_numpy(decoded).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
        orig_roi, alpha = musetalk_engine.cache_face_blend_tensors(
            orig, mask, bbox, device=torch.device("cpu")
        )
        roi = musetalk_engine.blend_decoded_faces_tensor(
            decoded_t, orig_roi, alpha, (y2 - y1, x2 - x1)
        )[0].cpu().numpy()
        tensor_out = orig.copy()
        tensor_out[y1:y2, x1:x2] = roi
        untouched = mask <= 0.0
        np.testing.assert_array_equal(tensor_out[untouched], orig[untouched])
        outside = np.ones((height, width), dtype=bool)
        outside[y1:y2, x1:x2] = False
        np.testing.assert_array_equal(tensor_out[outside], orig[outside])
        np.testing.assert_array_equal(cpu[outside], orig[outside])
        np.testing.assert_allclose(tensor_out.astype(np.int16), cpu.astype(np.int16), atol=1)


class HandlerDispatchTests(unittest.TestCase):
    def setUp(self):
        import handler

        self.handler = handler
        self._orig_state = dict(handler._STATE)
        self._orig_musetalk = dict(handler._MUSETALK)

    def tearDown(self):
        self.handler._STATE.clear()
        self.handler._STATE.update(self._orig_state)
        self.handler._MUSETALK.clear()
        self.handler._MUSETALK.update(self._orig_musetalk)

    def test_resolve_backend_defaults_and_override(self):
        self.assertEqual(self.handler._resolve_backend({}), self.handler.BACKEND)
        self.assertEqual(self.handler._resolve_backend({"backend": "musetalk"}), "musetalk")
        self.assertEqual(self.handler._resolve_backend({"backend": "DITTO"}), "ditto")
        with self.assertRaises(ValueError):
            self.handler._resolve_backend({"backend": "other"})

    def test_health_musetalk_lazy_loads_without_dropping_ditto_fields(self):
        loaded = []

        def fake_load(backend=None):
            loaded.append(backend)
            if backend == "musetalk":
                self.handler._MUSETALK["ready"] = True
                self.handler._MUSETALK["weights_source"] = "cache"
                self.handler._MUSETALK["load_ms"] = 12
                self.handler._MUSETALK["error"] = None

        with mock.patch.object(self.handler, "load_backend", side_effect=fake_load):
            out = list(self.handler.handler({"input": {"mode": "health", "backend": "musetalk"}}))
        self.assertEqual(loaded, ["musetalk"])
        self.assertEqual(out[0]["backend"], "musetalk")
        self.assertTrue(out[0]["ready"])
        self.assertEqual(out[0]["runtime"], "musetalk")

    def test_batch_backend_musetalk_dispatch(self):
        png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf"
            b"\xc0\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        import base64

        seen = {}

        def fake_load(backend=None):
            seen["loaded"] = backend
            self.handler._MUSETALK["engine"] = object()
            self.handler._MUSETALK["ready"] = True
            self.handler._MUSETALK["load_ms"] = 5
            self.handler._MUSETALK["weights_source"] = "cache"

        def fake_run(face, audio, out, inp=None):
            seen["backend"] = (inp or {}).get("backend")
            seen["batch_size"] = (inp or {}).get("batch_size")
            Path(out).write_bytes(b"fake-mp4")
            return {
                "setup_ms": 1,
                "audio_ms": 2,
                "unet_ms": 3,
                "vae_decode_ms": 4,
                "blend_ms": 5,
                "writer_ms": 6,
                "mux_ms": 7,
                "face_cache_hit": False,
                "frames_generated": 8,
                "batch_size": 16,
                "encoder": "ultrafast",
            }

        with mock.patch.object(self.handler, "load_backend", side_effect=fake_load), mock.patch.object(
            self.handler, "run_musetalk_batch", side_effect=fake_run
        ), mock.patch.object(self.handler, "run_ditto_batch") as ditto_run:
            payload = list(
                self.handler.handler(
                    {
                        "input": {
                            "mode": "batch",
                            "backend": "musetalk",
                            "batch_size": 16,
                            "image_b64": base64.b64encode(png).decode("ascii"),
                            "audio_b64": base64.b64encode(b"RIFF....WAVEfmt ").decode("ascii"),
                        }
                    }
                )
            )[0]
        ditto_run.assert_not_called()
        self.assertEqual(seen["loaded"], "musetalk")
        self.assertEqual(payload["mode"], "batch")
        self.assertEqual(payload["telemetry"]["backend"], "musetalk")
        self.assertEqual(payload["telemetry"]["unet_ms"], 3)
        self.assertEqual(payload["telemetry"]["batch_size"], 16)
        self.assertTrue(payload["mp4_b64"])
        self.assertEqual(payload["video_base64"], payload["mp4_b64"])
        self.assertEqual(payload["video_bytes"], len(b"fake-mp4"))

    def test_batch_skips_video_base64_when_return_video_base64_false(self):
        png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf"
            b"\xc0\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        import base64

        def fake_load(backend=None):
            self.handler._MUSETALK["engine"] = object()
            self.handler._MUSETALK["ready"] = True
            self.handler._MUSETALK["load_ms"] = 5
            self.handler._MUSETALK["weights_source"] = "cache"

        def fake_run(face, audio, out, inp=None):
            Path(out).write_bytes(b"fake-mp4-bytes")
            return {
                "setup_ms": 1,
                "audio_ms": 2,
                "unet_ms": 3,
                "vae_decode_ms": 4,
                "blend_ms": 5,
                "writer_ms": 6,
                "mux_ms": 7,
                "face_cache_hit": True,
                "frames_generated": 8,
                "batch_size": 16,
                "encoder": "ultrafast",
            }

        with mock.patch.object(self.handler, "load_backend", side_effect=fake_load), mock.patch.object(
            self.handler, "run_musetalk_batch", side_effect=fake_run
        ):
            payload = list(
                self.handler.handler(
                    {
                        "input": {
                            "mode": "batch",
                            "backend": "musetalk",
                            "return_video_base64": False,
                            "image_b64": base64.b64encode(png).decode("ascii"),
                            "audio_b64": base64.b64encode(b"RIFF....WAVEfmt ").decode("ascii"),
                        }
                    }
                )
            )[0]
        self.assertEqual(payload["video_bytes"], len(b"fake-mp4-bytes"))
        self.assertNotIn("video_base64", payload)
        self.assertEqual(payload["mp4_b64"], "")

    def test_batch_default_still_uses_ditto(self):
        png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf"
            b"\xc0\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        import base64

        def fake_ditto(face, audio, out, inp=None):
            Path(out).write_bytes(b"ditto-mp4")
            return {
                "setup_ms": 1,
                "audio_load_ms": 1,
                "run_ms": 1,
                "close_ms": 1,
                "mux_ms": 1,
                "face_cache_hit": True,
                "encoder": "ultrafast",
                "frames_generated": 4,
            }

        with mock.patch.object(self.handler, "load_backend"), mock.patch.object(
            self.handler, "run_ditto_batch", side_effect=fake_ditto
        ) as ditto_run, mock.patch.object(self.handler, "run_musetalk_batch") as mt_run:
            payload = list(
                self.handler.handler(
                    {
                        "input": {
                            "mode": "batch",
                            "image_b64": base64.b64encode(png).decode("ascii"),
                            "audio_b64": base64.b64encode(b"RIFF....WAVEfmt ").decode("ascii"),
                        }
                    }
                )
            )[0]
        mt_run.assert_not_called()
        ditto_run.assert_called_once()
        self.assertEqual(payload["telemetry"]["backend"], self.handler.BACKEND)
        self.assertTrue(payload["mp4_b64"])


class FastFFmpegWriterIntegrationTests(unittest.TestCase):
    def test_blended_frames_encode_with_ultrafast_writer(self):
        import handler

        height, width = 64, 64
        orig = np.full((height, width, 3), 40, dtype=np.uint8)
        decoded = np.full((256, 256, 3), 180, dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.float32)
        mask[32:, 16:48] = 1.0
        bbox = (8, 8, 56, 56)
        frames = [
            musetalk_engine.blend_decoded_face(orig, decoded, bbox, mask) for _ in range(6)
        ]
        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "silent.mp4"
            writer = handler.FastFFmpegWriter(video, fps=25, encoder="ultrafast")
            for frame in frames:
                writer(frame, fmt="rgb")
            writer.close()
            self.assertEqual(writer.frames_generated, 6)
            self.assertTrue(video.is_file())
            self.assertGreater(video.stat().st_size, 0)

            audio = Path(td) / "tone.wav"
            # Minimal 16-bit mono WAV header + silence.
            import wave

            with wave.open(str(audio), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 1600)
            out = Path(td) / "muxed.mp4"
            handler._mux(video, audio, out, trim_to_audio=True)
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 0)

    def test_jpeg_only_writer_counts_frames(self):
        import handler

        writer = handler.FastFFmpegWriter(None, fps=25, encoder="jpeg_only")
        frame = np.full((32, 32, 3), 120, dtype=np.uint8)
        writer(frame, fmt="rgb")
        writer(frame, fmt="rgb")
        writer.close()
        self.assertEqual(writer.encoder, "jpeg_only")
        self.assertEqual(writer.frames_generated, 2)


if __name__ == "__main__":
    unittest.main()
