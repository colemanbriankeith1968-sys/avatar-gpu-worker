"""Warm in-process MuseTalk 1.5 FP16 engine.

Loads VAE, UNet, positional encoding, Whisper, and the audio processor once,
keeps them on CUDA in float16, and reuses a MediaPipe face crop + feathered
lower-face mask keyed by portrait SHA-256.
"""
from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

FACE_CACHE_MAX = 16
FPS = 25
FACE_SIZE = 256
EXTRA_MARGIN = 10
DEFAULT_BATCH_SIZE = 16
NOSE_TIP_IDX = 1
# MediaPipe FaceMesh jaw / lower-cheek contour, left temple -> chin -> right temple.
LOWER_FACE_JAW = (
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
)

_FACE_CACHE: OrderedDict[str, dict] = OrderedDict()
_FACE_CACHE_LOCK = threading.Lock()


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_musetalk_repo() -> str:
    repo = os.environ.get("MUSETALK_REPO", "/opt/MuseTalk")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return repo


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    """Convert MediaPipe normalized landmarks to an (N, 2) pixel array."""
    pts = []
    for lm in landmarks:
        # MediaPipe NormalizedLandmark is not subscriptable; getattr's default
        # argument is evaluated eagerly, so lm[0] would raise TypeError.
        if hasattr(lm, "x") and hasattr(lm, "y"):
            x = float(lm.x)
            y = float(lm.y)
        else:
            x = float(lm[0])
            y = float(lm[1])
        pts.append((x * width, y * height))
    return np.asarray(pts, dtype=np.float32)


def face_bbox_from_landmarks(
    landmarks_xy: np.ndarray,
    width: int,
    height: int,
    extra_margin: int = EXTRA_MARGIN,
    pad_ratio: float = 0.08,
) -> tuple[int, int, int, int]:
    """Axis-aligned face box with slight padding and MuseTalk 1.5 lower-jaw margin."""
    xs = landmarks_xy[:, 0]
    ys = landmarks_xy[:, 1]
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max())
    y2 = float(ys.max())
    pad_x = max(4.0, pad_ratio * (x2 - x1))
    pad_y = max(4.0, pad_ratio * (y2 - y1))
    x1 = int(np.floor(x1 - pad_x))
    y1 = int(np.floor(y1 - pad_y))
    x2 = int(np.ceil(x2 + pad_x))
    y2 = int(np.ceil(y2 + pad_y + extra_margin))
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def build_lower_face_mask(
    landmarks_xy: np.ndarray,
    height: int,
    width: int,
    bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Gaussian-feathered lower-face mask. Eyes, upper cheeks, hair, and background stay 0."""
    import cv2

    mask = np.zeros((height, width), dtype=np.float32)
    if landmarks_xy.shape[0] <= max(LOWER_FACE_JAW):
        raise ValueError("FaceMesh landmarks are incomplete")

    nose = landmarks_xy[NOSE_TIP_IDX]
    jaw = landmarks_xy[list(LOWER_FACE_JAW)]
    # Start the talking region just below the nose tip so the upper face is untouched.
    cut_y = float(nose[1] + max(2.0, 0.02 * height))
    left = jaw[0].copy()
    right = jaw[-1].copy()
    left[1] = max(left[1], cut_y)
    right[1] = max(right[1], cut_y)
    poly = np.vstack([left, jaw, right]).astype(np.int32)
    cv2.fillPoly(mask, [poly], 1.0)

    # Keep the mask inside the MuseTalk crop so paste-back cannot leak outside the bbox.
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        gated = np.zeros_like(mask)
        gated[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
        mask = gated

    k = int(max(9, round(0.08 * max(height, width))))
    if k % 2 == 0:
        k += 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    # Hard-zero everything above the nose so feathering cannot touch the eyes.
    cut_row = int(np.clip(np.floor(cut_y), 0, height))
    mask[:cut_row, :] = 0.0
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        outside = np.ones_like(mask)
        outside[y1:y2, x1:x2] = 0.0
        mask[outside.astype(bool)] = 0.0
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def blend_decoded_face(
    orig_rgb: np.ndarray,
    decoded_face: np.ndarray,
    bbox: tuple[int, int, int, int],
    mask_float: np.ndarray,
) -> np.ndarray:
    """Resize a 256x256 decoded face into bbox and alpha-blend with the cached mask."""
    import cv2

    x1, y1, x2, y2 = [int(v) for v in bbox]
    w, h = x2 - x1, y2 - y1
    face = np.asarray(decoded_face)
    if face.ndim != 3 or face.shape[2] < 3:
        raise ValueError(f"expected HxWx3 decoded face, got {getattr(face, 'shape', None)}")
    face = face[..., :3]
    # MuseTalk VAE.decode_latents returns BGR; convert when the crop looks like BGR
    # only if the caller passed BGR. The engine always converts to RGB first.
    resized = cv2.resize(face, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.array(orig_rgb, copy=True)
    roi = out[y1:y2, x1:x2].astype(np.float32)
    alpha = mask_float[y1:y2, x1:x2].astype(np.float32)
    if alpha.ndim == 2:
        alpha = alpha[..., None]
    blended = resized.astype(np.float32) * alpha + roi * (1.0 - alpha)
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    # Pixels with mask 0 must remain original, including the feather fringe outside the crop.
    untouched = mask_float <= 0.0
    out[untouched] = orig_rgb[untouched]
    return out


def detect_face_landmarks(rgb: np.ndarray) -> np.ndarray:
    """Run MediaPipe FaceMesh once on a portrait and return pixel landmarks."""
    import mediapipe as mp

    height, width = rgb.shape[:2]
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
    ) as mesh:
        result = mesh.process(np.ascontiguousarray(rgb))
    if not result.multi_face_landmarks:
        raise ValueError("MediaPipe FaceMesh found no face in the source portrait")
    return landmarks_to_pixels(result.multi_face_landmarks[0].landmark, width, height)


def _bound_face_cache() -> None:
    while len(_FACE_CACHE) > FACE_CACHE_MAX:
        _FACE_CACHE.popitem(last=False)


def get_cached_face(key: str) -> dict | None:
    with _FACE_CACHE_LOCK:
        cached = _FACE_CACHE.get(key)
        if cached is None:
            return None
        _FACE_CACHE.move_to_end(key)
        return cached


def put_cached_face(key: str, value: dict) -> None:
    with _FACE_CACHE_LOCK:
        _FACE_CACHE[key] = value
        _FACE_CACHE.move_to_end(key)
        _bound_face_cache()


def clear_face_cache() -> None:
    with _FACE_CACHE_LOCK:
        _FACE_CACHE.clear()


class MuseTalkEngine:
    """Load MuseTalk 1.5 once and run warm batched portrait inference."""

    def __init__(self, ckpt: str | Path, device: str | None = None):
        import torch

        _ensure_musetalk_repo()
        from musetalk.models.unet import PositionalEncoding, UNet
        from musetalk.models.vae import VAE
        from musetalk.utils.audio_processor import AudioProcessor
        from transformers import WhisperModel

        ckpt = Path(ckpt)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.ckpt = ckpt
        self.weight_dtype = torch.float16

        self.vae = VAE(model_path=str(ckpt / "sd-vae"))
        self.unet = UNet(
            unet_config=str(ckpt / "musetalkV15" / "musetalk.json"),
            model_path=str(ckpt / "musetalkV15" / "unet.pth"),
            device=self.device,
        )
        self.pe = PositionalEncoding(d_model=384)
        self.audio_processor = AudioProcessor(feature_extractor_path=str(ckpt / "whisper"))
        self.whisper = WhisperModel.from_pretrained(str(ckpt / "whisper"))

        # Match TMElyralab/MuseTalk scripts/realtime_inference.py FP16 placement.
        self.vae.vae = self.vae.vae.half().to(self.device)
        self.unet.model = self.unet.model.half().to(self.device)
        self.pe = self.pe.half().to(self.device)
        self.whisper = self.whisper.to(device=self.device, dtype=torch.float16).eval()
        self.whisper.requires_grad_(False)
        self.timesteps = torch.tensor([0], device=self.device)

    def prepare_face(self, image_path: str | Path) -> tuple[dict, bool]:
        """Detect, crop, encode, and cache the portrait. Returns (entry, cache_hit)."""
        import cv2

        key = _sha256_file(image_path)
        cached = get_cached_face(key)
        if cached is not None:
            return cached, True

        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read portrait: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        landmarks = detect_face_landmarks(rgb)
        bbox = face_bbox_from_landmarks(landmarks, width, height)
        x1, y1, x2, y2 = bbox
        crop_bgr = bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            raise ValueError(f"Empty face crop for bbox {bbox}")
        crop_256_bgr = cv2.resize(crop_bgr, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LANCZOS4)
        orig_crop_rgb = cv2.cvtColor(crop_256_bgr, cv2.COLOR_BGR2RGB)
        input_latent = self.vae.get_latents_for_unet(crop_256_bgr)
        mask_float = build_lower_face_mask(landmarks, height, width, bbox=bbox)
        entry = {
            "bbox": bbox,
            "orig_rgb": rgb,
            "orig_crop_rgb": orig_crop_rgb,
            "input_latent": input_latent,
            "mask_float": mask_float,
            "sha256": key,
        }
        put_cached_face(key, entry)
        return entry, False

    def run_batch(
        self,
        face: str | Path,
        audio: str | Path,
        out: str | Path,
        inp: dict | None = None,
        writer_cls=None,
        mux_fn=None,
        encoder_fn=None,
    ) -> dict:
        """Generate a talking portrait MP4 (or JPEG-only frames) and return stage timings."""
        import torch
        from musetalk.utils.utils import datagen

        inp = inp or {}
        batch_size = inp.get("batch_size", DEFAULT_BATCH_SIZE)
        try:
            batch_size = int(batch_size)
        except (TypeError, ValueError):
            batch_size = DEFAULT_BATCH_SIZE
        batch_size = max(1, min(64, batch_size))

        if encoder_fn is not None:
            encoder = encoder_fn(inp)
        else:
            encoder = str(inp.get("encoder") or "ultrafast").strip().lower() or "ultrafast"
        if writer_cls is None or mux_fn is None:
            import handler as worker

            writer_cls = writer_cls or worker.FastFFmpegWriter
            mux_fn = mux_fn or worker._mux
            if encoder_fn is None:
                encoder = worker._encoder(inp)

        t_setup = time.perf_counter()
        face_entry, face_cache_hit = self.prepare_face(face)
        setup_ms = int((time.perf_counter() - t_setup) * 1000)

        t_audio = time.perf_counter()
        whisper_input_features, librosa_length = self.audio_processor.get_audio_feature(
            str(audio), weight_dtype=self.weight_dtype
        )
        if whisper_input_features is None:
            raise FileNotFoundError(f"Audio not found: {audio}")
        whisper_chunks = self.audio_processor.get_whisper_chunk(
            whisper_input_features,
            self.device,
            self.weight_dtype,
            self.whisper,
            librosa_length,
            fps=FPS,
            audio_padding_length_left=2,
            audio_padding_length_right=2,
        )
        audio_ms = int((time.perf_counter() - t_audio) * 1000)

        bbox = face_entry["bbox"]
        orig_rgb = face_entry["orig_rgb"]
        mask_float = face_entry["mask_float"]
        input_latent = face_entry["input_latent"]

        tmp_path = str(out) + ".tmp.mp4"
        writer = writer_cls(None if encoder == "jpeg_only" else tmp_path, fps=FPS, encoder=encoder)

        unet_ms = 0.0
        vae_decode_ms = 0.0
        blend_ms = 0.0
        writer_ms = 0.0
        frames_generated = 0

        def _sync() -> None:
            if self.device.type == "cuda":
                torch.cuda.synchronize()

        with torch.inference_mode():
            gen = datagen(
                whisper_chunks,
                [input_latent],
                batch_size=batch_size,
                device=self.device,
            )
            for whisper_batch, latent_batch in gen:
                _sync()
                t_unet = time.perf_counter()
                audio_feature_batch = self.pe(whisper_batch.to(self.device))
                latent_batch = latent_batch.to(device=self.device, dtype=self.unet.model.dtype)
                pred_latents = self.unet.model(
                    latent_batch,
                    self.timesteps,
                    encoder_hidden_states=audio_feature_batch,
                ).sample
                _sync()
                unet_ms += (time.perf_counter() - t_unet) * 1000.0

                t_vae = time.perf_counter()
                pred_latents = pred_latents.to(device=self.device, dtype=self.vae.vae.dtype)
                recon = self.vae.decode_latents(pred_latents)
                _sync()
                vae_decode_ms += (time.perf_counter() - t_vae) * 1000.0

                for res_frame in recon:
                    t_blend = time.perf_counter()
                    # decode_latents returns BGR uint8; blend in RGB for FastFFmpegWriter.
                    if res_frame.ndim == 3 and res_frame.shape[2] >= 3:
                        rgb_face = res_frame[..., :3][..., ::-1]
                    else:
                        rgb_face = res_frame
                    blended = blend_decoded_face(orig_rgb, rgb_face, bbox, mask_float)
                    blend_ms += (time.perf_counter() - t_blend) * 1000.0

                    t_writer = time.perf_counter()
                    writer(blended, fmt="rgb")
                    writer_ms += (time.perf_counter() - t_writer) * 1000.0
                    frames_generated += 1

        t_writer_close = time.perf_counter()
        writer.close()
        writer_ms += (time.perf_counter() - t_writer_close) * 1000.0
        effective_encoder = getattr(writer, "encoder", encoder)
        frames_generated = int(getattr(writer, "frames_generated", frames_generated) or frames_generated)

        mux_ms = 0
        if encoder != "jpeg_only":
            tmp = Path(tmp_path)
            if tmp.is_file():
                t_mux = time.perf_counter()
                mux_fn(tmp, Path(audio), Path(out), trim_to_audio=True)
                mux_ms = int((time.perf_counter() - t_mux) * 1000)
            if not Path(out).is_file() or Path(out).stat().st_size <= 0:
                raise RuntimeError("MuseTalk finished without writing a video")

        return {
            "setup_ms": setup_ms,
            "audio_ms": audio_ms,
            "unet_ms": int(round(unet_ms)),
            "vae_decode_ms": int(round(vae_decode_ms)),
            "blend_ms": int(round(blend_ms)),
            "writer_ms": int(round(writer_ms)),
            "mux_ms": mux_ms,
            "face_cache_hit": bool(face_cache_hit),
            "frames_generated": frames_generated,
            "batch_size": batch_size,
            "encoder": effective_encoder,
        }
