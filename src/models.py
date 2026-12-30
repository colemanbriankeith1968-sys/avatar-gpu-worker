"""Locate or download model weights.

Preference order:
1. MODEL_ROOT (default /runpod-volume/models) when the checkpoint layout is present
2. MODEL_CACHE (default /models) if a previous cold start already downloaded them
3. Hugging Face download into MODEL_CACHE when ALLOW_MODEL_DOWNLOAD=1
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

DITTO_MARKERS = (
    "ditto_cfg/v0.4_hubert_cfg_trt_online.pkl",
    "ditto_cfg/v0.4_hubert_cfg_trt.pkl",
    "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl",
)


def _has_ditto(root: Path) -> bool:
    return any((root / m).is_file() for m in DITTO_MARKERS)


def _candidates(name: str) -> list[Path]:
    roots = []
    for key, default in (("MODEL_ROOT", "/runpod-volume/models"), ("MODEL_CACHE", "/models")):
        base = Path(os.environ.get(key, default))
        roots.append(base / name)
        roots.append(base)
    # de-dup, preserve order
    seen = set()
    out = []
    for p in roots:
        s = str(p)
        if s not in seen:
            seen.add(s)
            out.append(p)
    return out


def ensure_ditto() -> tuple[Path, str, int]:
    """Return (checkpoint_dir, source, elapsed_ms)."""
    t0 = time.perf_counter()
    for cand in _candidates("ditto"):
        if _has_ditto(cand):
            src = "volume" if str(cand).startswith(os.environ.get("MODEL_ROOT", "/runpod-volume/models")) else "cache"
            return cand, src, int((time.perf_counter() - t0) * 1000)

    if os.environ.get("ALLOW_MODEL_DOWNLOAD", "1") != "1":
        raise FileNotFoundError("Ditto checkpoints not found and ALLOW_MODEL_DOWNLOAD!=1")

    dest = Path(os.environ.get("MODEL_CACHE", "/models")) / "ditto"
    dest.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="digital-avatar/ditto-talkinghead",
        local_dir=str(dest),
    )
    if not _has_ditto(dest):
        raise FileNotFoundError(f"Downloaded Ditto repo but checkpoint markers missing under {dest}")
    return dest, "download", int((time.perf_counter() - t0) * 1000)


def ditto_runtime_paths(ckpt: Path) -> tuple[Path, Path, str]:
    """Pick TensorRT Ampere+ engines when present, else PyTorch checkpoints.

    Returns (data_root, cfg_pkl, runtime_name).

    Optional env overrides (no rebuild required):
      DITTO_RUNTIME=auto|tensorrt|pytorch   default auto
      DITTO_CFG=online|offline              default online

    Default remains ditto_trt_Ampere_Plus + v0.4_hubert_cfg_trt_online.pkl
    when those files are present.
    """
    runtime = (os.environ.get("DITTO_RUNTIME") or "auto").strip().lower()
    cfg_mode = (os.environ.get("DITTO_CFG") or "online").strip().lower()
    if runtime not in ("auto", "tensorrt", "pytorch"):
        raise ValueError(f"DITTO_RUNTIME must be auto, tensorrt, or pytorch; got {runtime!r}")
    if cfg_mode not in ("online", "offline"):
        raise ValueError(f"DITTO_CFG must be online or offline; got {cfg_mode!r}")

    trt = ckpt / "ditto_trt_Ampere_Plus"
    online = ckpt / "ditto_cfg" / "v0.4_hubert_cfg_trt_online.pkl"
    offline = ckpt / "ditto_cfg" / "v0.4_hubert_cfg_trt.pkl"
    pt = ckpt / "ditto_pytorch"
    pt_cfg = ckpt / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl"

    def _trt_cfg() -> Path:
        if cfg_mode == "offline":
            if not offline.is_file():
                raise FileNotFoundError(f"DITTO_CFG=offline but missing {offline}")
            return offline
        if online.is_file():
            return online
        if offline.is_file():
            return offline
        raise FileNotFoundError(f"No TensorRT Ditto cfg under {ckpt / 'ditto_cfg'}")

    trt_ready = trt.is_dir() and (online.is_file() or offline.is_file())
    pt_ready = pt.is_dir() and pt_cfg.is_file()

    if runtime == "tensorrt":
        if not trt_ready:
            raise FileNotFoundError(f"DITTO_RUNTIME=tensorrt but TensorRT engines/cfg missing under {ckpt}")
        return trt, _trt_cfg(), "tensorrt"
    if runtime == "pytorch":
        if not pt_ready:
            raise FileNotFoundError(f"DITTO_RUNTIME=pytorch but PyTorch weights/cfg missing under {ckpt}")
        return pt, pt_cfg, "pytorch"
    if trt_ready:
        return trt, _trt_cfg(), "tensorrt"
    if pt_ready:
        return pt, pt_cfg, "pytorch"
    raise FileNotFoundError(f"No usable Ditto runtime under {ckpt}")


MUSETALK_MARKERS = (
    "musetalkV15/unet.pth",
    "musetalkV15/musetalk.json",
    "sd-vae/config.json",
    "whisper/config.json",
)


def _has_musetalk(root: Path) -> bool:
    return all((root / marker).is_file() for marker in MUSETALK_MARKERS)


def ensure_musetalk() -> tuple[Path, str, int]:
    """Return (checkpoint_dir, source, elapsed_ms) for MuseTalk 1.5 inference weights."""
    t0 = time.perf_counter()
    model_root = os.environ.get("MODEL_ROOT", "/runpod-volume/models")
    for cand in _candidates("musetalk"):
        if _has_musetalk(cand):
            src = "volume" if str(cand).startswith(model_root) else "cache"
            return cand, src, int((time.perf_counter() - t0) * 1000)

    if os.environ.get("ALLOW_MODEL_DOWNLOAD", "1") != "1":
        raise FileNotFoundError("MuseTalk 1.5 checkpoints not found and ALLOW_MODEL_DOWNLOAD!=1")

    dest = Path(os.environ.get("MODEL_CACHE", "/models")) / "musetalk"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "sd-vae").mkdir(parents=True, exist_ok=True)
    (dest / "whisper").mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="TMElyralab/MuseTalk",
        local_dir=str(dest),
        allow_patterns=["musetalkV15/musetalk.json", "musetalkV15/unet.pth"],
    )
    snapshot_download(
        repo_id="stabilityai/sd-vae-ft-mse",
        local_dir=str(dest / "sd-vae"),
        allow_patterns=["config.json", "diffusion_pytorch_model.bin"],
    )
    snapshot_download(
        repo_id="openai/whisper-tiny",
        local_dir=str(dest / "whisper"),
        allow_patterns=["config.json", "pytorch_model.bin", "preprocessor_config.json"],
    )
    if not _has_musetalk(dest):
        raise FileNotFoundError(f"Downloaded MuseTalk repos but checkpoint markers missing under {dest}")
    return dest, "download", int((time.perf_counter() - t0) * 1000)


VALID_LIKENESS_MODES = ("default", "lower_face", "full_tuned")
DittoLikenessMode = Literal["default", "lower_face", "full_tuned"]


def _as_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    return float(value)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return bool(value)


@dataclass
class JobInput:
    """Validated serverless job input.

    `source_image_base64` stays optional when `source_video_base64` is provided.
    Existing worker keys (`image_b64`, `image_url`, `face_id`, `encoder`,
    `backend`, `mode`, `sampling_timesteps`, `return_video_base64`) remain valid.
    """

    mode: str = "batch"
    source_image_base64: Optional[str] = None
    source_video_base64: Optional[str] = None
    image_b64: Optional[str] = None
    image_url: Optional[str] = None
    face_id: Optional[str] = None
    audio_b64: Optional[str] = None
    audio_url: Optional[str] = None
    engine: Optional[str] = None
    backend: Optional[str] = None
    sampling_timesteps: Optional[int] = None
    encoder: Optional[str] = None
    encoder_preset: Optional[str] = None
    return_video_base64: Optional[bool] = None
    ditto_likeness_mode: DittoLikenessMode = "default"
    ditto_mask_y_start: float = 0.51
    ditto_mask_y_end: float = 0.59
    ditto_pose_scale: float = 0.20
    ditto_exp_scale: float = 0.90
    neutralize_source_lips: bool = False
    neutral_mouth_image_base64: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def resolved_image_base64(self) -> Optional[str]:
        return self.source_image_base64 or self.image_b64

    def has_source_media(self) -> bool:
        return bool(
            self.resolved_image_base64()
            or self.source_video_base64
            or self.image_url
            or self.face_id
        )

    def apply_to(self, inp: dict[str, Any]) -> dict[str, Any]:
        """Return a handler dict with aliases filled and validated likeness fields."""
        out = dict(inp)
        image_b64 = self.resolved_image_base64()
        if image_b64 and not out.get("image_b64"):
            out["image_b64"] = image_b64
        if image_b64 and not out.get("source_image_base64"):
            out["source_image_base64"] = image_b64
        if self.source_video_base64:
            out["source_video_base64"] = self.source_video_base64
        if self.engine and not out.get("backend"):
            out["backend"] = self.engine
        if self.encoder_preset and not out.get("encoder"):
            out["encoder"] = self.encoder_preset
        out["ditto_likeness_mode"] = self.ditto_likeness_mode
        out["ditto_mask_y_start"] = self.ditto_mask_y_start
        out["ditto_mask_y_end"] = self.ditto_mask_y_end
        out["ditto_pose_scale"] = self.ditto_pose_scale
        out["ditto_exp_scale"] = self.ditto_exp_scale
        out["neutralize_source_lips"] = self.neutralize_source_lips
        if self.neutral_mouth_image_base64:
            out["neutral_mouth_image_base64"] = self.neutral_mouth_image_base64
        elif "neutral_mouth_image_base64" in out and not self.neutral_mouth_image_base64:
            out["neutral_mouth_image_base64"] = None
        return out

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None, *, require_source: bool = True) -> "JobInput":
        raw = dict(data or {})
        mode = str(raw.get("mode") or "batch").strip().lower() or "batch"
        source_image = _as_optional_str(raw.get("source_image_base64"))
        image_b64 = _as_optional_str(raw.get("image_b64"))
        source_video = _as_optional_str(raw.get("source_video_base64"))
        likeness = str(raw.get("ditto_likeness_mode") or "default").strip().lower() or "default"
        if likeness not in VALID_LIKENESS_MODES:
            raise ValueError(
                "ditto_likeness_mode must be 'default', 'lower_face', or 'full_tuned'; "
                f"got {raw.get('ditto_likeness_mode')!r}"
            )

        y_start = _as_float(raw.get("ditto_mask_y_start"), 0.51)
        y_end = _as_float(raw.get("ditto_mask_y_end"), 0.59)
        pose_scale = _as_float(raw.get("ditto_pose_scale"), 0.20)
        exp_scale = _as_float(raw.get("ditto_exp_scale"), 0.90)
        if not (0.0 <= y_start <= 1.0 and 0.0 <= y_end <= 1.0):
            raise ValueError("ditto_mask_y_start and ditto_mask_y_end must be in 0..1")
        if y_end <= y_start:
            raise ValueError("ditto_mask_y_end must be greater than ditto_mask_y_start")

        sampling = raw.get("sampling_timesteps")
        sampling_timesteps = None if sampling is None or sampling == "" else int(sampling)
        return_video = raw.get("return_video_base64")
        if return_video is not None:
            return_video = bool(return_video)

        job = cls(
            mode=mode,
            source_image_base64=source_image or image_b64,
            source_video_base64=source_video,
            image_b64=image_b64 or source_image,
            image_url=_as_optional_str(raw.get("image_url")),
            face_id=_as_optional_str(raw.get("face_id")),
            audio_b64=_as_optional_str(raw.get("audio_b64")),
            audio_url=_as_optional_str(raw.get("audio_url")),
            engine=_as_optional_str(raw.get("engine")),
            backend=_as_optional_str(raw.get("backend")),
            sampling_timesteps=sampling_timesteps,
            encoder=_as_optional_str(raw.get("encoder")),
            encoder_preset=_as_optional_str(raw.get("encoder_preset")),
            return_video_base64=return_video,
            ditto_likeness_mode=likeness,  # type: ignore[arg-type]
            ditto_mask_y_start=y_start,
            ditto_mask_y_end=y_end,
            ditto_pose_scale=pose_scale,
            ditto_exp_scale=exp_scale,
            neutralize_source_lips=_as_bool(raw.get("neutralize_source_lips"), False),
            neutral_mouth_image_base64=_as_optional_str(raw.get("neutral_mouth_image_base64")),
            extra={k: v for k, v in raw.items() if k not in _JOB_INPUT_KEYS},
        )
        from ditto_mouth import parse_mouth_settings

        parse_mouth_settings(raw)
        from ditto_corner_lift import parse_corner_lift

        parse_corner_lift(raw)
        group_raw = raw.get("ditto_live_frame_group")
        if group_raw is not None and group_raw != "":
            try:
                group = int(group_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"ditto_live_frame_group must be an integer; got {group_raw!r}") from exc
            if group < 1 or group > 16:
                raise ValueError(f"ditto_live_frame_group must be in 1..16; got {group}")
        hold_raw = raw.get("ditto_live_group_hold_ms")
        if hold_raw is not None and hold_raw != "":
            try:
                hold_ms = float(hold_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"ditto_live_group_hold_ms must be a finite number; got {hold_raw!r}") from exc
            if hold_ms < 1.0 or hold_ms > 500.0:
                raise ValueError(f"ditto_live_group_hold_ms must be in 1..500; got {hold_ms}")
        if require_source and mode in ("batch", "live") and not job.has_source_media():
            raise ValueError(
                "Provide at least one of source_image_base64 or source_video_base64 "
                "(image_b64, image_url, or a cached face_id are also accepted)"
            )
        return job


_JOB_INPUT_KEYS = {
    "mode",
    "source_image_base64",
    "source_video_base64",
    "image_b64",
    "image_url",
    "face_id",
    "audio_b64",
    "audio_url",
    "engine",
    "backend",
    "sampling_timesteps",
    "encoder",
    "encoder_preset",
    "return_video_base64",
    "ditto_likeness_mode",
    "ditto_mask_y_start",
    "ditto_mask_y_end",
    "ditto_pose_scale",
    "ditto_exp_scale",
    "neutralize_source_lips",
    "neutral_mouth_image_base64",
}
