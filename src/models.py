"""Locate or download model weights.

Preference order:
1. MODEL_ROOT (default /runpod-volume/models) when the checkpoint layout is present
2. MODEL_CACHE (default /models) if a previous cold start already downloaded them
3. Hugging Face download into MODEL_CACHE when ALLOW_MODEL_DOWNLOAD=1
"""
from __future__ import annotations

import os
import time
from pathlib import Path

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
