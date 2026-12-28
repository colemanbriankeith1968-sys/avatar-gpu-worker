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

    Returns (data_root, cfg_pkl, runtime_name). Online cfg is preferred for live;
    caller may override cfg.
    """
    trt = ckpt / "ditto_trt_Ampere_Plus"
    online = ckpt / "ditto_cfg" / "v0.4_hubert_cfg_trt_online.pkl"
    offline = ckpt / "ditto_cfg" / "v0.4_hubert_cfg_trt.pkl"
    pt = ckpt / "ditto_pytorch"
    pt_cfg = ckpt / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl"
    if trt.is_dir() and (online.is_file() or offline.is_file()):
        cfg = online if online.is_file() else offline
        return trt, cfg, "tensorrt"
    if pt.is_dir() and pt_cfg.is_file():
        return pt, pt_cfg, "pytorch"
    raise FileNotFoundError(f"No usable Ditto runtime under {ckpt}")


def ensure_musetalk() -> tuple[Path, str, int]:
    t0 = time.perf_counter()
    for cand in _candidates("musetalk"):
        if (cand / "musetalkV15").exists() or (cand / "musetalk").exists():
            return cand, "volume_or_cache", int((time.perf_counter() - t0) * 1000)
    raise FileNotFoundError(
        "MuseTalk 1.5 weights not found under MODEL_ROOT/musetalk. "
        "Fallback is wired but weights are not auto-downloaded in Milestone 2."
    )
