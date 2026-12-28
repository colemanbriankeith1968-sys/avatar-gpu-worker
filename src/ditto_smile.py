"""Speech-gated smile / upper-lip lift for Ditto (LivePortrait-based) driving motion.

Optional per-request keys (no change at all when both are absent or zero):
  ditto_smile_lift   0..1   strength of LivePortrait's "smile" edit at full speech
  ditto_mouth_width  -1..1  extra mouth widening (LivePortrait lip_variation_zero "pouting",
                            negative = wider / less pout), scaled by the same speech envelope
  ditto_grin         0..15  optional LivePortrait "grin" edit (upper lip up), speech-scaled
  ditto_smile_attack_ms   default 100
  ditto_smile_release_ms  default 250

The offsets are delivered through Ditto's per-frame ctrl_info[fid]["delta_exp"], which
MotionStitch applies in ctrl_motion() after the source/driving mix, so the source
geometry used by warp_f3d is untouched.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

FPS = 25
SR = 16000

# LivePortrait gradio_pipeline.update_delta_new_smile (smile slider -0.3..1.3)
SMILE_OFFSETS = (
    (20, 1, -0.01),
    (14, 1, -0.02),
    (17, 1, 0.0065),
    (17, 2, 0.003),
    (13, 1, -0.00275),
    (16, 1, -0.00275),
    (3, 1, -0.0035),
    (7, 1, -0.0035),
)
# LivePortrait lip_variation_two "grin" (0..15)
GRIN_OFFSETS = (
    (20, 2, -0.001),
    (20, 1, -0.001),
    (14, 1, -0.001),
)


def _f(inp: dict, key: str, default: float = 0.0) -> float:
    v = inp.get(key)
    if v is None:
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return x


def smile_requested(inp: dict | None) -> bool:
    inp = inp or {}
    return any(abs(_f(inp, k)) > 1e-9 for k in ("ditto_smile_lift", "ditto_mouth_width", "ditto_grin"))


def speech_envelope(wav: np.ndarray, n_frames: int, attack_ms: float = 100.0, release_ms: float = 250.0) -> np.ndarray:
    """Per-video-frame speech gate in [0, 1] with asymmetric attack/release smoothing."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    hop = SR // FPS
    n = max(int(n_frames), 1)
    rms = np.zeros(n, dtype=np.float64)
    for i in range(n):
        seg = wav[i * hop:(i + 1) * hop]
        if seg.size:
            rms[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    db = 20.0 * np.log10(rms + 1e-9)
    floor = float(np.percentile(db, 10))
    peak = float(np.percentile(db, 95))
    lo = max(floor + 6.0, peak - 35.0)
    hi = max(lo + 6.0, peak - 12.0)
    gate = np.clip((db - lo) / (hi - lo), 0.0, 1.0)
    dt = 1000.0 / FPS
    a_att = 1.0 - math.exp(-dt / max(attack_ms, 1.0))
    a_rel = 1.0 - math.exp(-dt / max(release_ms, 1.0))
    out = np.zeros(n, dtype=np.float64)
    y = 0.0
    for i in range(n):
        target = gate[i]
        y += (a_att if target > y else a_rel) * (target - y)
        out[i] = y
    return out.astype(np.float32)


def smile_delta(smile: float, width: float = 0.0, grin: float = 0.0) -> np.ndarray:
    d = np.zeros((1, 63), dtype=np.float32)
    k = d.reshape(1, 21, 3)
    for idx, ax, coef in SMILE_OFFSETS:
        k[0, idx, ax] += smile * coef
    for idx, ax, coef in GRIN_OFFSETS:
        k[0, idx, ax] += grin * coef
    # lip_variation_zero "pouting": kp 19 x. Negative widens.
    k[0, 19, 0] += -abs(width) * 0.02 if width >= 0 else abs(width) * 0.02
    return d


def build_smile_ctrl_info(wav: np.ndarray, n_frames: int, inp: dict | None) -> tuple[dict[int, dict[str, Any]] | None, dict]:
    inp = inp or {}
    if not smile_requested(inp):
        return None, {}
    smile = float(np.clip(_f(inp, "ditto_smile_lift"), 0.0, 1.3))
    width = float(np.clip(_f(inp, "ditto_mouth_width"), -1.0, 1.0))
    grin = float(np.clip(_f(inp, "ditto_grin"), 0.0, 15.0))
    att = _f(inp, "ditto_smile_attack_ms", 100.0)
    rel = _f(inp, "ditto_smile_release_ms", 250.0)
    env = speech_envelope(wav, n_frames, att, rel)
    base = smile_delta(smile, width, grin)
    ctrl: dict[int, dict[str, Any]] = {}
    for i in range(int(n_frames)):
        ctrl[i] = {"delta_exp": (base * float(env[i])).astype(np.float32)}
    info = {
        "ditto_smile_lift": smile,
        "ditto_mouth_width": width,
        "ditto_grin": grin,
        "ditto_smile_attack_ms": att,
        "ditto_smile_release_ms": rel,
        "smile_env_mean": round(float(env.mean()), 4),
        "smile_env_max": round(float(env.max()), 4),
    }
    return ctrl, info
