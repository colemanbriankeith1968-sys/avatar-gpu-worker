"""Optional Ditto mouth-opening and pause-closure controls in expression space.

Unset keys leave driving motion unchanged. Edits touch only Ditto's six lip
keypoints `[6, 12, 14, 17, 19, 20]` after MotionStitch has mixed source and
audio and applied `ctrl_info` `delta_exp`. `warp_f3d` still sees the true
source keypoints.

Opening control scales or caps lip `exp` Y (vertical) toward a closed-lip
pose and leaves lip X (width) on the driving frame. Pause closure eases those
lip keypoints toward the closed pose during long silences. A closed-lip
reference image supplies that pose when the source never closes its mouth.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ditto_likeness import (
    DITTO_EXP_DIM,
    DITTO_LIP_KEYPOINT_INDICES,
    DITTO_NUM_KEYPOINTS,
    copy_exp_with_shape,
    exp_as_keypoints,
    select_neutral_lip_exp,
)

FPS = 25
SR = 16000
FRAME_MS = 1000.0 / FPS

OPEN_SCALE_KEY = "ditto_mouth_open_scale"
OPEN_CAP_KEY = "ditto_mouth_open_cap"
PAUSE_CLOSE_KEY = "ditto_pause_close"
PAUSE_ATTACK_KEY = "ditto_pause_attack_ms"
PAUSE_RELEASE_KEY = "ditto_pause_release_ms"
PAUSE_MIN_KEY = "ditto_pause_min_ms"
CLOSED_IMAGE_KEY = "ditto_closed_mouth_image_base64"
LOWER_LIP_RAISE_KEY = "ditto_lower_lip_raise"
LOWER_LIP_KEYPOINTS_KEY = "ditto_lower_lip_keypoints"
DEFAULT_LOWER_LIP_KEYPOINTS = (17,)

DEFAULT_PAUSE_ATTACK_MS = 80.0
DEFAULT_PAUSE_RELEASE_MS = 60.0
DEFAULT_PAUSE_MIN_MS = 120.0

# Vertical lip span lives in LivePortrait exp units. The numeric cap range is
# a conservative bound for validation; a useful cap still needs a GPU render.
OPEN_CAP_MAX = 1.0
MS_MIN = 1.0
MS_MAX = 2000.0

MOUTH_KEYS = (
    OPEN_SCALE_KEY,
    OPEN_CAP_KEY,
    PAUSE_CLOSE_KEY,
    PAUSE_ATTACK_KEY,
    PAUSE_RELEASE_KEY,
    PAUSE_MIN_KEY,
    CLOSED_IMAGE_KEY,
    LOWER_LIP_RAISE_KEY,
    LOWER_LIP_KEYPOINTS_KEY,
)


def _present(inp: dict, key: str) -> bool:
    return key in inp and inp.get(key) is not None and inp.get(key) != ""


def _finite_float(inp: dict, key: str, default: float | None = None) -> float | None:
    if not _present(inp, key):
        return default
    try:
        value = float(inp.get(key))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number; got {inp.get(key)!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number; got {inp.get(key)!r}")
    return value


def _require_range(key: str, value: float, lo: float, hi: float) -> float:
    if value < lo or value > hi:
        raise ValueError(f"{key} must be in {lo:g}..{hi:g}; got {value}")
    return value


def _parse_lower_lip_keypoints(inp: dict) -> list[int]:
    if not _present(inp, LOWER_LIP_KEYPOINTS_KEY):
        return list(DEFAULT_LOWER_LIP_KEYPOINTS)
    raw = inp.get(LOWER_LIP_KEYPOINTS_KEY)
    if isinstance(raw, str):
        parts = [p for p in raw.replace(" ", ",").split(",") if p]
        raw = parts
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        raw = [raw]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(
            f"{LOWER_LIP_KEYPOINTS_KEY} must be a non-empty list of lip keypoints "
            f"{list(DITTO_LIP_KEYPOINT_INDICES)}; got {inp.get(LOWER_LIP_KEYPOINTS_KEY)!r}"
        )
    allowed = set(DITTO_LIP_KEYPOINT_INDICES)
    out: list[int] = []
    for item in raw:
        try:
            idx = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{LOWER_LIP_KEYPOINTS_KEY} must contain integers; got {item!r}"
            ) from exc
        if idx not in allowed:
            raise ValueError(
                f"{LOWER_LIP_KEYPOINTS_KEY} values must be in {list(DITTO_LIP_KEYPOINT_INDICES)}; "
                f"got {idx}"
            )
        if idx not in out:
            out.append(idx)
    return out


def parse_mouth_settings(inp: dict | None) -> dict[str, Any]:
    """Validate optional mouth keys. Missing keys stay inactive."""
    inp = inp or {}
    open_scale = _finite_float(inp, OPEN_SCALE_KEY, None)
    if open_scale is not None:
        open_scale = _require_range(OPEN_SCALE_KEY, open_scale, 0.0, 1.0)
    open_cap = _finite_float(inp, OPEN_CAP_KEY, None)
    if open_cap is not None:
        if open_cap <= 0.0 or open_cap > OPEN_CAP_MAX:
            raise ValueError(f"{OPEN_CAP_KEY} must be in (0, {OPEN_CAP_MAX:g}]; got {open_cap}")
    pause_close = _finite_float(inp, PAUSE_CLOSE_KEY, None)
    if pause_close is not None:
        pause_close = _require_range(PAUSE_CLOSE_KEY, pause_close, 0.0, 1.0)
    attack = _finite_float(inp, PAUSE_ATTACK_KEY, DEFAULT_PAUSE_ATTACK_MS)
    release = _finite_float(inp, PAUSE_RELEASE_KEY, DEFAULT_PAUSE_RELEASE_MS)
    min_pause = _finite_float(inp, PAUSE_MIN_KEY, DEFAULT_PAUSE_MIN_MS)
    attack = _require_range(PAUSE_ATTACK_KEY, float(attack), MS_MIN, MS_MAX)
    release = _require_range(PAUSE_RELEASE_KEY, float(release), MS_MIN, MS_MAX)
    min_pause = _require_range(PAUSE_MIN_KEY, float(min_pause), 0.0, MS_MAX)
    image = inp.get(CLOSED_IMAGE_KEY)
    if image is not None and image != "" and not isinstance(image, str):
        raise ValueError(f"{CLOSED_IMAGE_KEY} must be a base64 string")
    image_s = str(image) if isinstance(image, str) and image else None
    lower_raise = _finite_float(inp, LOWER_LIP_RAISE_KEY, None)
    if lower_raise is not None:
        lower_raise = _require_range(LOWER_LIP_RAISE_KEY, lower_raise, 0.0, 1.0)
    lower_kps = _parse_lower_lip_keypoints(inp)
    settings = {
        OPEN_SCALE_KEY: 1.0 if open_scale is None else float(open_scale),
        OPEN_CAP_KEY: None if open_cap is None else float(open_cap),
        PAUSE_CLOSE_KEY: 0.0 if pause_close is None else float(pause_close),
        PAUSE_ATTACK_KEY: float(attack),
        PAUSE_RELEASE_KEY: float(release),
        PAUSE_MIN_KEY: float(min_pause),
        CLOSED_IMAGE_KEY: image_s,
        LOWER_LIP_RAISE_KEY: 0.0 if lower_raise is None else float(lower_raise),
        LOWER_LIP_KEYPOINTS_KEY: lower_kps,
        "open_scale_set": open_scale is not None,
        "open_cap_set": open_cap is not None,
        "pause_close_set": pause_close is not None,
        "closed_image_set": image_s is not None,
        "lower_lip_raise_set": lower_raise is not None,
        "lower_lip_keypoints_set": _present(inp, LOWER_LIP_KEYPOINTS_KEY),
    }
    settings["requested"] = mouth_requested(settings)
    settings["any_key_set"] = any(_present(inp, key) for key in MOUTH_KEYS)
    return settings


def mouth_requested(settings: dict[str, Any] | None) -> bool:
    settings = settings or {}
    if float(settings.get(PAUSE_CLOSE_KEY) or 0.0) > 1e-9:
        return True
    if settings.get(OPEN_CAP_KEY) is not None:
        return True
    if settings.get("open_scale_set") and float(settings.get(OPEN_SCALE_KEY, 1.0)) < 1.0 - 1e-9:
        return True
    if float(settings.get(LOWER_LIP_RAISE_KEY) or 0.0) > 1e-9:
        return True
    return False


def speech_gate(wav: np.ndarray, n_frames: int) -> np.ndarray:
    """Per-frame speech gate in [0, 1] from 25 fps RMS, relative to the clip peak."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    hop = SR // FPS
    n = max(int(n_frames), 1)
    rms = np.zeros(n, dtype=np.float64)
    for i in range(n):
        seg = wav[i * hop:(i + 1) * hop]
        if seg.size:
            rms[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    db = 20.0 * np.log10(rms + 1e-9)
    peak = float(np.percentile(db, 95))
    # Peak-relative gate so a clip that is mostly speech is not treated as silence.
    # Absolute floor keeps digital silence closed even when the peak is quiet.
    lo = max(peak - 28.0, -55.0)
    hi = max(lo + 8.0, peak - 12.0)
    return np.clip((db - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _ms_to_frames(ms: float) -> int:
    return max(1, int(round(float(ms) / FRAME_MS)))


def _cosine_ease(t: float) -> float:
    t = min(1.0, max(0.0, float(t)))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def pause_close_weights(
    wav: np.ndarray,
    n_frames: int,
    *,
    strength: float,
    attack_ms: float = DEFAULT_PAUSE_ATTACK_MS,
    release_ms: float = DEFAULT_PAUSE_RELEASE_MS,
    min_pause_ms: float = DEFAULT_PAUSE_MIN_MS,
    speech_threshold: float = 0.5,
) -> np.ndarray:
    """Silence-to-close weights in [0, strength].

    Brief gaps shorter than `min_pause_ms` stay at 0. Longer pauses ease in
    over `attack_ms` and start easing out `release_ms` before the next speech
    frame so the lips are reopening as the next word begins.
    """
    n = max(int(n_frames), 1)
    strength = float(np.clip(strength, 0.0, 1.0))
    out = np.zeros(n, dtype=np.float32)
    if strength <= 1e-9:
        return out
    gate = speech_gate(wav, n)
    silent = gate < float(speech_threshold)
    min_frames = 0 if min_pause_ms <= 0 else max(1, int(math.ceil(float(min_pause_ms) / FRAME_MS)))
    attack_frames = _ms_to_frames(attack_ms)
    release_frames = _ms_to_frames(release_ms)
    i = 0
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        run = j - i
        if run >= min_frames:
            for k in range(i, j):
                t_in = (k - i + 1) / float(attack_frames)
                frames_left = j - k
                t_out = frames_left / float(release_frames)
                w = _cosine_ease(min(t_in, t_out, 1.0))
                out[k] = np.float32(strength * w)
        i = j
    return out


def lip_vertical_span(exp: Any) -> float:
    lips = exp_as_keypoints(exp)[list(DITTO_LIP_KEYPOINT_INDICES)]
    y = lips[:, 1].astype(np.float64, copy=False)
    return float(y.max() - y.min())


def lip_horizontal_span(exp: Any) -> float:
    lips = exp_as_keypoints(exp)[list(DITTO_LIP_KEYPOINT_INDICES)]
    x = lips[:, 0].astype(np.float64, copy=False)
    return float(x.max() - x.min())


def _closed_lip_keypoints(closed_exp: Any) -> np.ndarray:
    return exp_as_keypoints(closed_exp).astype(np.float32, copy=True)


def _scale_lip_axis_toward(kps: np.ndarray, closed: np.ndarray, axis: int, scale: float) -> None:
    lip = list(DITTO_LIP_KEYPOINT_INDICES)
    driving = kps[lip, axis]
    target = closed[lip, axis]
    kps[lip, axis] = target + np.float32(scale) * (driving - target)


def _cap_lip_vertical_span(kps: np.ndarray, closed: np.ndarray, cap: float) -> None:
    lip = list(DITTO_LIP_KEYPOINT_INDICES)
    current = kps[lip, 1].astype(np.float64, copy=True)
    target = closed[lip, 1].astype(np.float64, copy=False)
    span = float(current.max() - current.min())
    if span <= cap + 1e-12:
        return
    lo = 0.0
    hi = 1.0
    best = 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        mixed = target + mid * (current - target)
        mixed_span = float(mixed.max() - mixed.min())
        if mixed_span <= cap:
            best = mid
            lo = mid
        else:
            hi = mid
    kps[lip, 1] = (target + best * (current - target)).astype(np.float32)


def _mouth_open_relative_to_closed(frame: np.ndarray, closed: np.ndarray) -> bool:
    lip = list(DITTO_LIP_KEYPOINT_INDICES)
    current = frame[lip, 1].astype(np.float64, copy=False)
    target = closed[lip, 1].astype(np.float64, copy=False)
    return float(current.max() - current.min()) > float(target.max() - target.min()) + 1e-8


def _raise_lower_lip_y(
    frame: np.ndarray,
    closed: np.ndarray,
    keypoints: list[int] | tuple[int, ...],
    raise_amount: float,
) -> float:
    """Move selected lip Y values toward closed. Returns the raise actually used."""
    amount = float(np.clip(raise_amount, 0.0, 1.0))
    if amount <= 1e-12 or not keypoints:
        return 0.0
    if not _mouth_open_relative_to_closed(frame, closed):
        return 0.0
    moved = False
    for idx in keypoints:
        y = float(frame[idx, 1])
        closed_y = float(closed[idx, 1])
        new_y = y + amount * (closed_y - y)
        # Stay on the closed side of the original value and never cross closed_y.
        if closed_y >= y:
            new_y = min(max(new_y, y), closed_y)
        else:
            new_y = max(min(new_y, y), closed_y)
        if abs(new_y - y) > 1e-12:
            moved = True
        frame[idx, 1] = np.float32(new_y)
    return amount if moved else 0.0


def apply_mouth_controls(
    exp: Any,
    closed_exp: Any,
    *,
    open_scale: float = 1.0,
    open_cap: float | None = None,
    pause_weight: float = 0.0,
    lower_lip_raise: float = 0.0,
    lower_lip_keypoints: list[int] | tuple[int, ...] | None = None,
    applied_raise: list[float] | None = None,
) -> np.ndarray:
    """Return a copy of `exp` with lip opening reduced and optional pause close.

    Non-lip keypoints, lip X during speech, and the source warp geometry are
    left unchanged. `pause_weight` blends all three lip axes toward `closed_exp`.
    Lower-lip raise runs after scale/cap and before pause close, and is scaled
    by `(1 - pause_weight)`.
    """
    out = copy_exp_with_shape(exp)
    kps = out.reshape(-1, DITTO_NUM_KEYPOINTS, 3)
    if kps.shape[0] != 1:
        kps = out.reshape(DITTO_NUM_KEYPOINTS, 3)[None, ...]
        squeeze = out.ndim == 2
    else:
        squeeze = False
    closed = _closed_lip_keypoints(closed_exp)
    frame = kps[0]
    scale = float(np.clip(open_scale, 0.0, 1.0))
    if scale < 1.0 - 1e-12:
        _scale_lip_axis_toward(frame, closed, 1, scale)
    if open_cap is not None:
        _cap_lip_vertical_span(frame, closed, float(open_cap))
    weight = float(np.clip(pause_weight, 0.0, 1.0))
    raise_used = 0.0
    raise_req = float(np.clip(lower_lip_raise, 0.0, 1.0))
    if raise_req > 1e-12:
        kps_sel = list(DEFAULT_LOWER_LIP_KEYPOINTS if lower_lip_keypoints is None else lower_lip_keypoints)
        raise_used = _raise_lower_lip_y(frame, closed, kps_sel, raise_req * (1.0 - weight))
    if applied_raise is not None:
        applied_raise.append(raise_used)
    if weight > 1e-12:
        lip = list(DITTO_LIP_KEYPOINT_INDICES)
        frame[lip, :] = (1.0 - weight) * frame[lip, :] + weight * closed[lip, :]
    if squeeze:
        return out.reshape(DITTO_NUM_KEYPOINTS, 3)
    return out.reshape(np.asarray(exp).shape)


def closed_exp_from_source_frames(x_s_info_lst: list[dict[str, Any]]) -> np.ndarray:
    return select_neutral_lip_exp(x_s_info_lst)


def mouth_metrics(settings: dict[str, Any], weights: np.ndarray | None, closed_source: str | None) -> dict[str, Any]:
    weights = np.zeros(1, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    return {
        OPEN_SCALE_KEY: float(settings[OPEN_SCALE_KEY]),
        OPEN_CAP_KEY: settings[OPEN_CAP_KEY],
        PAUSE_CLOSE_KEY: float(settings[PAUSE_CLOSE_KEY]),
        PAUSE_ATTACK_KEY: float(settings[PAUSE_ATTACK_KEY]),
        PAUSE_RELEASE_KEY: float(settings[PAUSE_RELEASE_KEY]),
        PAUSE_MIN_KEY: float(settings[PAUSE_MIN_KEY]),
        LOWER_LIP_RAISE_KEY: float(settings.get(LOWER_LIP_RAISE_KEY) or 0.0),
        LOWER_LIP_KEYPOINTS_KEY: list(settings.get(LOWER_LIP_KEYPOINTS_KEY) or DEFAULT_LOWER_LIP_KEYPOINTS),
        "lower_lip_raise_mean": 0.0,
        "lower_lip_raise_max": 0.0,
        "closed_pose_source": closed_source,
        "pause_close_mean": round(float(weights.mean()), 4),
        "pause_close_max": round(float(weights.max()), 4),
        "lip_keypoints": list(DITTO_LIP_KEYPOINT_INDICES),
        "open_axis": "y",
        "width_axis": "x",
    }


class MouthJobState:
    """Per-request mouth edit state consumed by the MotionStitch hook."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.enabled = False
        self.settings: dict[str, Any] | None = None
        self.closed_exp: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.closed_source: str | None = None
        self.frame_idx = 0
        self.source_info_id: int | None = None
        self.applied_raises: list[float] = []

    def configure(
        self,
        settings: dict[str, Any],
        closed_exp: np.ndarray,
        weights: np.ndarray,
        closed_source: str,
    ) -> None:
        self.enabled = True
        self.settings = settings
        self.closed_exp = copy_exp_with_shape(closed_exp)
        self.weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        self.closed_source = closed_source
        self.applied_raises = []

    def weight_for_frame(self, frame_idx: int) -> float:
        if self.weights is None or self.weights.size == 0:
            return 0.0
        idx = int(frame_idx)
        if idx < 0:
            return 0.0
        if idx >= self.weights.size:
            return float(self.weights[-1])
        return float(self.weights[idx])

    def apply_to_driving_info(self, x_d_info: dict[str, Any], frame_idx: int) -> None:
        if not self.enabled or self.closed_exp is None or self.settings is None:
            return
        exp = x_d_info.get("exp")
        if exp is None:
            return
        applied: list[float] = []
        x_d_info["exp"] = apply_mouth_controls(
            exp,
            self.closed_exp,
            open_scale=float(self.settings[OPEN_SCALE_KEY]),
            open_cap=self.settings[OPEN_CAP_KEY],
            pause_weight=self.weight_for_frame(frame_idx),
            lower_lip_raise=float(self.settings.get(LOWER_LIP_RAISE_KEY) or 0.0),
            lower_lip_keypoints=self.settings.get(LOWER_LIP_KEYPOINTS_KEY),
            applied_raise=applied,
        )
        if applied:
            self.applied_raises.append(float(applied[-1]))

    def raise_stats(self) -> dict[str, float]:
        if not self.applied_raises:
            return {"lower_lip_raise_mean": 0.0, "lower_lip_raise_max": 0.0}
        arr = np.asarray(self.applied_raises, dtype=np.float64)
        return {
            "lower_lip_raise_mean": round(float(arr.mean()), 4),
            "lower_lip_raise_max": round(float(arr.max()), 4),
        }


JOB = MouthJobState()
_HOOKED = False


def install_mouth_hook() -> None:
    """Edit driving lip exp immediately before Ditto transforms keypoints."""
    global _HOOKED
    if _HOOKED:
        return
    import core.atomic_components.motion_stitch as motion_stitch_mod

    original_call = motion_stitch_mod.MotionStitch.__call__
    original_transform = motion_stitch_mod.transform_keypoint
    if getattr(original_call, "_ditto_mouth_hook", False):
        _HOOKED = True
        return

    def hooked_transform(kp_info):
        if JOB.enabled and JOB.source_info_id is not None and id(kp_info) != JOB.source_info_id:
            JOB.apply_to_driving_info(kp_info, JOB.frame_idx)
        return original_transform(kp_info)

    def hooked_call(self, x_s_info, x_d_info, **kwargs):
        JOB.frame_idx = int(getattr(self, "idx", 0) or 0)
        JOB.source_info_id = id(x_s_info)
        try:
            return original_call(self, x_s_info, x_d_info, **kwargs)
        finally:
            JOB.source_info_id = None

    hooked_call._ditto_mouth_hook = True  # type: ignore[attr-defined]
    motion_stitch_mod.transform_keypoint = hooked_transform
    motion_stitch_mod.MotionStitch.__call__ = hooked_call
    _HOOKED = True


def reset_mouth_hook_for_tests() -> None:
    global _HOOKED
    _HOOKED = False
    JOB.reset()
