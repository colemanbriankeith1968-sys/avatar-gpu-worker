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

import json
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
LIP_SMOOTH_KEY = "ditto_lip_smooth"
LIP_SMOOTH_LOOKAHEAD_KEY = "ditto_lip_smooth_lookahead"
DEFAULT_LIP_SMOOTH_LOOKAHEAD = 3
LIP_SMOOTH_LOOKAHEAD_MAX = 12
CORNER_HOLD_KEY = "ditto_corner_hold"
CORNER_KEYPOINTS_KEY = "ditto_corner_keypoints"
CORNER_WINDOW_KEY = "ditto_corner_hold_window_ms"
DEFAULT_CORNER_KEYPOINTS = (14, 20)
DEFAULT_CORNER_WINDOW_MS = 800.0
LIP_OFFSETS_KEY = "ditto_lip_offsets"
# LivePortrait app.py slider maxima, converted by gradio_pipeline.py:
# X: pouting +/-0.09 is added directly to keypoint 19 X.
# Y: lip close/open max 120 * 0.001 = 0.12 on keypoint 19 Y.
# Z: grin max 15 * 0.001 = 0.015 on keypoint 20 Z.
LIP_OFFSET_LIMITS = (0.09, 0.12, 0.015)
CORNER_WINDOW_MIN_MS = 40.0
CORNER_WINDOW_MAX_MS = 4000.0
# Baseline updates only while pause weight is below this, so a closing pause
# does not drag the speaking corner position down.
CORNER_BASELINE_PAUSE_MAX = 0.05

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
    LIP_SMOOTH_KEY,
    LIP_SMOOTH_LOOKAHEAD_KEY,
    CORNER_HOLD_KEY,
    CORNER_KEYPOINTS_KEY,
    CORNER_WINDOW_KEY,
    LIP_OFFSETS_KEY,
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


def _parse_lip_keypoint_list(inp: dict, key: str, default: tuple[int, ...]) -> list[int]:
    if not _present(inp, key):
        return list(default)
    raw = inp.get(key)
    if isinstance(raw, str):
        parts = [p for p in raw.replace(" ", ",").split(",") if p]
        raw = parts
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        raw = [raw]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(
            f"{key} must be a non-empty list of lip keypoints "
            f"{list(DITTO_LIP_KEYPOINT_INDICES)}; got {inp.get(key)!r}"
        )
    allowed = set(DITTO_LIP_KEYPOINT_INDICES)
    out: list[int] = []
    for item in raw:
        try:
            idx = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must contain integers; got {item!r}") from exc
        if idx not in allowed:
            raise ValueError(
                f"{key} values must be in {list(DITTO_LIP_KEYPOINT_INDICES)}; got {idx}"
            )
        if idx not in out:
            out.append(idx)
    return out


def _parse_lower_lip_keypoints(inp: dict) -> list[int]:
    return _parse_lip_keypoint_list(inp, LOWER_LIP_KEYPOINTS_KEY, DEFAULT_LOWER_LIP_KEYPOINTS)


def _parse_lip_offsets(inp: dict) -> dict[int, list[float]]:
    if not _present(inp, LIP_OFFSETS_KEY):
        return {}
    raw = inp.get(LIP_OFFSETS_KEY)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{LIP_OFFSETS_KEY} must be a JSON object; got {inp.get(LIP_OFFSETS_KEY)!r}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{LIP_OFFSETS_KEY} must be a map of lip keypoint to [dx, dy, dz]")
    allowed = set(DITTO_LIP_KEYPOINT_INDICES)
    out: dict[int, list[float]] = {}
    for key, value in raw.items():
        try:
            idx = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{LIP_OFFSETS_KEY} keys must be lip keypoint indices; got {key!r}") from exc
        if idx not in allowed:
            raise ValueError(
                f"{LIP_OFFSETS_KEY} keys must be in {list(DITTO_LIP_KEYPOINT_INDICES)}; got {idx}"
            )
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError(f"{LIP_OFFSETS_KEY}[{idx}] must be [dx, dy, dz]; got {value!r}")
        triple: list[float] = []
        for axis, item in enumerate(value):
            try:
                number = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{LIP_OFFSETS_KEY}[{idx}] must contain finite numbers; got {item!r}") from exc
            if not math.isfinite(number):
                raise ValueError(f"{LIP_OFFSETS_KEY}[{idx}] must contain finite numbers; got {item!r}")
            limit = LIP_OFFSET_LIMITS[axis]
            if abs(number) > limit + 1e-12:
                axis_name = "xyz"[axis]
                raise ValueError(
                    f"{LIP_OFFSETS_KEY}[{idx}] {axis_name} must be within +/-{limit:g}; got {number}"
                )
            triple.append(number)
        out[idx] = triple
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
    lip_smooth = _finite_float(inp, LIP_SMOOTH_KEY, None)
    if lip_smooth is not None:
        lip_smooth = _require_range(LIP_SMOOTH_KEY, lip_smooth, 0.0, 1.0)
    lookahead = _finite_float(inp, LIP_SMOOTH_LOOKAHEAD_KEY, float(DEFAULT_LIP_SMOOTH_LOOKAHEAD))
    if lookahead is None or abs(lookahead - round(lookahead)) > 1e-6:
        raise ValueError(
            f"{LIP_SMOOTH_LOOKAHEAD_KEY} must be an integer in 1..{LIP_SMOOTH_LOOKAHEAD_MAX}; "
            f"got {inp.get(LIP_SMOOTH_LOOKAHEAD_KEY)!r}"
        )
    lookahead_i = int(round(float(lookahead)))
    if lookahead_i < 1 or lookahead_i > LIP_SMOOTH_LOOKAHEAD_MAX:
        raise ValueError(
            f"{LIP_SMOOTH_LOOKAHEAD_KEY} must be an integer in 1..{LIP_SMOOTH_LOOKAHEAD_MAX}; "
            f"got {lookahead_i}"
        )
    corner_hold = _finite_float(inp, CORNER_HOLD_KEY, None)
    if corner_hold is not None:
        corner_hold = _require_range(CORNER_HOLD_KEY, corner_hold, 0.0, 1.0)
    corner_kps = _parse_lip_keypoint_list(inp, CORNER_KEYPOINTS_KEY, DEFAULT_CORNER_KEYPOINTS)
    corner_window = _finite_float(inp, CORNER_WINDOW_KEY, DEFAULT_CORNER_WINDOW_MS)
    corner_window = _require_range(
        CORNER_WINDOW_KEY, float(corner_window), CORNER_WINDOW_MIN_MS, CORNER_WINDOW_MAX_MS
    )
    lip_offsets = _parse_lip_offsets(inp)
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
        LIP_SMOOTH_KEY: 0.0 if lip_smooth is None else float(lip_smooth),
        LIP_SMOOTH_LOOKAHEAD_KEY: lookahead_i,
        CORNER_HOLD_KEY: 0.0 if corner_hold is None else float(corner_hold),
        CORNER_KEYPOINTS_KEY: corner_kps,
        CORNER_WINDOW_KEY: float(corner_window),
        LIP_OFFSETS_KEY: {str(idx): list(vals) for idx, vals in lip_offsets.items()},
        "open_scale_set": open_scale is not None,
        "open_cap_set": open_cap is not None,
        "pause_close_set": pause_close is not None,
        "closed_image_set": image_s is not None,
        "lower_lip_raise_set": lower_raise is not None,
        "lower_lip_keypoints_set": _present(inp, LOWER_LIP_KEYPOINTS_KEY),
        "lip_smooth_set": lip_smooth is not None,
        "lip_smooth_lookahead_set": _present(inp, LIP_SMOOTH_LOOKAHEAD_KEY),
        "corner_hold_set": corner_hold is not None,
        "corner_keypoints_set": _present(inp, CORNER_KEYPOINTS_KEY),
        "corner_window_set": _present(inp, CORNER_WINDOW_KEY),
        "lip_offsets_set": _present(inp, LIP_OFFSETS_KEY),
    }
    settings["requested"] = mouth_requested(settings)
    settings["any_key_set"] = any(_present(inp, key) for key in MOUTH_KEYS)
    return settings


def mouth_pose_requested(settings: dict[str, Any] | None) -> bool:
    settings = settings or {}
    if float(settings.get(PAUSE_CLOSE_KEY) or 0.0) > 1e-9:
        return True
    if settings.get(OPEN_CAP_KEY) is not None:
        return True
    if settings.get("open_scale_set") and float(settings.get(OPEN_SCALE_KEY, 1.0)) < 1.0 - 1e-9:
        return True
    if float(settings.get(LOWER_LIP_RAISE_KEY) or 0.0) > 1e-9:
        return True
    if float(settings.get(CORNER_HOLD_KEY) or 0.0) > 1e-9:
        return True
    offsets = settings.get(LIP_OFFSETS_KEY) or {}
    if any(abs(float(v)) > 1e-12 for triple in offsets.values() for v in triple):
        return True
    return False


def lip_smooth_requested(settings: dict[str, Any] | None) -> bool:
    settings = settings or {}
    return float(settings.get(LIP_SMOOTH_KEY) or 0.0) > 1e-9


def mouth_requested(settings: dict[str, Any] | None) -> bool:
    return mouth_pose_requested(settings) or lip_smooth_requested(settings)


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


def _mouth_open_amount(frame: np.ndarray, closed: np.ndarray) -> float:
    """0 when the lip Y span is at the closed pose, easing to 1 as it opens."""
    span = lip_vertical_span(frame)
    closed_span = lip_vertical_span(closed)
    excess = span - closed_span
    if excess <= 1e-8:
        return 0.0
    ref = max(closed_span, 0.01)
    return _cosine_ease(min(1.0, excess / ref))


def _apply_lip_offsets(
    frame: np.ndarray,
    closed: np.ndarray,
    offsets: dict[int, list[float]] | dict[str, list[float]] | None,
    pause_weight: float,
) -> float:
    """Add speech offsets. Returns the largest absolute component applied."""
    if not offsets:
        return 0.0
    openness = _mouth_open_amount(frame, closed)
    scale = openness * (1.0 - float(np.clip(pause_weight, 0.0, 1.0)))
    if scale <= 1e-12:
        return 0.0
    applied = 0.0
    for key, triple in offsets.items():
        idx = int(key)
        delta = np.asarray(triple, dtype=np.float32) * np.float32(scale)
        frame[idx, :] = frame[idx, :] + delta
        applied = max(applied, float(np.max(np.abs(delta))))
    return applied


class CornerHoldState:
    """Causal per-keypoint Y baseline for corner hold. Reset between jobs."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.baseline: dict[int, float] = {}
        self.ready = False

    def seed(self, keypoints: list[int], pre_y: dict[int, float]) -> None:
        self.baseline = {idx: float(pre_y[idx]) for idx in keypoints}
        self.ready = True

    def update(self, keypoints: list[int], pre_y: dict[int, float], window_ms: float) -> None:
        alpha = 1.0 - math.exp(-FRAME_MS / max(float(window_ms), FRAME_MS))
        for idx in keypoints:
            prev = self.baseline.get(idx, float(pre_y[idx]))
            self.baseline[idx] = (1.0 - alpha) * prev + alpha * float(pre_y[idx])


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
    lip_offsets: dict | None = None,
    applied_offset: list[float] | None = None,
    corner_hold: float = 0.0,
    corner_keypoints: list[int] | tuple[int, ...] | None = None,
    corner_window_ms: float = DEFAULT_CORNER_WINDOW_MS,
    corner_state: CornerHoldState | None = None,
    applied_corner: list[float] | None = None,
) -> np.ndarray:
    """Return a copy of `exp` with lip opening reduced and optional pause close.

    Non-lip keypoints, lip X during speech, and the source warp geometry are
    left unchanged. `pause_weight` blends all three lip axes toward `closed_exp`.
    Order: open scale, open cap, lower-lip raise, lip offsets, corner hold,
    then pause close. Lower-lip raise and offsets are scaled by `(1 - pause_weight)`.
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
    hold = float(np.clip(corner_hold, 0.0, 1.0))
    corners = list(DEFAULT_CORNER_KEYPOINTS if corner_keypoints is None else corner_keypoints)
    pre_y = {idx: float(frame[idx, 1]) for idx in corners} if hold > 1e-12 else {}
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
    offset_used = _apply_lip_offsets(frame, closed, lip_offsets, weight)
    if applied_offset is not None:
        applied_offset.append(offset_used)
    corner_used = 0.0
    if hold > 1e-12 and corner_state is not None and corners:
        if not corner_state.ready:
            # First frame seeds the baseline and applies no pull, so the output
            # matches the pre-hold controls.
            corner_state.seed(corners, pre_y)
        else:
            if weight < CORNER_BASELINE_PAUSE_MAX:
                corner_state.update(corners, pre_y, corner_window_ms)
            pull = hold * (1.0 - weight)
            if pull > 1e-12:
                for idx in corners:
                    y = float(frame[idx, 1])
                    new_y = y + pull * (corner_state.baseline[idx] - y)
                    corner_used = max(corner_used, abs(new_y - y))
                    frame[idx, 1] = np.float32(new_y)
    if weight > 1e-12:
        lip = list(DITTO_LIP_KEYPOINT_INDICES)
        pre_close_y = {idx: float(frame[idx, 1]) for idx in corners} if hold > 1e-12 else {}
        frame[lip, :] = (1.0 - weight) * frame[lip, :] + weight * closed[lip, :]
        if hold > 1e-12 and corner_state is not None and corner_state.ready:
            for idx in corners:
                closed_y = float(closed[idx, 1])
                target = (1.0 - hold) * closed_y + hold * float(corner_state.baseline[idx])
                new_y = (1.0 - weight) * pre_close_y[idx] + weight * target
                corner_used = max(corner_used, abs(new_y - float(frame[idx, 1])))
                frame[idx, 1] = np.float32(new_y)
    if applied_corner is not None:
        applied_corner.append(corner_used)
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
        LIP_SMOOTH_KEY: float(settings.get(LIP_SMOOTH_KEY) or 0.0),
        LIP_SMOOTH_LOOKAHEAD_KEY: int(settings.get(LIP_SMOOTH_LOOKAHEAD_KEY) or DEFAULT_LIP_SMOOTH_LOOKAHEAD),
        "lip_step_max_before": 0.0,
        "lip_step_max_after": 0.0,
        "lip_smooth_mode": None,
        "lip_smooth_latency_ms": 0,
        CORNER_HOLD_KEY: float(settings.get(CORNER_HOLD_KEY) or 0.0),
        CORNER_KEYPOINTS_KEY: list(settings.get(CORNER_KEYPOINTS_KEY) or DEFAULT_CORNER_KEYPOINTS),
        CORNER_WINDOW_KEY: float(settings.get(CORNER_WINDOW_KEY) or DEFAULT_CORNER_WINDOW_MS),
        LIP_OFFSETS_KEY: dict(settings.get(LIP_OFFSETS_KEY) or {}),
        "corner_correction_mean": 0.0,
        "corner_correction_max": 0.0,
        "lip_offset_mean": 0.0,
        "lip_offset_max": 0.0,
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
        self.applied_corners: list[float] = []
        self.applied_offsets: list[float] = []
        self.corner_state = CornerHoldState()
        self.smooth_enabled = False
        self.smooth_mode = "batch"
        self.lips_presmoothed = False
        self.lip_step_max_before = 0.0
        self.lip_step_max_after = 0.0
        self.stitch_ready = False

    def configure(
        self,
        settings: dict[str, Any],
        closed_exp: np.ndarray | None,
        weights: np.ndarray,
        closed_source: str | None,
    ) -> None:
        self.enabled = True
        self.settings = settings
        self.closed_exp = None if closed_exp is None else copy_exp_with_shape(closed_exp)
        self.weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        self.closed_source = closed_source
        self.applied_raises = []
        self.applied_corners = []
        self.applied_offsets = []
        self.corner_state.reset()
        self.smooth_enabled = lip_smooth_requested(settings)
        self.lips_presmoothed = False
        self.lip_step_max_before = 0.0
        self.lip_step_max_after = 0.0

    def update_weights(self, weights: np.ndarray) -> None:
        self.weights = np.asarray(weights, dtype=np.float32).reshape(-1)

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
        if not self.enabled or self.settings is None:
            return
        if self.closed_exp is None:
            return
        exp = x_d_info.get("exp")
        if exp is None:
            return
        applied: list[float] = []
        applied_corner: list[float] = []
        applied_offset: list[float] = []
        x_d_info["exp"] = apply_mouth_controls(
            exp,
            self.closed_exp,
            open_scale=float(self.settings[OPEN_SCALE_KEY]),
            open_cap=self.settings[OPEN_CAP_KEY],
            pause_weight=self.weight_for_frame(frame_idx),
            lower_lip_raise=float(self.settings.get(LOWER_LIP_RAISE_KEY) or 0.0),
            lower_lip_keypoints=self.settings.get(LOWER_LIP_KEYPOINTS_KEY),
            applied_raise=applied,
            lip_offsets=self.settings.get(LIP_OFFSETS_KEY),
            applied_offset=applied_offset,
            corner_hold=float(self.settings.get(CORNER_HOLD_KEY) or 0.0),
            corner_keypoints=self.settings.get(CORNER_KEYPOINTS_KEY),
            corner_window_ms=float(self.settings.get(CORNER_WINDOW_KEY) or DEFAULT_CORNER_WINDOW_MS),
            corner_state=self.corner_state,
            applied_corner=applied_corner,
        )
        if applied:
            self.applied_raises.append(float(applied[-1]))
        if applied_corner:
            self.applied_corners.append(float(applied_corner[-1]))
        if applied_offset:
            self.applied_offsets.append(float(applied_offset[-1]))

    def raise_stats(self) -> dict[str, float]:
        if not self.applied_raises:
            raise_stats = {"lower_lip_raise_mean": 0.0, "lower_lip_raise_max": 0.0}
        else:
            arr = np.asarray(self.applied_raises, dtype=np.float64)
            raise_stats = {
                "lower_lip_raise_mean": round(float(arr.mean()), 4),
                "lower_lip_raise_max": round(float(arr.max()), 4),
            }
        corner = np.asarray(self.applied_corners, dtype=np.float64) if self.applied_corners else None
        offset = np.asarray(self.applied_offsets, dtype=np.float64) if self.applied_offsets else None
        raise_stats["corner_correction_mean"] = 0.0 if corner is None else round(float(corner.mean()), 6)
        raise_stats["corner_correction_max"] = 0.0 if corner is None else round(float(corner.max()), 6)
        raise_stats["lip_offset_mean"] = 0.0 if offset is None else round(float(offset.mean()), 6)
        raise_stats["lip_offset_max"] = 0.0 if offset is None else round(float(offset.max()), 6)
        return raise_stats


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
        if (
            JOB.enabled
            and not JOB.lips_presmoothed
            and JOB.source_info_id is not None
            and id(kp_info) != JOB.source_info_id
        ):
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


def _lip_array(exp: Any) -> np.ndarray:
    return exp_as_keypoints(exp)[list(DITTO_LIP_KEYPOINT_INDICES)].astype(np.float64, copy=True)


def lip_step_max(exps: list[np.ndarray]) -> float:
    if len(exps) < 2:
        return 0.0
    lips = np.stack([_lip_array(exp) for exp in exps], axis=0)
    steps = np.max(np.abs(np.diff(lips, axis=0)), axis=(1, 2))
    return float(steps.max()) if steps.size else 0.0


def _zero_phase_smooth(lips: np.ndarray, radius: int) -> np.ndarray:
    """Symmetric triangular smooth. Edge frames hold, so a centered peak does not shift."""
    radius = max(1, int(radius))
    t = lips.shape[0]
    if t == 1:
        return lips.copy()
    ramp = np.arange(1, radius + 2, dtype=np.float64)
    kernel = np.concatenate([ramp, ramp[-2::-1]])
    kernel /= kernel.sum()
    out = np.empty_like(lips)
    pad = np.pad(lips, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    for i in range(lips.shape[1]):
        for j in range(lips.shape[2]):
            out[:, i, j] = np.convolve(pad[:, i, j], kernel, mode="valid")
    return out


def _closure_pins(lips: np.ndarray, radius: int) -> np.ndarray:
    """Pin frames that are local opening minima and clearly more closed than nearby frames."""
    y = lips[:, :, 1]
    openness = y.max(axis=1) - y.min(axis=1)
    t = len(openness)
    pins = np.zeros(t, dtype=bool)
    for i in range(t):
        lo = max(0, i - radius)
        hi = min(t, i + radius + 1)
        local = openness[lo:hi]
        floor = float(local.min())
        peak = float(local.max())
        if openness[i] > floor + 1e-6:
            continue
        if peak - openness[i] <= max(0.15 * peak, 1e-4):
            continue
        pins[i] = True
    return pins


def smooth_lip_sequence(
    exps: list[Any],
    *,
    strength: float,
    radius: int = DEFAULT_LIP_SMOOTH_LOOKAHEAD,
) -> list[np.ndarray]:
    """Zero-phase lip smooth that keeps input closures on the same frame and depth.

    Large one-frame moves are spread across the window. Closure frames are pinned
    after smoothing, then neighbouring frames are pulled toward each pinned
    closure so the lips ease in before it and ease out after it.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    copies = [copy_exp_with_shape(exp) for exp in exps]
    if strength <= 1e-12 or len(copies) == 0:
        return copies
    radius = max(1, int(radius))
    lips = np.stack([_lip_array(exp) for exp in copies], axis=0)
    smoothed = _zero_phase_smooth(lips, radius)
    mixed = (1.0 - strength) * lips + strength * smoothed
    pins = _closure_pins(lips, radius)
    mixed[pins] = lips[pins]
    for i, pinned in enumerate(pins):
        if not pinned:
            continue
        for dist in range(1, radius + 1):
            pull = strength * (1.0 - dist / float(radius + 1))
            for nb in (i - dist, i + dist):
                if nb < 0 or nb >= len(mixed) or pins[nb]:
                    continue
                mixed[nb] = (1.0 - pull) * mixed[nb] + pull * lips[i]
    mixed[pins] = lips[pins]
    lip_idx = list(DITTO_LIP_KEYPOINT_INDICES)
    out = []
    for exp, lip in zip(copies, mixed):
        kps = exp.reshape(-1, DITTO_NUM_KEYPOINTS, 3)
        kps[:, lip_idx, :] = lip.astype(kps.dtype, copy=False)
        out.append(exp)
    return out


def smooth_lip_sequence_chunked(
    exps: list[Any],
    *,
    strength: float,
    radius: int,
    chunk: int,
) -> list[np.ndarray]:
    """Apply the same local smoother while feeding frames in chunks, then flush."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-12:
        return [copy_exp_with_shape(exp) for exp in exps]
    # The smoother is a fixed window, so chunking only changes arrival order.
    # Emitting a frame once `radius` future frames exist matches the full pass
    # except at the tail, which is flushed with the frames that remain.
    held: list[Any] = []
    emitted: list[np.ndarray] = []
    produced = 0
    for start in range(0, len(exps), max(1, int(chunk))):
        held.extend(exps[start:start + max(1, int(chunk))])
        hold = live_smooth_hold_frames(radius)
        ready = len(held) - hold
        while produced < ready:
            window = held[max(0, produced - hold):produced + hold + 1]
            local = produced - max(0, produced - hold)
            smoothed = smooth_lip_sequence(window, strength=strength, radius=radius)
            emitted.append(smoothed[local])
            produced += 1
    while produced < len(held):
        window = held[max(0, produced - hold):]
        local = produced - max(0, produced - hold)
        smoothed = smooth_lip_sequence(window, strength=strength, radius=radius)
        emitted.append(smoothed[local])
        produced += 1
    return emitted


_STITCH_HOOKED = False


def live_smooth_hold_frames(radius: int) -> int:
    """Future frames needed so a live window matches the full-clip smoother.

    A frame depends on closure pins up to `radius` away, and each pin is
    detected from its own `radius` window, so the hold is `2 * radius`.
    """
    return max(1, int(radius)) * 2


def prepare_driving_frame(stitch, x_s_info, x_d_info, ctrl_kwargs) -> dict[str, Any]:
    """Run MotionStitch through mouth controls, stopping before keypoint transform.

    Matches `__call__` order: d0 capture, mix, exp fix-up, VAD, ctrl_motion,
    fade, gaze, then the existing mouth controls. Does not increment `idx`.
    """
    import copy

    import core.atomic_components.motion_stitch as ms

    kwargs = stitch._merge_kwargs(stitch.overall_ctrl_info, dict(ctrl_kwargs or {}))
    if stitch.scale_ratio is None:
        stitch.scale_b = x_s_info["scale"].item()
        stitch.scale_ratio = stitch.scale_a / stitch.scale_b
        stitch._set_scale_ratio(stitch.scale_ratio)
    if stitch.relative_d and stitch.d0 is None:
        stitch.d0 = copy.deepcopy(x_d_info)
    x_d_info = ms._mix_s_d_info(x_s_info, x_d_info, stitch.use_d_keys, stitch.d0)
    delta_eye = 0
    if stitch.drive_eye and stitch.delta_eye_arr is not None:
        delta_eye = stitch.delta_eye_arr[
            stitch.delta_eye_idx_list[stitch.idx % len(stitch.delta_eye_idx_list)]
        ][None]
    x_d_info = ms._fix_exp_for_x_d_info_v2(
        x_d_info, x_s_info, delta_eye, stitch.fix_exp_a1, stitch.fix_exp_a2, stitch.fix_exp_a3
    )
    if kwargs.get("vad_alpha", 1) < 1:
        x_d_info = ms.ctrl_vad(x_d_info, x_s_info, kwargs.get("vad_alpha", 1))
    x_d_info = ms.ctrl_motion(x_d_info, **kwargs)
    if stitch.fade_type == "d0" and stitch.fade_dst is None:
        stitch.fade_dst = copy.deepcopy(x_d_info)
    if "fade_alpha" in kwargs and stitch.fade_type in ["d0", "s"]:
        fade_alpha = kwargs["fade_alpha"]
        fade_keys = kwargs.get("fade_out_keys", stitch.fade_out_keys)
        if stitch.fade_type == "d0":
            fade_dst = stitch.fade_dst
        elif stitch.fade_dst is not None:
            fade_dst = stitch.fade_dst
        else:
            fade_dst = copy.deepcopy(x_s_info)
            if stitch.is_image_flag:
                stitch.fade_dst = fade_dst
        x_d_info = ms.fade(x_d_info, fade_dst, fade_alpha, fade_keys)
    if stitch.drive_eye:
        if stitch.pose_s is None:
            yaw_s = ms.bin66_to_degree(x_s_info["yaw"]).item()
            pitch_s = ms.bin66_to_degree(x_s_info["pitch"]).item()
            stitch.pose_s = [yaw_s, pitch_s]
        x_d_info = ms._fix_gaze(stitch.pose_s, x_d_info)
    if JOB.enabled and JOB.closed_exp is not None:
        JOB.apply_to_driving_info(x_d_info, int(stitch.idx))
    # Blink index and mouth frame use idx before this increment, same as __call__.
    stitch.idx += 1
    return x_d_info


def finish_driving_frame(stitch, x_s_info, x_d_info):
    """Transform and stitch after lips have been smoothed. idx already advanced in prepare."""
    import core.atomic_components.motion_stitch as ms

    if stitch.x_s is not None:
        x_s = stitch.x_s
    else:
        x_s = ms.transform_keypoint(x_s_info)
        if stitch.is_image_flag:
            stitch.x_s = x_s
    x_d = ms.transform_keypoint(x_d_info)
    if stitch.flag_stitching:
        x_d = stitch.stitch_net(x_s, x_d)
    return x_s, x_d


def install_lip_smooth_hook(sdk_cls) -> None:
    """Buffer driving frames before stitch so lip smoothing can look ahead."""
    global _STITCH_HOOKED
    if _STITCH_HOOKED or getattr(sdk_cls, "_lip_smooth_hooked", False):
        _STITCH_HOOKED = True
        return
    original = sdk_cls._motion_stitch_worker

    def _prepare(self, item):
        frame_idx, x_d_info, ctrl_kwargs = item
        x_s_info = self.source_info["x_s_info_lst"][frame_idx]
        info = prepare_driving_frame(self.motion_stitch, x_s_info, x_d_info, ctrl_kwargs)
        return [frame_idx, info, ctrl_kwargs, x_s_info]

    def hooked(self):
        # setup() starts this thread before the job configures mouth keys.
        # Wait until that configure finishes, then leave the queue untouched
        # when smoothing is off so the SDK worker runs unchanged.
        import time

        while not JOB.stitch_ready and not self.stop_event.is_set():
            time.sleep(0.001)
        if not JOB.stitch_ready:
            return
        if not JOB.smooth_enabled or JOB.settings is None:
            return original(self)
        import queue as queue_mod

        strength = float(JOB.settings.get(LIP_SMOOTH_KEY) or 0.0)
        radius = int(JOB.settings.get(LIP_SMOOTH_LOOKAHEAD_KEY) or DEFAULT_LIP_SMOOTH_LOOKAHEAD)
        hold = live_smooth_hold_frames(radius)
        batch_full = JOB.smooth_mode != "live"
        pending: list = []
        raw_exps: list[np.ndarray] = []
        emitted = 0
        after: list[np.ndarray] = []
        JOB.lips_presmoothed = True

        def _accept(item) -> None:
            prepared = _prepare(self, item)
            pending.append(prepared)
            raw_exps.append(copy_exp_with_shape(prepared[1]["exp"]))

        def _release(flush: bool) -> None:
            nonlocal emitted
            while emitted < len(pending):
                if not flush and len(raw_exps) - emitted <= hold:
                    break
                start = max(0, emitted - radius)
                end = len(raw_exps) if flush else min(len(raw_exps), emitted + hold + 1)
                # Use every frame the full-clip smoother would consult for this index.
                start = max(0, emitted - hold)
                window = raw_exps[start:end]
                local = emitted - start
                smoothed = smooth_lip_sequence(window, strength=strength, radius=radius)
                item = pending[emitted]
                item[1]["exp"] = smoothed[local]
                after.append(copy_exp_with_shape(smoothed[local]))
                x_s, x_d = finish_driving_frame(self.motion_stitch, item[3], item[1])
                self.warp_f3d_queue.put([item[0], x_s, x_d])
                emitted += 1

        try:
            if not batch_full:
                _release(False)
            while not self.stop_event.is_set():
                try:
                    item = self.motion_stitch_queue.get(timeout=1)
                except queue_mod.Empty:
                    continue
                if item is None:
                    break
                _accept(item)
                if not batch_full:
                    _release(False)
            JOB.lip_step_max_before = lip_step_max(raw_exps)
            if batch_full:
                smoothed = smooth_lip_sequence(raw_exps, strength=strength, radius=radius)
                for item, exp in zip(pending, smoothed):
                    item[1]["exp"] = exp
                    x_s, x_d = finish_driving_frame(self.motion_stitch, item[3], item[1])
                    self.warp_f3d_queue.put([item[0], x_s, x_d])
                JOB.lip_step_max_after = lip_step_max(smoothed)
            else:
                _release(True)
                JOB.lip_step_max_after = lip_step_max(after)
        finally:
            JOB.lips_presmoothed = False
        self.warp_f3d_queue.put(None)

    hooked._lip_smooth_hook = True  # type: ignore[attr-defined]
    sdk_cls._motion_stitch_worker = hooked
    sdk_cls._lip_smooth_hooked = True
    sdk_cls._lip_smooth_original_worker = original
    _STITCH_HOOKED = True


def lip_smooth_stats() -> dict[str, Any]:
    lookahead = DEFAULT_LIP_SMOOTH_LOOKAHEAD
    mode = None
    latency = 0
    if JOB.settings is not None:
        lookahead = int(JOB.settings.get(LIP_SMOOTH_LOOKAHEAD_KEY) or DEFAULT_LIP_SMOOTH_LOOKAHEAD)
    if JOB.smooth_enabled:
        mode = "live_lookahead" if JOB.smooth_mode == "live" else "batch_full"
        latency = (
            int(round(live_smooth_hold_frames(lookahead) * FRAME_MS))
            if JOB.smooth_mode == "live"
            else 0
        )
    return {
        "lip_step_max_before": round(float(JOB.lip_step_max_before), 6),
        "lip_step_max_after": round(float(JOB.lip_step_max_after), 6),
        "lip_smooth_mode": mode,
        "lip_smooth_latency_ms": latency,
        LIP_SMOOTH_LOOKAHEAD_KEY: lookahead,
    }


def reset_mouth_hook_for_tests() -> None:
    global _HOOKED
    _HOOKED = False
    JOB.reset()
