"""Ditto likeness-preserving PutBack masks and setup kwargs.

Modes:
  default     restore Ditto's original perimeter mask and setup kwargs
  lower_face  paste only the generated mouth/jaw onto the source crop
  full_tuned  keep the full generated face with reduced pose / expression scale

Lip neutralization:
  When a looping source video already contains talking-mouth motion, Ditto's
  MotionStitch._mix_s_d_info adds that source `exp` onto the audio driving
  expression. Replacing only the 6 lip keypoints on the *driving mix source*
  keeps warp_f3d's kp_source equal to the true per-frame geometry of f_s.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

DEFAULT_MASK_Y_START = 0.51
DEFAULT_MASK_Y_END = 0.59
DEFAULT_POSE_SCALE = 0.20
DEFAULT_EXP_SCALE = 0.90
VALID_LIKENESS_MODES = ("default", "lower_face", "full_tuned")

# Matches antgroup/ditto-talkinghead MotionStitch ctrl_vad / _fix_exp lip indices.
DITTO_LIP_KEYPOINT_INDICES = (6, 12, 14, 17, 19, 20)
DITTO_NUM_KEYPOINTS = 21
DITTO_EXP_DIM = DITTO_NUM_KEYPOINTS * 3


def ditto_perimeter_mask(size: int = 512, ratio_w: float = 0.9, ratio_h: float = 0.9) -> np.ndarray:
    """Reproduce Ditto `get_mask(size, size, 0.9, 0.9)` as a (size, size) float32 map."""
    width = height = int(size)
    w = int(width * ratio_w)
    h = int(height * ratio_h)
    x1 = (width - w) // 2
    x2 = x1 + w
    y1 = (height - h) // 2
    y2 = y1 + h

    mask = np.ones((height, width), dtype=np.float32)

    row = np.linspace(0, 0, w)[None, :]
    col = np.linspace(0, 1, y1)[:, None]
    mask[0:y1, x1:x2] = np.sqrt(row**2 + col**2).astype(np.float32)

    row = np.linspace(0, 0, w)[None, :]
    col = np.linspace(1, 0, height - y2)[:, None]
    mask[y2:height, x1:x2] = np.sqrt(row**2 + col**2).astype(np.float32)

    row = np.linspace(0, 1, x1)[None, :]
    col = np.linspace(0, 0, h)[:, None]
    mask[y1:y2, 0:x1] = np.sqrt(row**2 + col**2).astype(np.float32)

    row = np.linspace(1, 0, width - x2)[None, :]
    col = np.linspace(0, 0, h)[:, None]
    mask[y1:y2, x2:width] = np.sqrt(row**2 + col**2).astype(np.float32)

    row = np.linspace(1, 0, x1)[None, :]
    col = np.linspace(1, 0, y1)[:, None]
    mask[0:y1, 0:x1] = 1 - np.clip(np.sqrt(row**2 + col**2), 0, 1).astype(np.float32)

    row = np.linspace(0, 1, width - x2)[None, :]
    col = np.linspace(1, 0, y1)[:, None]
    mask[0:y1, x2:width] = 1 - np.clip(np.sqrt(row**2 + col**2), 0, 1).astype(np.float32)

    row = np.linspace(1, 0, x1)[None, :]
    col = np.linspace(0, 1, height - y2)[:, None]
    mask[y2:height, 0:x1] = 1 - np.clip(np.sqrt(row**2 + col**2), 0, 1).astype(np.float32)

    row = np.linspace(0, 1, width - x2)[None, :]
    col = np.linspace(0, 1, height - y2)[:, None]
    mask[y2:height, x2:width] = 1 - np.clip(np.sqrt(row**2 + col**2), 0, 1).astype(np.float32)
    return mask


def _cosine_ramp(values: np.ndarray, start: float, end: float) -> np.ndarray:
    ramp = np.zeros_like(values, dtype=np.float32)
    if end <= start:
        ramp[values >= end] = 1.0
        return ramp
    mid = (values > start) & (values < end)
    t = (values[mid] - start) / (end - start)
    ramp[mid] = (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
    ramp[values >= end] = 1.0
    return ramp


def build_ditto_lower_face_mask(
    size: int = 512,
    y_start: float = DEFAULT_MASK_Y_START,
    y_end: float = DEFAULT_MASK_Y_END,
) -> np.ndarray:
    """Lower-face PutBack mask: source eyes/forehead, generated mouth/jaw/chin.

    Starts from Ditto's perimeter taper so crop borders never show a hard box,
    then multiplies by a vertical cosine ramp and a cheek-to-jaw ellipse.
    """
    size = int(size)
    y_start = float(y_start)
    y_end = float(y_end)
    base = ditto_perimeter_mask(size)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    y_norm = yy / float(size)
    vertical = _cosine_ramp(y_norm, y_start, y_end)

    # Keep the mouth, lips, nasolabial folds, jaw, and chin inside a wide ellipse
    # while fading toward the crop sides so the generated cheeks do not stamp a box.
    cx = (size - 1) * 0.5
    cy = size * 0.74
    rx = size * 0.46
    ry = size * 0.40
    radial = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    ellipse = np.clip((1.08 - radial) / 0.22, 0.0, 1.0).astype(np.float32)
    ellipse = ellipse * ellipse * (3.0 - 2.0 * ellipse)

    mask = base * vertical * ellipse
    mask[y_norm < 0.50] = 0.0
    mask = np.clip(mask, 0.0, 1.0)
    return np.ascontiguousarray(mask, dtype=np.float32)


def likeness_mode(inp: dict[str, Any] | None = None) -> str:
    raw = (inp or {}).get("ditto_likeness_mode") or "default"
    mode = str(raw).strip().lower() or "default"
    if mode not in VALID_LIKENESS_MODES:
        raise ValueError(
            "ditto_likeness_mode must be 'default', 'lower_face', or 'full_tuned'; "
            f"got {raw!r}"
        )
    return mode


def likeness_setup_kwargs(inp: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return extra StreamSDK.setup kwargs for the requested likeness mode.

    `use_d_keys=("exp",)` leaves pitch/yaw/roll/t on the source frame so the
    generated mouth stays pose-aligned with a looping source video.
    Dict `use_d_keys` is scaled inside MotionStitch._mix_s_d_info when
    relative_d=True and d0 is set; missing keys default to 1.0 there, then
    keys absent from the dict are restored from x_s_info.
    """
    inp = inp or {}
    mode = likeness_mode(inp)
    if mode == "default":
        return {}
    if mode == "lower_face":
        return {
            "drive_eye": False,
            "relative_d": True,
            "flag_stitching": True,
            "use_d_keys": ("exp",),
        }
    pose = float(inp.get("ditto_pose_scale", DEFAULT_POSE_SCALE))
    exp = float(inp.get("ditto_exp_scale", DEFAULT_EXP_SCALE))
    return {
        "drive_eye": False,
        "relative_d": True,
        "flag_stitching": True,
        "use_d_keys": {
            "exp": exp,
            "pitch": pose,
            "yaw": pose,
            "roll": pose,
            "t": 0.0,
        },
    }


def unwrap_putback(sdk) -> Any:
    putback = getattr(sdk, "putback", None)
    inner = getattr(putback, "_inner", None)
    return inner if inner is not None else putback


def snapshot_default_mask(sdk) -> np.ndarray | None:
    putback = unwrap_putback(sdk)
    mask = getattr(putback, "mask_ori_float", None)
    if mask is None:
        return None
    return np.ascontiguousarray(np.array(mask, dtype=np.float32, copy=True))


def apply_putback_mask(
    sdk,
    inp: dict[str, Any] | None = None,
    default_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Set or restore sdk.putback.mask_ori_float for this request."""
    inp = inp or {}
    putback = unwrap_putback(sdk)
    if putback is None or not hasattr(putback, "mask_ori_float"):
        return default_mask
    if default_mask is None:
        default_mask = snapshot_default_mask(sdk)
    mode = likeness_mode(inp)
    if mode == "lower_face":
        y_start = float(inp.get("ditto_mask_y_start", DEFAULT_MASK_Y_START))
        y_end = float(inp.get("ditto_mask_y_end", DEFAULT_MASK_Y_END))
        size = int(default_mask.shape[0]) if default_mask is not None else 512
        putback.mask_ori_float = build_ditto_lower_face_mask(size=size, y_start=y_start, y_end=y_end)
    elif default_mask is not None:
        putback.mask_ori_float = np.ascontiguousarray(np.array(default_mask, dtype=np.float32, copy=True))
    return default_mask


def _as_exp_array(exp: Any) -> np.ndarray:
    arr = np.asarray(exp)
    if arr.size != DITTO_EXP_DIM:
        raise ValueError(
            f"Ditto exp must contain {DITTO_EXP_DIM} values (21 keypoints x 3); "
            f"got shape {getattr(arr, 'shape', None)}"
        )
    return arr


def exp_as_keypoints(exp: Any) -> np.ndarray:
    """Return exp as (21, 3) without changing the caller's array."""
    return _as_exp_array(exp).reshape(DITTO_NUM_KEYPOINTS, 3)


def copy_exp_with_shape(exp: Any) -> np.ndarray:
    arr = _as_exp_array(exp)
    return np.array(arr, copy=True, dtype=arr.dtype).reshape(arr.shape)


def replace_lip_keypoints(exp: Any, neutral_exp: Any) -> np.ndarray:
    """Copy `exp` and overwrite only DITTO_LIP_KEYPOINT_INDICES from `neutral_exp`.

    Accepts flattened `(..., 63)` and keypoint `(..., 21, 3)` layouts and
    returns a fresh array with the same shape and dtype as `exp`.
    """
    src = _as_exp_array(exp)
    neu = exp_as_keypoints(neutral_exp)
    out = np.array(src, copy=True, dtype=src.dtype)
    kps = out.reshape(-1, DITTO_NUM_KEYPOINTS, 3)
    lip = list(DITTO_LIP_KEYPOINT_INDICES)
    kps[:, lip, :] = neu[lip, :].astype(src.dtype, copy=False)
    return out.reshape(src.shape)


def lip_closedness_score(exp: Any) -> tuple[float, float]:
    """Smaller is more closed: vertical variance of lip keypoints, then |y| norm."""
    lips = exp_as_keypoints(exp)[list(DITTO_LIP_KEYPOINT_INDICES)]
    y = lips[:, 1].astype(np.float64, copy=False)
    return float(np.var(y)), float(np.linalg.norm(y))


def select_neutral_lip_exp(x_s_info_lst: list[dict[str, Any]]) -> np.ndarray:
    """Pick the source frame whose lip keypoints look most closed."""
    if not x_s_info_lst:
        raise ValueError("x_s_info_lst is empty; cannot select a neutral mouth frame")
    best_exp = None
    best_score = None
    for info in x_s_info_lst:
        exp = info.get("exp")
        if exp is None:
            continue
        score = lip_closedness_score(exp)
        if best_score is None or score < best_score:
            best_score = score
            best_exp = exp
    if best_exp is None:
        raise ValueError("x_s_info_lst has no exp arrays to select a neutral mouth")
    return copy_exp_with_shape(best_exp)


def neutralize_x_s_info_lips(
    x_s_info: dict[str, Any],
    neutral_exp: Any,
) -> dict[str, Any]:
    """Shallow-copy one frame dict and replace only its lip keypoints in `exp`."""
    copied = dict(x_s_info)
    if "exp" not in copied:
        raise ValueError("x_s_info is missing exp")
    copied["exp"] = replace_lip_keypoints(copied["exp"], neutral_exp)
    return copied


def neutralize_source_info_lips(
    source_info: dict[str, Any],
    neutral_exp: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Return a copy of source_info whose x_s_info_lst lip keypoints are neutralized.

    Never mutates the cached source_info, its frame dicts, or its exp arrays.
    When `neutral_exp` is omitted, the most-closed-mouth frame in
    `x_s_info_lst` is used as the constant lip reference.

    Pipeline note: do **not** feed this neutralized dict to warp_f3d as
    kp_source. Video `f_s_lst` is per-frame, and MotionStitch builds
    `x_s = transform_keypoint(x_s_info)` from the true source exp. Use
    `x_s_info_for_driving_mix` inside `_mix_s_d_info` instead.
    """
    if not isinstance(source_info, dict):
        raise TypeError("source_info must be a dict")
    frames = source_info.get("x_s_info_lst")
    if not isinstance(frames, list):
        raise ValueError("source_info is missing x_s_info_lst")
    if neutral_exp is None:
        neutral_exp = select_neutral_lip_exp(frames)
    out = dict(source_info)
    out["x_s_info_lst"] = [neutralize_x_s_info_lips(frame, neutral_exp) for frame in frames]
    return out


def x_s_info_for_driving_mix(
    x_s_info: dict[str, Any],
    neutral_exp: Any,
) -> dict[str, Any]:
    """Copy of one source frame with only lip exp replaced, for driving mix.

    MotionStitch.__call__ uses the same x_s_info for:
      1. _mix_s_d_info / _fix_exp  -> target x_d_info
      2. transform_keypoint        -> kp_source x_s for warp_f3d
    Callers must pass this copy only into the mix, and keep the original
    x_s_info for kp_source so f_s stays aligned with the true mouth geometry.
    """
    return neutralize_x_s_info_lips(x_s_info, neutral_exp)


def driving_target_exp_with_neutral_lips(
    x_s_exp: Any,
    audio_exp: Any,
    d0_exp: Any,
    neutral_exp: Any,
    *,
    relative_d: bool = True,
) -> np.ndarray:
    """Reproduce Ditto video mix+fix_exp for tests: audio lips, source non-lips.

    Video default `use_d_keys=("exp",)` and `drive_eye=False`:
      mixed = x_s.exp + (audio.exp - d0.exp)     # relative_d
      lips taken from mixed, non-lips restored from the true source exp
    Neutralizing lips on the mix source yields:
      target lips     = neutral_lips + (audio_lips - d0_lips)
      target non-lips = true source non-lips
    """
    true_exp = copy_exp_with_shape(x_s_exp)
    mix_src = replace_lip_keypoints(true_exp, neutral_exp)
    audio = _as_exp_array(audio_exp).reshape(true_exp.shape)
    if relative_d:
        d0 = _as_exp_array(d0_exp).reshape(true_exp.shape)
        mixed = mix_src + (audio.astype(mix_src.dtype, copy=False) - d0.astype(mix_src.dtype, copy=False))
    else:
        mixed = np.array(audio, copy=True, dtype=mix_src.dtype).reshape(mix_src.shape)
    target = np.array(mixed, copy=True, dtype=true_exp.dtype)
    true_kps = true_exp.reshape(-1, DITTO_NUM_KEYPOINTS, 3)
    tgt_kps = target.reshape(-1, DITTO_NUM_KEYPOINTS, 3)
    lip = set(DITTO_LIP_KEYPOINT_INDICES)
    for idx in range(DITTO_NUM_KEYPOINTS):
        if idx not in lip:
            tgt_kps[:, idx, :] = true_kps[:, idx, :]
    return target.reshape(true_exp.shape)
