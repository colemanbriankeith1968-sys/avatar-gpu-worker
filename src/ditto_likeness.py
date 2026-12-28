"""Ditto likeness-preserving PutBack masks and setup kwargs.

Modes:
  default     restore Ditto's original perimeter mask and setup kwargs
  lower_face  paste only the generated mouth/jaw onto the source crop
  full_tuned  keep the full generated face with reduced pose / expression scale
"""
from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_MASK_Y_START = 0.51
DEFAULT_MASK_Y_END = 0.59
DEFAULT_POSE_SCALE = 0.20
DEFAULT_EXP_SCALE = 0.90
VALID_LIKENESS_MODES = ("default", "lower_face", "full_tuned")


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
