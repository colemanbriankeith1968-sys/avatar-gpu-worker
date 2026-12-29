"""Optional mouth-corner lift on finished Ditto frames.

Off by default. When `ditto_corner_lift` is above 0, each frame is landmarked
and the mouth corners are lifted upward as the lips close. The correction
follows the offline prototype's corner path only: no upper-lip, lower-lip, or
pin edits.

The writer receives RGB frames from Ditto (`fmt="rgb"`). This stage keeps that
order, size, and dtype.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

CORNER_LIFT_KEY = "ditto_corner_lift"

# Prototype ran at 48 fps on frames whose eye distance was 56.9 px.
PROTOTYPE_FPS = 48.0
PROTOTYPE_EYE_PX = 56.9
CORNER_WIN_FRAMES = 36.0
LM_SIGMA_FRAMES = 1.5
LIFT_SIGMA_FRAMES = 2.0
CORNER_WIN_MS = CORNER_WIN_FRAMES / PROTOTYPE_FPS * 1000.0  # 750 ms
LM_SIGMA_MS = LM_SIGMA_FRAMES / PROTOTYPE_FPS * 1000.0  # 31.25 ms
LIFT_SIGMA_MS = LIFT_SIGMA_FRAMES / PROTOTYPE_FPS * 1000.0  # 41.67 ms

# Winning render: full lift below 2 px of opening, zero by 8 px.
OPEN_FULL_PX = 2.0
OPEN_ZERO_PX = 8.0
BASE_OP_PX = 6.0
BASE_RAMP_PX = 3.0
CORNER_MAX_PX = 3.0
FADE_RX_PX = 48.0
FADE_RY_PX = 34.0
FADE_LAT_PX = 14.0
FADE_LOW_PX = 6.0
FADE_CHIN_PX = 4.0

LEFT_CORNER = 61
RIGHT_CORNER = 291
NOSE = 2
UPPER_INNER = 13
LOWER_INNER = 14
NOSE_BASE = 164
UPPER_LIP = 0
LOWER_LIP = 17
CHIN = 152
EYE_A = 33
EYE_B = 263

LEFT_NEIGHBOURS = ((185, 0.55), (146, 0.55), (91, 0.35), (40, 0.35), (78, 0.7), (95, 0.45))
RIGHT_NEIGHBOURS = ((409, 0.55), (375, 0.55), (321, 0.35), (270, 0.35), (308, 0.7), (324, 0.45))

ANCHORS = (
    1, 2, 4, 5, 98, 327, 168, 6, 197, 195, 164, 19, 94, 141, 370,
    152, 377, 148, 176, 400, 378, 379, 365, 397, 172, 136, 150, 149,
    234, 454, 93, 323, 132, 361, 58, 288, 215, 435,
    205, 425, 50, 280, 101, 330, 118, 347,
)

# Coarse grid over the mouth crop. Upsampled with bilinear interpolation.
GRID_H = 18
GRID_W = 22
JUMP_EYE_FRAC = 0.35
EASE_MS = 160.0
GAP_FILL_MS = 200.0
# den is the smoothed speech weight behind the baseline. Normal speech on the
# reference track stays above 0.16. A pause still has den above 0.0035 at 1.5 s,
# then den collapses and the old num/max(den, 1e-3) baseline jumped to the cap.
CONF_FULL_DEN = 0.0035
CONF_ZERO_DEN = 0.0004
# Live cannot see future frames, so the speaking baseline follows the open-mouth
# corner position faster than the 750 ms batch window. The slow weight still
# decides when recent speech has run out.
LIVE_BASE_MS = 80.0
SERIES_IDS = (NOSE, UPPER_INNER, LOWER_INNER, EYE_A, EYE_B, LEFT_CORNER, RIGHT_CORNER)

_LANDMARKER = None
_LANDMARKER_FAILED = False


def parse_corner_lift(inp: dict | None) -> float:
    inp = inp or {}
    if CORNER_LIFT_KEY not in inp or inp.get(CORNER_LIFT_KEY) is None or inp.get(CORNER_LIFT_KEY) == "":
        return 0.0
    try:
        value = float(inp.get(CORNER_LIFT_KEY))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{CORNER_LIFT_KEY} must be a finite number; got {inp.get(CORNER_LIFT_KEY)!r}") from exc
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{CORNER_LIFT_KEY} must be in 0..1; got {value}")
    return value


def sigma_frames(sigma_ms: float, fps: float) -> float:
    return max(float(sigma_ms) * float(fps) / 1000.0, 1e-3)


def gaussian_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Symmetric Gaussian smooth with nearest edges, matching the prototype."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[0] == 0 or sigma <= 1e-6:
        return arr.copy()
    radius = max(1, int(math.ceil(4.0 * sigma)))
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= kernel.sum()
    pad = [(radius, radius)] + [(0, 0)] * (arr.ndim - 1)
    padded = np.pad(arr, pad, mode="edge")
    out = np.empty_like(arr)
    if arr.ndim == 1:
        out[:] = np.convolve(padded, kernel, mode="valid")
        return out
    for idx in np.ndindex(arr.shape[1:]):
        sl = (slice(None),) + idx
        out[sl] = np.convolve(padded[sl], kernel, mode="valid")
    return out


def causal_smooth_step(prev: np.ndarray | None, current: np.ndarray, sigma: float) -> np.ndarray:
    """One causal EMA step whose time constant matches the Gaussian sigma."""
    cur = np.asarray(current, dtype=np.float64)
    if prev is None:
        return cur.copy()
    alpha = 1.0 - math.exp(-1.0 / max(float(sigma), 1e-3))
    return (1.0 - alpha) * np.asarray(prev, dtype=np.float64) + alpha * cur


def eye_distance(landmarks: np.ndarray) -> float:
    delta = landmarks[EYE_A] - landmarks[EYE_B]
    dist = float(np.linalg.norm(delta))
    return dist if dist > 1.0 else PROTOTYPE_EYE_PX


def _scale(landmarks: np.ndarray) -> float:
    return eye_distance(landmarks) / PROTOTYPE_EYE_PX


def corner_lift_series(
    landmarks: np.ndarray,
    *,
    strength: float,
    fps: float,
    causal: bool = False,
) -> np.ndarray:
    """Return per-frame upward lift in pixels for corners 61 and 291.

    `landmarks` is (T, N, 2). Batch uses the prototype's symmetric baseline.
    Live uses a causal trailing baseline and causal smoothing.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    n = lm.shape[0]
    lifts = np.zeros((n, 2), dtype=np.float64)
    if n == 0 or strength <= 1e-12:
        return lifts
    scale = np.array([_scale(lm[i]) for i in range(n)], dtype=np.float64)
    if causal:
        # Live uses the current landmarks. Extra causal landmark smoothing only adds lag.
        smoothed = lm
    else:
        smoothed = lm.copy()
        sig = sigma_frames(LM_SIGMA_MS, fps)
        for idx in SERIES_IDS:
            smoothed[:, idx, :] = gaussian_smooth(lm[:, idx, :], sig)
    nose_y = smoothed[:, NOSE, 1]
    opening = np.linalg.norm(smoothed[:, UPPER_INNER] - smoothed[:, LOWER_INNER], axis=1)
    o0 = OPEN_FULL_PX * scale
    o1 = OPEN_ZERO_PX * scale
    cw = np.clip((o1 - opening) / np.maximum(o1 - o0, 1e-6), 0.0, 1.0)
    if causal:
        prev_cw = None
        sig = sigma_frames(LM_SIGMA_MS, fps)
        smoothed_cw = np.empty(n, dtype=np.float64)
        for i in range(n):
            prev_cw = causal_smooth_step(prev_cw, np.array([cw[i]]), sig)
            smoothed_cw[i] = float(prev_cw[0])
        cw = smoothed_cw
    else:
        cw = gaussian_smooth(cw, sigma_frames(LM_SIGMA_MS, fps))
    base_op = BASE_OP_PX * scale
    ramp = BASE_RAMP_PX * scale
    weight = np.clip((opening - base_op) / np.maximum(ramp, 1e-6), 0.0, 1.0)
    win = sigma_frames(CORNER_WIN_MS, fps)
    for side, idx in enumerate((LEFT_CORNER, RIGHT_CORNER)):
        cy = smoothed[:, idx, 1] - nose_y
        if causal:
            base = np.empty(n, dtype=np.float64)
            held = None
            den = 0.0
            alpha = 1.0 - math.exp(-1.0 / max(win, 1e-3))
            fast = 1.0 - math.exp(-1.0 / max(sigma_frames(LIVE_BASE_MS, fps), 1e-3))
            den_arr = np.empty(n, dtype=np.float64)
            for i in range(n):
                if held is None:
                    held = float(cy[i])
                elif weight[i] > 0.05:
                    held = (1.0 - fast) * held + fast * float(cy[i])
                den = (1.0 - alpha) * den + alpha * float(weight[i])
                base[i] = held
                den_arr[i] = den
            den = den_arr
        else:
            num = gaussian_smooth(cy * weight, win)
            den = gaussian_smooth(weight, win)
            base = num / np.maximum(den, 1e-3)
        conf = np.clip((den - CONF_ZERO_DEN) / (CONF_FULL_DEN - CONF_ZERO_DEN), 0.0, 1.0)
        conf = conf * conf * (3.0 - 2.0 * conf)
        if causal:
            prev_c = None
            smoothed_conf = np.empty(n, dtype=np.float64)
            sig_c = sigma_frames(LIFT_SIGMA_MS, fps)
            for i in range(n):
                prev_c = causal_smooth_step(prev_c, np.array([conf[i]]), sig_c)
                smoothed_conf[i] = float(prev_c[0])
            conf = smoothed_conf
        else:
            conf = gaussian_smooth(conf, sigma_frames(LIFT_SIGMA_MS, fps))
        lift = np.clip(cy - base, 0.0, None) * float(strength) * cw * conf
        cap = CORNER_MAX_PX * scale
        lift = np.clip(lift, 0.0, cap)
        if causal:
            prev_l = None
            sig = sigma_frames(LIFT_SIGMA_MS, fps)
            out = np.empty(n, dtype=np.float64)
            for i in range(n):
                prev_l = causal_smooth_step(prev_l, np.array([lift[i]]), sig)
                out[i] = float(prev_l[0])
            lift = out
        else:
            lift = gaussian_smooth(lift, sigma_frames(LIFT_SIGMA_MS, fps))
        lifts[:, side] = np.clip(lift, 0.0, cap)
    return lifts


def _fill_short_gaps(items: list[np.ndarray | None], fps: float) -> list[np.ndarray | None]:
    """Linearly fill landmark gaps up to GAP_FILL_MS. Longer gaps stay empty."""
    out = list(items)
    max_gap = max(1, int(round(GAP_FILL_MS * float(fps) / 1000.0)))
    n = len(out)
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < n and out[j] is None:
            j += 1
        gap = j - i
        if i > 0 and j < n and gap <= max_gap and out[i - 1] is not None and out[j] is not None:
            left = out[i - 1]
            right = out[j]
            for k in range(gap):
                t = (k + 1) / float(gap + 1)
                out[i + k] = (1.0 - t) * left + t * right
        i = j
    return out


def _control_displacements(landmarks: np.ndarray, lifts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    dys = []
    for side, idx in enumerate((LEFT_CORNER, RIGHT_CORNER)):
        lift = float(lifts[side])
        pts.append(landmarks[idx])
        dys.append(-lift)
        neighbours = LEFT_NEIGHBOURS if idx == LEFT_CORNER else RIGHT_NEIGHBOURS
        for nb, frac in neighbours:
            pts.append(landmarks[nb])
            dys.append(-lift * frac)
    for idx in ANCHORS:
        pts.append(landmarks[idx])
        dys.append(0.0)
    return np.asarray(pts, dtype=np.float64), np.asarray(dys, dtype=np.float64)


def _tps_weights(pts: np.ndarray, values: np.ndarray, smoothing: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    n = pts.shape[0]
    diff = pts[:, None, :] - pts[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    kernel = np.zeros_like(r2)
    positive = r2 > 1e-12
    kernel[positive] = r2[positive] * np.log(r2[positive])
    kernel.flat[:: n + 1] += float(smoothing)
    p = np.concatenate([np.ones((n, 1)), pts], axis=1)
    lhs = np.zeros((n + 3, n + 3), dtype=np.float64)
    lhs[:n, :n] = kernel
    lhs[:n, n:] = p
    lhs[n:, :n] = p.T
    rhs = np.zeros(n + 3, dtype=np.float64)
    rhs[:n] = values
    try:
        sol = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return sol[:n], sol[n:]


def _tps_eval(pts: np.ndarray, weights: np.ndarray, affine: np.ndarray, query: np.ndarray) -> np.ndarray:
    diff = query[:, None, :] - pts[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    kernel = np.zeros_like(r2)
    positive = r2 > 1e-12
    kernel[positive] = r2[positive] * np.log(r2[positive])
    return kernel @ weights + affine[0] + query @ affine[1:]


def _fade_mask(landmarks: np.ndarray, yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
    scale = _scale(landmarks)
    mc = 0.5 * (landmarks[LEFT_CORNER] + landmarks[RIGHT_CORNER])
    top_zero = float(landmarks[NOSE_BASE, 1])
    top_full = float(landmarks[UPPER_LIP, 1])
    vy = np.clip((yy - top_zero) / max(top_full - top_zero, 1.0), 0.0, 1.0)
    lat = np.clip((FADE_RX_PX * scale - np.abs(xx - mc[0])) / max(FADE_LAT_PX * scale, 1.0), 0.0, 1.0)
    chin = float(landmarks[CHIN, 1])
    low_full = float(landmarks[LOWER_LIP, 1]) + FADE_LOW_PX * scale
    low = np.clip((chin - FADE_CHIN_PX * scale - yy) / max(chin - FADE_CHIN_PX * scale - low_full, 1.0), 0.0, 1.0)
    fade = vy * lat * low
    return fade * fade * (3.0 - 2.0 * fade)


def mouth_crop_box(landmarks: np.ndarray, height: int, width: int) -> tuple[int, int, int, int]:
    scale = _scale(landmarks)
    xs = landmarks[[LEFT_CORNER, RIGHT_CORNER, UPPER_LIP, LOWER_LIP, NOSE_BASE, CHIN], 0]
    ys = landmarks[[LEFT_CORNER, RIGHT_CORNER, UPPER_LIP, LOWER_LIP, NOSE_BASE, CHIN], 1]
    pad_x = FADE_RX_PX * scale
    pad_y = FADE_RY_PX * scale
    x0 = int(max(0, math.floor(float(xs.min()) - pad_x)))
    x1 = int(min(width, math.ceil(float(xs.max()) + pad_x)))
    y0 = int(max(0, math.floor(float(ys.min()) - pad_y)))
    y1 = int(min(height, math.ceil(float(ys.max()) + pad_y)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0, 0, width, height
    return x0, y0, x1, y1


def displacement_field(
    landmarks: np.ndarray,
    lifts: np.ndarray,
    height: int,
    width: int,
    *,
    coarse: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Return dy, dx over the mouth crop. dx stays 0; lift is upward only."""
    x0, y0, x1, y1 = mouth_crop_box(landmarks, height, width)
    crop_h = y1 - y0
    crop_w = x1 - x0
    pts, dys = _control_displacements(landmarks, lifts)
    weights, affine = _tps_weights(pts, dys)
    if coarse:
        gy = np.linspace(y0, y1 - 1, GRID_H)
        gx = np.linspace(x0, x1 - 1, GRID_W)
        grid_y, grid_x = np.meshgrid(gy, gx, indexing="ij")
        query = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
        coarse_dy = _tps_eval(pts, weights, affine, query).reshape(GRID_H, GRID_W)
        import cv2

        dy = cv2.resize(coarse_dy.astype(np.float32), (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
    else:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        query = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
        dy = _tps_eval(pts, weights, affine, query).reshape(crop_h, crop_w).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    fade = _fade_mask(landmarks, yy.astype(np.float64), xx.astype(np.float64)).astype(np.float32)
    dy = dy * fade
    # Upward lift only: image y grows downward, so dy must be <= 0.
    dy = np.minimum(dy, 0.0)
    dx = np.zeros_like(dy)
    return dy, dx, (x0, y0, x1, y1)


def apply_lift(frame: np.ndarray, landmarks: np.ndarray, lifts: np.ndarray) -> tuple[np.ndarray, float]:
    """Warp one RGB frame. Returns the frame and the max upward lift in px."""
    import cv2

    if float(np.max(lifts)) < 0.02:
        return frame, 0.0
    height, width = frame.shape[:2]
    dy, dx, (x0, y0, x1, y1) = displacement_field(landmarks, lifts, height, width, coarse=True)
    crop = frame[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    mapped = cv2.remap(
        crop,
        xx - x0 - dx,
        yy - y0 - dy,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    out = np.array(frame, copy=True)
    out[y0:y1, x0:x1] = mapped
    return out, float(np.max(-dy))


def _load_landmarker():
    global _LANDMARKER, _LANDMARKER_FAILED
    if _LANDMARKER is not None or _LANDMARKER_FAILED:
        return _LANDMARKER
    try:
        import mediapipe as mp

        # solutions.face_mesh ships its model inside the package. No download.
        _LANDMARKER = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
        )
    except Exception:
        _LANDMARKER_FAILED = True
        _LANDMARKER = None
    return _LANDMARKER


def detect_landmarks(rgb: np.ndarray) -> np.ndarray | None:
    mesh = _load_landmarker()
    if mesh is None:
        return None
    height, width = rgb.shape[:2]
    result = mesh.process(np.ascontiguousarray(rgb))
    if not result.multi_face_landmarks:
        return None
    pts = result.multi_face_landmarks[0].landmark
    out = np.zeros((468, 2), dtype=np.float64)
    for i, lm in enumerate(pts[:468]):
        out[i, 0] = float(lm.x) * width
        out[i, 1] = float(lm.y) * height
    return out


class CornerLiftJob:
    """Per-job corner lift. Batch holds a finite window; live is causal."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.strength = 0.0
        self.mode = "batch"
        self.fps = 25.0
        self.frames: list[np.ndarray] = []
        self.landmarks: list[np.ndarray | None] = []
        self.emitted = 0
        self.frames_corrected = 0
        self.frames_skipped = 0
        self.lift_sum = 0.0
        self.lift_max = 0.0
        self.warp_ms = 0.0
        self.landmark_ms = 0.0
        self.timed_frames = 0
        self.prev_landmarks: np.ndarray | None = None
        self.live_lm: np.ndarray | None = None
        self.live_cw: np.ndarray | None = None
        self.live_lift = np.zeros(2, dtype=np.float64)
        self.live_base_num = np.zeros(2, dtype=np.float64)
        self.live_base_den = np.zeros(2, dtype=np.float64)
        self.live_base = np.zeros(2, dtype=np.float64)
        self.live_base_ready = False
        self.ease = 1.0
        self.last_lifts = np.zeros(2, dtype=np.float64)
        self.last_good: np.ndarray | None = None
        self.jump_candidate: np.ndarray | None = None
        self.lift_trace: list[float] = []
        self.live_conf = 0.0
        self._series_ready = False
        self._cached_lm: list[np.ndarray | None] = []
        self._cached_lift: list[np.ndarray] = []

    @property
    def enabled(self) -> bool:
        return self.strength > 1e-12

    def configure(self, strength: float, *, mode: str, fps: float = 25.0) -> None:
        self.reset()
        self.strength = float(strength)
        self.mode = "live" if mode == "live" else "batch"
        self.fps = float(fps) if fps else 25.0

    def stats(self) -> dict[str, Any]:
        n = max(self.timed_frames, 1)
        corrected = max(self.frames_corrected, 1)
        return {
            CORNER_LIFT_KEY: round(float(self.strength), 4),
            "lift_mean_px": round(self.lift_sum / corrected, 4) if self.frames_corrected else 0.0,
            "lift_max_px": round(float(self.lift_max), 4),
            "frames_corrected": int(self.frames_corrected),
            "frames_skipped": int(self.frames_skipped),
            "ms_per_frame": round((self.warp_ms + self.landmark_ms) / n, 3),
            "warp_ms_per_frame": round(self.warp_ms / n, 3),
            "landmark_ms_per_frame": round(self.landmark_ms / n, 3),
            "mode": self.mode if self.enabled else None,
        }

    def _lookahead(self) -> int:
        win = sigma_frames(CORNER_WIN_MS, self.fps)
        lift = sigma_frames(LIFT_SIGMA_MS, self.fps)
        return max(2, int(math.ceil(4.0 * win + 4.0 * lift)))

    def _note(self, lift_px: float, corrected: bool) -> None:
        if corrected and lift_px >= 0.02:
            self.frames_corrected += 1
            self.lift_sum += lift_px
            self.lift_max = max(self.lift_max, lift_px)

    def _jump(self, landmarks: np.ndarray) -> bool:
        if self.prev_landmarks is None:
            return False
        limit = JUMP_EYE_FRAC * eye_distance(landmarks)
        for idx in (LEFT_CORNER, RIGHT_CORNER, NOSE):
            if float(np.linalg.norm(landmarks[idx] - self.prev_landmarks[idx])) > limit:
                return True
        return False

    def _detect(self, frame: np.ndarray) -> np.ndarray | None:
        t0 = time.perf_counter()
        try:
            found = detect_landmarks(frame)
        except Exception:
            found = None
        self.landmark_ms += (time.perf_counter() - t0) * 1000.0
        return found

    def push(self, frame: np.ndarray, landmarks: np.ndarray | None = None) -> list[np.ndarray]:
        """Accept one RGB frame. Live returns it immediately. Batch may hold it."""
        if not self.enabled:
            return [frame]
        src = np.asarray(frame)
        if landmarks is None:
            landmarks = self._detect(src)
        if landmarks is not None and self._jump(landmarks):
            if self.jump_candidate is not None and not self._far(landmarks, self.jump_candidate):
                # The face stayed at the new position, so accept it.
                self.jump_candidate = None
            else:
                self.jump_candidate = np.asarray(landmarks, dtype=np.float64)
                landmarks = None
        elif landmarks is not None:
            self.jump_candidate = None
        if landmarks is None:
            step = (1000.0 / self.fps) / EASE_MS
            self.ease = max(0.0, self.ease - step)
        else:
            self.prev_landmarks = landmarks
            self.last_good = landmarks
            step = (1000.0 / self.fps) / EASE_MS
            self.ease = min(1.0, self.ease + step)
        if self.mode == "live":
            if landmarks is None:
                self.frames_skipped += 1
            out = self._live_frame(src, landmarks)
            self.timed_frames += 1
            return [out]
        self.frames.append(src)
        self.landmarks.append(None if landmarks is None else np.asarray(landmarks, dtype=np.float64))
        self._series_ready = False
        ready = []
        hold = self._lookahead()
        while self.emitted < len(self.frames) and len(self.frames) - self.emitted > hold:
            ready.append(self._emit_batch(self.emitted))
            self.emitted += 1
        self._trim()
        return ready

    def flush(self) -> list[np.ndarray]:
        if not self.enabled or self.mode == "live":
            return []
        ready = []
        while self.emitted < len(self.frames):
            ready.append(self._emit_batch(self.emitted))
            self.emitted += 1
        self.frames.clear()
        self.landmarks.clear()
        return ready

    def _trim(self) -> None:
        keep_from = max(0, self.emitted - self._lookahead())
        if keep_from <= 0:
            return
        self.frames = self.frames[keep_from:]
        self.landmarks = self.landmarks[keep_from:]
        self.emitted -= keep_from
        self._series_ready = False

    def _far(self, a: np.ndarray, b: np.ndarray) -> bool:
        limit = JUMP_EYE_FRAC * eye_distance(a)
        for idx in (LEFT_CORNER, RIGHT_CORNER, NOSE):
            if float(np.linalg.norm(a[idx] - b[idx])) > limit:
                return True
        return False

    def _prepare_batch_series(self) -> None:
        if self._series_ready:
            return
        filled = _fill_short_gaps(self.landmarks, self.fps)
        n = len(filled)
        self._cached_lm = filled
        self._cached_lift = [np.zeros(2, dtype=np.float64) for _ in range(n)]
        i = 0
        while i < n:
            if filled[i] is None:
                i += 1
                continue
            j = i
            while j < n and filled[j] is not None:
                j += 1
            stacked = np.stack(filled[i:j], axis=0)
            lifts = corner_lift_series(stacked, strength=self.strength, fps=self.fps, causal=False)
            ease_n = max(1, int(round(EASE_MS * self.fps / 1000.0)))
            for k in range(j - i):
                gain = 1.0
                if i > 0 and filled[i - 1] is None:
                    gain = min(gain, (k + 1) / float(ease_n))
                if j < n and filled[j] is None:
                    gain = min(gain, (j - i - k) / float(ease_n))
                self._cached_lift[i + k] = lifts[k] * gain
            i = j
        self._series_ready = True

    def _emit_batch(self, index: int) -> np.ndarray:
        frame = self.frames[index]
        t0 = time.perf_counter()
        try:
            self._prepare_batch_series()
            landmarks = self._cached_lm[index]
            if landmarks is None:
                self.frames_skipped += 1
                self.lift_trace.append(0.0)
                self.warp_ms += (time.perf_counter() - t0) * 1000.0
                self.timed_frames += 1
                return frame
            lifts = self._cached_lift[index]
            out, lift_px = apply_lift(frame, landmarks, lifts)
            self.lift_trace.append(float(np.max(lifts)))
            self._note(lift_px, True)
            self.warp_ms += (time.perf_counter() - t0) * 1000.0
            self.timed_frames += 1
            return out
        except Exception:
            self.frames_skipped += 1
            self.warp_ms += (time.perf_counter() - t0) * 1000.0
            self.timed_frames += 1
            return frame

    def _live_frame(self, frame: np.ndarray, landmarks: np.ndarray | None) -> np.ndarray:
        t0 = time.perf_counter()
        try:
            if landmarks is None:
                if self.last_good is None or float(np.max(self.last_lifts)) < 0.02 or self.ease <= 0.0:
                    self.lift_trace.append(0.0)
                    self.warp_ms += (time.perf_counter() - t0) * 1000.0
                    return frame
                use = self.last_lifts * self.ease
                out, lift_px = apply_lift(frame, self.last_good, use)
                self.lift_trace.append(float(np.max(use)))
                self._note(lift_px, True)
                self.warp_ms += (time.perf_counter() - t0) * 1000.0
                return out
            if self.last_good is None:
                self.warp_ms += (time.perf_counter() - t0) * 1000.0
                return frame
            lm = np.asarray(landmarks, dtype=np.float64)
            sig = sigma_frames(LM_SIGMA_MS, self.fps)
            scale = _scale(lm)
            opening = float(np.linalg.norm(lm[UPPER_INNER] - lm[LOWER_INNER]))
            o0 = OPEN_FULL_PX * scale
            o1 = OPEN_ZERO_PX * scale
            cw = float(np.clip((o1 - opening) / max(o1 - o0, 1e-6), 0.0, 1.0))
            self.live_cw = causal_smooth_step(self.live_cw, np.array([cw]), sig)
            cw = float(self.live_cw[0])
            weight = float(np.clip((opening - BASE_OP_PX * scale) / max(BASE_RAMP_PX * scale, 1e-6), 0.0, 1.0))
            win = sigma_frames(CORNER_WIN_MS, self.fps)
            alpha = 1.0 - math.exp(-1.0 / max(win, 1e-3))
            fast = 1.0 - math.exp(-1.0 / max(sigma_frames(LIVE_BASE_MS, self.fps), 1e-3))
            lifts = np.zeros(2, dtype=np.float64)
            cap = CORNER_MAX_PX * scale
            for side, idx in enumerate((LEFT_CORNER, RIGHT_CORNER)):
                cy = float(lm[idx, 1] - lm[NOSE, 1])
                if not self.live_base_ready:
                    self.live_base[side] = cy
                elif weight > 0.05:
                    self.live_base[side] = (1.0 - fast) * self.live_base[side] + fast * cy
                self.live_base_den[side] = (1.0 - alpha) * self.live_base_den[side] + alpha * weight
                den = self.live_base_den[side]
                base = float(self.live_base[side])
                conf = float(np.clip((den - CONF_ZERO_DEN) / (CONF_FULL_DEN - CONF_ZERO_DEN), 0.0, 1.0))
                conf = conf * conf * (3.0 - 2.0 * conf)
                raw = min(max(cy - base, 0.0) * self.strength * cw * conf, cap)
                lifts[side] = raw
            self.live_base_ready = True
            lift_sig = sigma_frames(LIFT_SIGMA_MS, self.fps)
            self.live_lift = causal_smooth_step(self.live_lift, lifts, lift_sig)
            use = np.clip(self.live_lift, 0.0, cap) * self.ease
            self.last_lifts = use.copy()
            out, lift_px = apply_lift(frame, lm, use)
            self.lift_trace.append(float(np.max(use)))
            self._note(lift_px, True)
            self.warp_ms += (time.perf_counter() - t0) * 1000.0
            return out
        except Exception:
            self.frames_skipped += 1
            self.warp_ms += (time.perf_counter() - t0) * 1000.0
            return frame


JOB = CornerLiftJob()


def reset_landmarker_for_tests() -> None:
    global _LANDMARKER, _LANDMARKER_FAILED
    _LANDMARKER = None
    _LANDMARKER_FAILED = False
    JOB.reset()
