"""RunPod Serverless worker: batch MP4 and live chunked audio-to-frame.

One container, two modes:
  mode=batch  reference image/face_id + audio -> MP4 + timing telemetry
  mode=live   chunked audio -> streamed JPEG frames, face setup cached by face_id
  mode=health readiness probe (no inference)

Backends: MODEL_BACKEND=ditto (default) or musetalk.
Per-request `backend` (`ditto` or `musetalk`) overrides MODEL_BACKEND for
health and batch so one worker can serve both models.
"""
from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from collections import OrderedDict
from pathlib import Path

import numpy as np

# Compatibility shim for antgroup/ditto-talkinghead when running on numpy 1.26.x
for _alias, _target in (
    ("atan2", "arctan2"),
    ("atan", "arctan"),
    ("asin", "arcsin"),
    ("acos", "arccos"),
    ("asinh", "arcsinh"),
    ("acosh", "arccosh"),
    ("atanh", "arctanh"),
    ("pow", "power"),
    ("concat", "concatenate"),
    ("bitwise_invert", "invert"),
):
    if not hasattr(np, _alias) and hasattr(np, _target):
        setattr(np, _alias, getattr(np, _target))

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import models as model_store
from ditto_mouth import (
    JOB as MOUTH_JOB,
    closed_exp_from_source_frames,
    install_mouth_hook,
    install_lip_smooth_hook,
    lip_smooth_requested,
    lip_smooth_stats,
    mouth_metrics,
    mouth_pose_requested,
    parse_mouth_settings,
    pause_close_weights,
)
from ditto_corner_lift import JOB as CORNER_JOB
from ditto_corner_lift import parse_corner_lift
from ditto_smile import build_smile_ctrl_info
from ditto_likeness import (
    apply_putback_mask,
    copy_exp_with_shape,
    likeness_mode,
    likeness_setup_kwargs,
    select_neutral_lip_exp,
    snapshot_default_mask,
    x_s_info_for_driving_mix,
)
from models import JobInput

WORKER_BOOT = time.perf_counter()
BACKEND = os.environ.get("MODEL_BACKEND", "ditto").strip().lower()

_STATE = {
    "ready": False,
    "backend": BACKEND,
    "load_ms": None,
    "weights_source": None,
    "runtime": None,
    "lip_smooth_hook": False,
    "gpu_name": None,
    "error": None,
    "sdk": None,
    "ckpt": None,
    "cfg": None,
    "data_root": None,
    "putback_mask_default": None,
}
_FACE_CACHE: dict[str, dict] = {}
_SOURCE_INFO_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_SOURCE_INFO_CACHE_MAX = 16
_JOB_FACE_CACHE_HIT = False
_JOB_NEUTRALIZE_SOURCE_LIPS = False
_JOB_NEUTRAL_EXP: np.ndarray | None = None
_NEUTRAL_LIP_MIX_HOOKED = False
_DEFAULT_CHUNKSIZE = (3, 5, 2)
_SETUP_OPTIONAL_KEYS = ("overlap_v2", "max_size", "crop_scale", "emo", "fade_in", "fade_out")
_VALID_ENCODERS = ("ultrafast", "nvenc", "jpeg_only", "imageio")
_PIPELINE_STAGES = ("audio2motion", "motion_stitch", "warp_f3d", "decode_f3d", "putback", "writer")
_PIPELINE_LOCK = threading.Lock()
_PIPELINE_MS: dict[str, dict[str, float | int]] = {
    stage: {"total_ms": 0.0, "calls": 0} for stage in _PIPELINE_STAGES
}
_NVENC_OK: bool | None = None
_VALID_BACKENDS = ("ditto", "musetalk")
_MUSETALK = {
    "ready": False,
    "load_ms": None,
    "weights_source": None,
    "ckpt": None,
    "engine": None,
    "error": None,
}
_MUSETALK_LOCK = threading.Lock()


def gpu_name() -> str:
    if _STATE["gpu_name"]:
        return _STATE["gpu_name"]
    try:
        import torch

        if torch.cuda.is_available():
            _STATE["gpu_name"] = torch.cuda.get_device_name(0)
        else:
            _STATE["gpu_name"] = "cpu"
    except Exception:
        _STATE["gpu_name"] = "unknown"
    return _STATE["gpu_name"]


def _clamp_int(value, lo: int, hi: int, default: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = default
    return max(lo, min(hi, n))


def _sampling_timesteps(inp: dict | None = None) -> int:
    inp = inp or {}
    if inp.get("sampling_timesteps") is not None:
        return _clamp_int(inp.get("sampling_timesteps"), 5, 50, 15)
    return _clamp_int(os.environ.get("DITTO_SAMPLING_TIMESTEPS", "15"), 5, 50, 15)


def _parse_chunksize(raw, default: tuple[int, int, int] = _DEFAULT_CHUNKSIZE) -> tuple[int, int, int]:
    if raw is None or raw == "":
        return default
    if isinstance(raw, str):
        raw = [p for p in raw.replace("x", ",").replace(" ", ",").split(",") if p]
    try:
        vals = tuple(int(v) for v in raw)
    except (TypeError, ValueError):
        return default
    if len(vals) != 3 or min(vals) <= 0:
        return default
    return vals  # type: ignore[return-value]


def _chunksize(inp: dict | None = None) -> tuple[int, int, int]:
    inp = inp or {}
    if inp.get("chunksize") is not None:
        return _parse_chunksize(inp.get("chunksize"))
    env = os.environ.get("DITTO_CHUNKSIZE")
    if env:
        return _parse_chunksize(env)
    return _DEFAULT_CHUNKSIZE


def _encoder(inp: dict | None = None) -> str:
    """Resolve batch video encoder from request, env DITTO_ENCODER, or ultrafast."""
    inp = inp or {}
    raw = inp.get("encoder")
    if raw is None or raw == "":
        raw = os.environ.get("DITTO_ENCODER", "ultrafast")
    enc = str(raw).strip().lower()
    if enc not in _VALID_ENCODERS:
        return "ultrafast"
    return enc


def _reset_pipeline_ms() -> None:
    with _PIPELINE_LOCK:
        for stage in _PIPELINE_STAGES:
            _PIPELINE_MS[stage] = {"total_ms": 0.0, "calls": 0}


def _pipeline_ms_snapshot() -> dict:
    out = {}
    with _PIPELINE_LOCK:
        for stage in _PIPELINE_STAGES:
            calls = int(_PIPELINE_MS[stage]["calls"])
            total = float(_PIPELINE_MS[stage]["total_ms"])
            out[stage] = {
                "total_ms": int(round(total)),
                "calls": calls,
                "avg_ms": round((total / calls) if calls else 0.0, 3),
            }
    return out


def _record_pipeline_ms(stage: str, elapsed_ms: float) -> None:
    with _PIPELINE_LOCK:
        stats = _PIPELINE_MS.setdefault(stage, {"total_ms": 0.0, "calls": 0})
        stats["total_ms"] = float(stats["total_ms"]) + float(elapsed_ms)
        stats["calls"] = int(stats["calls"]) + 1


class _TimingProxy:
    """Time a Ditto callable while forwarding attributes and assignment to inner."""

    def __init__(self, inner, stage: str):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_stage", stage)

    def __call__(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return self._inner(*args, **kwargs)
        finally:
            _record_pipeline_ms(self._stage, (time.perf_counter() - t0) * 1000.0)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        if name in ("_inner", "_stage"):
            object.__setattr__(self, name, value)
            return
        setattr(self._inner, name, value)

    def __delattr__(self, name):
        if name in ("_inner", "_stage"):
            object.__delattr__(self, name)
            return
        delattr(self._inner, name)


def _unwrap_timing(obj):
    if isinstance(obj, _TimingProxy):
        return obj._inner
    return obj


def _wrap_sdk_pipeline(sdk) -> None:
    """Wrap Ditto's persistent stage callables so per-job timings can accumulate."""
    for name in ("audio2motion", "motion_stitch", "warp_f3d", "decode_f3d", "putback"):
        comp = getattr(sdk, name, None)
        if comp is None or isinstance(comp, _TimingProxy):
            continue
        try:
            setattr(sdk, name, _TimingProxy(comp, name))
        except Exception as exc:
            print(f"pipeline wrap skipped for {name}: {exc}", flush=True)


def _wrap_writer(sdk) -> None:
    writer = getattr(sdk, "writer", None)
    if writer is None or isinstance(writer, _TimingProxy):
        return
    try:
        sdk.writer = _TimingProxy(writer, "writer")
    except Exception as exc:
        print(f"pipeline wrap skipped for writer: {exc}", flush=True)


def _close_quietly(obj) -> None:
    inner = _unwrap_timing(obj)
    if inner is None or not hasattr(inner, "close"):
        return
    try:
        inner.close()
    except Exception:
        pass


def _as_rgb_uint8(img, fmt: str = "rgb") -> np.ndarray:
    frame = np.asarray(img)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError(f"expected HxWx3 frame, got shape {getattr(frame, 'shape', None)}")
    frame = frame[..., :3]
    if fmt == "bgr":
        frame = frame[..., ::-1]
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    h, w = frame.shape[:2]
    if h % 2 or w % 2:
        frame = frame[: h - (h % 2), : w - (w % 2)]
    return np.ascontiguousarray(frame)


def _nvenc_available() -> bool:
    """Return True when h264_nvenc can actually open; cache the probe result."""
    global _NVENC_OK
    if _NVENC_OK is not None:
        return _NVENC_OK
    try:
        probe = subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.04",
                "-frames:v", "1",
                "-c:v", "h264_nvenc", "-preset", "p1", "-tune", "ll", "-cq", "23",
                "-pix_fmt", "yuv420p", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=8,
        )
        _NVENC_OK = probe.returncode == 0
    except Exception:
        _NVENC_OK = False
    return bool(_NVENC_OK)


class FastFFmpegWriter:
    """Pipe RGB24 frames to ffmpeg, or count JPEG-only frames without writing MP4."""

    def __init__(self, video_path, fps: int = 25, encoder: str = "ultrafast"):
        self.video_path = str(video_path) if video_path is not None else ""
        self.fps = int(fps) if fps else 25
        requested = str(encoder or "ultrafast").strip().lower()
        if requested not in _VALID_ENCODERS or requested == "imageio":
            requested = "ultrafast"
        self.requested_encoder = requested
        self.encoder = requested
        self.frames_generated = 0
        self.proc = None
        self._width = None
        self._height = None
        self._closed = False

    def _ffmpeg_cmd(self, encoder: str) -> list[str]:
        cmd = [
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self._width}x{self._height}",
            "-r", str(self.fps),
            "-i", "-",
        ]
        if encoder == "nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p1", "-tune", "ll", "-cq", "23", "-pix_fmt", "yuv420p"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "23", "-pix_fmt", "yuv420p"]
        cmd.append(self.video_path)
        return cmd

    def _spawn(self, encoder: str):
        if not self.video_path:
            raise RuntimeError("FastFFmpegWriter requires an output path")
        parent = Path(self.video_path).parent
        if str(parent):
            parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            self._ffmpeg_cmd(encoder),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.perf_counter() + 0.15
        while time.perf_counter() < deadline:
            rc = proc.poll()
            if rc is not None:
                err = b""
                try:
                    err = proc.stderr.read() if proc.stderr is not None else b""
                except Exception:
                    pass
                raise RuntimeError(
                    f"ffmpeg {encoder} failed to start (exit {rc}): {err.decode('utf-8', 'replace')[:400]}"
                )
            time.sleep(0.01)
        return proc

    def _start(self) -> None:
        if self.encoder == "nvenc":
            if not _nvenc_available():
                print("h264_nvenc failed to start, falling back to ultrafast", flush=True)
                self.encoder = "ultrafast"
            else:
                try:
                    self.proc = self._spawn("nvenc")
                    return
                except Exception as exc:
                    print(f"h264_nvenc failed to start, falling back to ultrafast: {exc}", flush=True)
                    self.encoder = "ultrafast"
        self.proc = self._spawn("ultrafast")

    def _write_rgb(self, frame: np.ndarray) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("ffmpeg writer is not running")
        self.proc.stdin.write(frame.tobytes())

    def _restart_ultrafast(self, frame: np.ndarray) -> None:
        self._close_proc(ignore_errors=True)
        self.encoder = "ultrafast"
        self.proc = self._spawn("ultrafast")
        self._write_rgb(frame)

    def __call__(self, img, fmt="bgr"):
        if self._closed:
            return
        if CORNER_JOB.enabled and CORNER_JOB.mode == "batch":
            self._corner_fmt = fmt
            for ready in CORNER_JOB.push(np.asarray(img)):
                self._write_one(ready, fmt)
            return
        self._write_one(img, fmt)

    def _write_one(self, img, fmt="bgr"):
        if self.encoder == "jpeg_only":
            import cv2

            frame = np.asarray(img)
            bgr = frame[..., ::-1] if fmt != "bgr" else frame
            cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            self.frames_generated += 1
            return
        rgb = _as_rgb_uint8(img, fmt=fmt)
        if self.proc is None:
            self._height, self._width = rgb.shape[:2]
            self._start()
        try:
            self._write_rgb(rgb)
        except (BrokenPipeError, OSError, ValueError) as exc:
            if self.requested_encoder == "nvenc" and self.encoder == "nvenc":
                print(f"h264_nvenc write failed, falling back to ultrafast: {exc}", flush=True)
                self._restart_ultrafast(rgb)
            else:
                raise
        self.frames_generated += 1

    def _close_proc(self, ignore_errors: bool = False) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=30)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        err = b""
        try:
            if proc.stderr is not None:
                err = proc.stderr.read() or b""
        except Exception:
            pass
        if not ignore_errors and proc.returncode not in (0, None):
            raise RuntimeError(
                f"ffmpeg {self.encoder} exited {proc.returncode}: {err.decode('utf-8', 'replace')[:400]}"
            )

    def close(self):
        if self._closed:
            return
        if CORNER_JOB.enabled and CORNER_JOB.mode == "batch":
            for ready in CORNER_JOB.flush():
                self._write_one(ready, getattr(self, "_corner_fmt", "rgb"))
        self._closed = True
        if self.encoder == "jpeg_only":
            return
        self._close_proc(ignore_errors=False)


def _setup_kwargs(inp: dict | None = None) -> dict:
    """Build Ditto setup() kwargs from env defaults and optional per-request overrides."""
    inp = inp or {}
    kwargs: dict = {"sampling_timesteps": _sampling_timesteps(inp)}
    kwargs.update(likeness_setup_kwargs(inp))
    for key in _SETUP_OPTIONAL_KEYS:
        if key not in inp or inp[key] is None:
            continue
        value = inp[key]
        try:
            if key in ("overlap_v2", "max_size", "fade_in", "fade_out"):
                value = int(value)
            elif key == "crop_scale":
                value = float(value)
        except (TypeError, ValueError):
            continue
        kwargs[key] = value
    return kwargs


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _freeze(value):
    if isinstance(value, np.ndarray):
        return ("ndarray", tuple(value.shape), str(value.dtype), hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    try:
        hash(value)
        return value
    except TypeError:
        return repr(value)


def _copy_source_info(obj):
    """Copy outer dict/list containers while reusing numpy arrays and other leaves.

    Video source_info stores per-frame lists (`img_rgb_lst`, `M_c2o_lst`,
    `x_s_info_lst`, ...). Copying those lists keeps a cached registration intact
    when setup() replaces `x_s_info_lst` after temporal smoothing.
    """
    if isinstance(obj, dict):
        return {k: _copy_source_info(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_copy_source_info(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_copy_source_info(v) for v in obj)
    return obj


def _registrar_cache_key(args: tuple, kwargs: dict) -> tuple | None:
    source_path = args[0] if args else kwargs.get("source_path")
    if not source_path:
        return None
    path = str(source_path)
    if not Path(path).is_file():
        return None
    extra_args = tuple(_freeze(a) for a in args[1:])
    frozen_kwargs = tuple(sorted((str(k), _freeze(v)) for k, v in kwargs.items()))
    return (_sha256_file(path), extra_args, frozen_kwargs)


def _bound_source_info_cache() -> None:
    while len(_SOURCE_INFO_CACHE) > _SOURCE_INFO_CACHE_MAX:
        _SOURCE_INFO_CACHE.popitem(last=False)


def _wrap_avatar_registrar(sdk) -> None:
    """Cache AvatarRegistrar source_info by source-bytes SHA-256 + kwargs on warm workers."""
    registrar = getattr(sdk, "avatar_registrar", None)
    if registrar is None or not callable(registrar):
        return
    if getattr(registrar, "_source_info_cached", False):
        return

    original = registrar

    def cached_registrar(*args, **kwargs):
        global _JOB_FACE_CACHE_HIT
        try:
            key = _registrar_cache_key(args, kwargs)
        except Exception:
            key = None
        if key is not None:
            cached = _SOURCE_INFO_CACHE.get(key)
            if cached is not None:
                _SOURCE_INFO_CACHE.move_to_end(key)
                _JOB_FACE_CACHE_HIT = True
                result = _copy_source_info(cached)
                _maybe_select_neutral_exp_from_source(result)
                return result
        _JOB_FACE_CACHE_HIT = False
        result = original(*args, **kwargs)
        if key is not None and isinstance(result, dict):
            _SOURCE_INFO_CACHE[key] = _copy_source_info(result)
            _SOURCE_INFO_CACHE.move_to_end(key)
            _bound_source_info_cache()
        _maybe_select_neutral_exp_from_source(result)
        return result

    cached_registrar._source_info_cached = True  # type: ignore[attr-defined]
    sdk.avatar_registrar = cached_registrar


def _reset_neutral_lip_job_state() -> None:
    global _JOB_NEUTRALIZE_SOURCE_LIPS, _JOB_NEUTRAL_EXP
    _JOB_NEUTRALIZE_SOURCE_LIPS = False
    _JOB_NEUTRAL_EXP = None


def _maybe_select_neutral_exp_from_source(source_info) -> None:
    """Fill the constant closed-mouth lip reference from the true source frames.

    Leaves source_info untouched so kp_source still matches per-frame f_s.
    """
    global _JOB_NEUTRAL_EXP
    if not _JOB_NEUTRALIZE_SOURCE_LIPS or _JOB_NEUTRAL_EXP is not None:
        return
    if not isinstance(source_info, dict):
        return
    frames = source_info.get("x_s_info_lst")
    if not isinstance(frames, list) or not frames:
        return
    _JOB_NEUTRAL_EXP = select_neutral_lip_exp(frames)


def _install_neutral_lip_mix_hook() -> None:
    """Patch MotionStitch._mix_s_d_info so driving lips ignore source mouth motion.

    warp_f3d still receives kp_source from the original x_s_info via
    transform_keypoint, which is required because f_s_lst is per-frame.
    """
    global _NEUTRAL_LIP_MIX_HOOKED
    if _NEUTRAL_LIP_MIX_HOOKED:
        return
    try:
        import core.atomic_components.motion_stitch as motion_stitch_mod
    except Exception as exc:
        print(f"neutral lip mix hook skipped: {exc}", flush=True)
        return
    original_mix = getattr(motion_stitch_mod, "_mix_s_d_info", None)
    if original_mix is None or getattr(original_mix, "_neutral_lip_mix_hook", False):
        _NEUTRAL_LIP_MIX_HOOKED = True
        return

    def hooked_mix(x_s_info, x_d_info, use_d_keys=("exp", "pitch", "yaw", "roll", "t"), d0=None):
        if _JOB_NEUTRALIZE_SOURCE_LIPS and _JOB_NEUTRAL_EXP is not None:
            x_s_info = x_s_info_for_driving_mix(x_s_info, _JOB_NEUTRAL_EXP)
        return original_mix(x_s_info, x_d_info, use_d_keys, d0)

    hooked_mix._neutral_lip_mix_hook = True  # type: ignore[attr-defined]
    motion_stitch_mod._mix_s_d_info = hooked_mix
    _NEUTRAL_LIP_MIX_HOOKED = True


def _crop_kwargs_for_registrar(inp: dict | None = None) -> dict:
    inp = inp or {}
    kwargs = {
        "crop_scale": 2.3,
        "crop_vx_ratio": 0,
        "crop_vy_ratio": -0.125,
        "crop_flag_do_rot": True,
    }
    if inp.get("crop_scale") is not None:
        try:
            kwargs["crop_scale"] = float(inp.get("crop_scale"))
        except (TypeError, ValueError):
            pass
    return kwargs


def _neutral_exp_from_portrait(sdk, image_b64: str, inp: dict | None = None) -> np.ndarray:
    raw = image_b64
    if isinstance(raw, str) and "," in raw and raw.strip().startswith("data:"):
        raw = raw.split(",", 1)[1]
    data = base64.b64decode(raw)
    suffix = ".jpg" if data[:3] == b"\xff\xd8\xff" else ".png"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"neutral_mouth{suffix}"
        path.write_bytes(data)
        registrar = getattr(sdk, "avatar_registrar", None)
        if registrar is None or not callable(registrar):
            raise RuntimeError("Ditto avatar_registrar is unavailable for neutral mouth extraction")
        info = registrar(
            str(path),
            max_dim=int((inp or {}).get("max_size") or 1920),
            n_frames=1,
            **_crop_kwargs_for_registrar(inp),
        )
    frames = (info or {}).get("x_s_info_lst") or []
    if not frames or "exp" not in frames[0]:
        raise RuntimeError("neutral_mouth_image_base64 did not yield Ditto lip keypoints")
    return copy_exp_with_shape(frames[0]["exp"])


def _reset_mouth_job_state() -> None:
    MOUTH_JOB.reset()


def _closed_mouth_image_b64(inp: dict | None, settings: dict) -> str | None:
    inp = inp or {}
    image = settings.get("ditto_closed_mouth_image_base64")
    if image:
        return str(image)
    fallback = inp.get("neutral_mouth_image_base64")
    if fallback:
        return str(fallback)
    return None


def _configure_mouth_controls(sdk, inp: dict | None, wav: np.ndarray, n_frames: int) -> dict | None:
    """Arm per-frame lip edits. Returns metrics when any mouth key was supplied."""
    inp = inp or {}
    settings = parse_mouth_settings(inp)
    if lip_smooth_requested(settings) and not _STATE.get("lip_smooth_hook"):
        raise RuntimeError("ditto_lip_smooth was requested but the lip smooth hook is not installed")
    _reset_mouth_job_state()
    if not settings["any_key_set"]:
        return None
    if not settings["requested"]:
        return mouth_metrics(settings, None, None)
    closed = None
    closed_source = None
    if mouth_pose_requested(settings):
        image = _closed_mouth_image_b64(inp, settings)
        if image:
            closed = _neutral_exp_from_portrait(sdk, image, inp)
            closed_source = (
                "ditto_closed_mouth_image_base64"
                if settings.get("ditto_closed_mouth_image_base64")
                else "neutral_mouth_image_base64"
            )
        else:
            frames = ((getattr(sdk, "source_info", None) or {}).get("x_s_info_lst")) or []
            if not frames:
                raise RuntimeError(
                    "mouth controls need a closed-lip pose; pass ditto_closed_mouth_image_base64 "
                    "or use a source whose frames Ditto can register"
                )
            closed = closed_exp_from_source_frames(frames)
            closed_source = "source_frame"
    weights = pause_close_weights(
        wav,
        n_frames,
        strength=float(settings["ditto_pause_close"]),
        attack_ms=float(settings["ditto_pause_attack_ms"]),
        release_ms=float(settings["ditto_pause_release_ms"]),
        min_pause_ms=float(settings["ditto_pause_min_ms"]),
    )
    MOUTH_JOB.configure(settings, closed, weights, closed_source)
    return mouth_metrics(settings, weights, closed_source)


def _configure_neutral_lips(sdk, inp: dict | None = None) -> bool:
    """Set per-job lip-neutralization state. False restores the warm worker."""
    global _JOB_NEUTRALIZE_SOURCE_LIPS, _JOB_NEUTRAL_EXP
    inp = inp or {}
    _reset_neutral_lip_job_state()
    enabled = bool(inp.get("neutralize_source_lips"))
    if not enabled:
        return False
    _JOB_NEUTRALIZE_SOURCE_LIPS = True
    portrait = inp.get("neutral_mouth_image_base64")
    if portrait:
        # Portrait extraction must not pick the source video's closed frame.
        _JOB_NEUTRAL_EXP = _neutral_exp_from_portrait(sdk, str(portrait), inp)
    return True


def _resolve_backend(inp: dict | None = None) -> str:
    """Per-request backend, defaulting to MODEL_BACKEND."""
    inp = inp or {}
    raw = inp.get("backend")
    if raw is None or raw == "":
        raw = BACKEND
    backend = str(raw).strip().lower()
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"backend must be 'ditto' or 'musetalk'; got {raw!r}")
    return backend


def _load_ditto() -> None:
    if _STATE["ready"] and _STATE.get("sdk") is not None:
        return
    t0 = time.perf_counter()
    try:
        ckpt, source, _ = model_store.ensure_ditto()
        data_root, cfg, runtime = model_store.ditto_runtime_paths(ckpt)
        repo = os.environ.get("DITTO_REPO", "/opt/ditto-talkinghead")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        if "online" in cfg.name:
            from stream_pipeline_online import StreamSDK
        else:
            from stream_pipeline_offline import StreamSDK

        try:
            install_lip_smooth_hook(StreamSDK)
            _STATE["lip_smooth_hook"] = True
        except Exception as exc:
            _STATE["lip_smooth_hook"] = False
            print(f"lip smooth hook failed: {exc}", flush=True)
        sdk = StreamSDK(str(cfg), str(data_root))
        try:
            _wrap_avatar_registrar(sdk)
        except Exception as exc:
            print(f"avatar_registrar cache wrap skipped: {exc}", flush=True)
        try:
            _install_neutral_lip_mix_hook()
        except Exception as exc:
            print(f"neutral lip mix hook skipped: {exc}", flush=True)
        try:
            install_mouth_hook()
        except Exception as exc:
            print(f"mouth control hook skipped: {exc}", flush=True)
        try:
            _wrap_sdk_pipeline(sdk)
        except Exception as exc:
            print(f"pipeline timing wrap skipped: {exc}", flush=True)
        try:
            _STATE["putback_mask_default"] = snapshot_default_mask(sdk)
        except Exception as exc:
            print(f"default putback mask snapshot skipped: {exc}", flush=True)
            _STATE["putback_mask_default"] = None
        _STATE["sdk"] = sdk
        _STATE["ckpt"] = str(ckpt)
        _STATE["cfg"] = str(cfg)
        _STATE["data_root"] = str(data_root)
        _STATE["weights_source"] = source
        _STATE["runtime"] = runtime
        _STATE["load_ms"] = int((time.perf_counter() - t0) * 1000)
        _STATE["ready"] = True
        _STATE["error"] = None
    except Exception as exc:
        tb = traceback.format_exc()
        _STATE["error"] = f"{type(exc).__name__}: {exc}\n{tb}"
        _STATE["load_ms"] = int((time.perf_counter() - t0) * 1000)
        print(tb, flush=True)
        raise


def _load_musetalk() -> None:
    if _MUSETALK["ready"] and _MUSETALK.get("engine") is not None:
        return
    with _MUSETALK_LOCK:
        if _MUSETALK["ready"] and _MUSETALK.get("engine") is not None:
            return
        t0 = time.perf_counter()
        try:
            ckpt, source, _ = model_store.ensure_musetalk()
            repo = os.environ.get("MUSETALK_REPO", "/opt/MuseTalk")
            if repo not in sys.path:
                sys.path.insert(0, repo)
            from musetalk_engine import MuseTalkEngine

            engine = MuseTalkEngine(ckpt)
            _MUSETALK["engine"] = engine
            _MUSETALK["ckpt"] = str(ckpt)
            _MUSETALK["weights_source"] = source
            _MUSETALK["load_ms"] = int((time.perf_counter() - t0) * 1000)
            _MUSETALK["ready"] = True
            _MUSETALK["error"] = None
            if BACKEND == "musetalk":
                _STATE["ckpt"] = str(ckpt)
                _STATE["weights_source"] = source
                _STATE["runtime"] = "musetalk"
                _STATE["load_ms"] = _MUSETALK["load_ms"]
                _STATE["ready"] = True
                _STATE["error"] = None
                _STATE["backend"] = "musetalk"
        except Exception as exc:
            tb = traceback.format_exc()
            _MUSETALK["error"] = f"{type(exc).__name__}: {exc}\n{tb}"
            _MUSETALK["load_ms"] = int((time.perf_counter() - t0) * 1000)
            if BACKEND == "musetalk":
                _STATE["error"] = _MUSETALK["error"]
                _STATE["load_ms"] = _MUSETALK["load_ms"]
            print(tb, flush=True)
            raise


def load_backend(backend: str | None = None) -> None:
    target = (backend or BACKEND).strip().lower()
    if target == "musetalk":
        _load_musetalk()
        return
    _load_ditto()


def _decode_media(inp: dict, b64_key: str, url_key: str, suffix: str, dest_dir: Path) -> Path | None:
    raw = inp.get(b64_key)
    url = inp.get(url_key)
    if raw:
        if isinstance(raw, str) and "," in raw and raw.strip().startswith("data:"):
            raw = raw.split(",", 1)[1]
        data = base64.b64decode(raw)
        path = dest_dir / f"in{suffix}"
        path.write_bytes(data)
        return path
    if url:
        path = dest_dir / f"in{suffix}"
        urllib.request.urlretrieve(url, path)
        return path
    return None


def _decode_base64_payload(raw: str) -> bytes:
    if isinstance(raw, str) and "," in raw and raw.strip().startswith("data:"):
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw)


def _persist_source(face_id: str, src: Path, suffix: str, kind: str) -> Path:
    store = Path(tempfile.gettempdir()) / "face_cache"
    store.mkdir(parents=True, exist_ok=True)
    kept = store / f"{face_id}{suffix}"
    kept.write_bytes(src.read_bytes())
    _FACE_CACHE[face_id] = {"path": str(kept), "kind": kind, "setup_ms": None}
    return kept


def _face_path(inp: dict, work: Path) -> Path:
    face_id = inp.get("face_id") or "default"
    cached = _FACE_CACHE.get(face_id)
    incoming_image = inp.get("image_b64") or inp.get("source_image_base64") or inp.get("image_url")
    incoming_video = inp.get("source_video_base64")
    if (
        cached
        and Path(cached["path"]).is_file()
        and not incoming_image
        and not incoming_video
    ):
        return Path(cached["path"])
    img = _decode_media(inp, "image_b64", "image_url", ".png", work)
    if img is None and inp.get("source_image_base64"):
        img = _decode_media(
            {"image_b64": inp.get("source_image_base64")},
            "image_b64",
            "image_url",
            ".png",
            work,
        )
    if img is None:
        # Optional bundled reference, e.g. a face baked or mounted for benchmarks.
        bundled = Path(os.environ.get("FACE_DIR", "/runpod-volume/faces")) / f"{face_id}.png"
        if bundled.is_file():
            img = bundled
        elif cached and Path(cached["path"]).is_file():
            return Path(cached["path"])
        else:
            raise ValueError(
                "Provide source_image_base64, image_b64, image_url, source_video_base64, "
                "or a cached/bundled face_id"
            )
    return _persist_source(face_id, img, ".png", "image")


def _source_path(inp: dict, work: Path) -> Path:
    """Resolve a Ditto/MuseTalk source image or a Ditto source video."""
    face_id = inp.get("face_id") or "default"
    video_b64 = inp.get("source_video_base64")
    if video_b64:
        path = work / "source.mp4"
        path.write_bytes(_decode_base64_payload(video_b64))
        return _persist_source(face_id, path, ".mp4", "video")
    cached = _FACE_CACHE.get(face_id)
    incoming_image = inp.get("image_b64") or inp.get("source_image_base64") or inp.get("image_url")
    if (
        cached
        and cached.get("kind") == "video"
        and Path(cached["path"]).is_file()
        and not incoming_image
    ):
        return Path(cached["path"])
    return _face_path(inp, work)


def _source_is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _audio_seconds(path: Path) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return float(info.frames) / float(info.samplerate or 1)
    except Exception:
        try:
            import librosa

            return float(librosa.get_duration(path=str(path)))
        except Exception:
            return 0.0


def _load_audio_16k(path) -> tuple[np.ndarray, int]:
    """Load mono float32 audio at 16 kHz. Prefer soundfile for already-16 kHz WAV."""
    path = str(path)
    try:
        import soundfile as sf

        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=1).astype(np.float32)
        if int(sr) == 16000:
            return wav, 16000
    except Exception:
        pass
    import librosa

    wav, sr = librosa.core.load(path, sr=16000)
    return np.asarray(wav, dtype=np.float32), int(sr)


def _mux(video: Path, audio: Path, out: Path, trim_to_audio: bool = True) -> None:
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-i", str(video), "-i", str(audio),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "copy", "-c:a", "aac",
    ]
    if trim_to_audio:
        cmd.append("-shortest")
    cmd.append(str(out))
    subprocess.run(cmd, check=True)


def run_ditto_batch(face: Path, audio: Path, out: Path, inp: dict | None = None) -> dict:
    import math

    global _JOB_FACE_CACHE_HIT
    inp = inp or {}
    _JOB_FACE_CACHE_HIT = False

    sdk = _STATE["sdk"]
    repo = os.environ.get("DITTO_REPO", "/opt/ditto-talkinghead")
    if repo not in sys.path:
        sys.path.insert(0, repo)

    mode = likeness_mode(inp)
    default_mask = apply_putback_mask(sdk, inp, _STATE.get("putback_mask_default"))
    if default_mask is not None:
        _STATE["putback_mask_default"] = default_mask
    setup_kwargs = _setup_kwargs(inp)
    chunksize = _chunksize(inp)
    trim_to_audio = bool(inp.get("trim_to_audio", True))
    encoder = _encoder(inp)
    _reset_pipeline_ms()

    neutralize_lips = _configure_neutral_lips(sdk, inp)
    MOUTH_JOB.smooth_mode = "batch"
    t_setup = time.perf_counter()
    try:
        sdk.setup(str(face), str(out), **setup_kwargs)
    except Exception:
        _reset_neutral_lip_job_state()
        _reset_mouth_job_state()
        raise
    setup_ms = int((time.perf_counter() - t_setup) * 1000)

    if encoder != "imageio":
        _close_quietly(getattr(sdk, "writer", None))
        tmp_path = getattr(sdk, "tmp_output_path", str(out) + ".tmp.mp4")
        sdk.writer = FastFFmpegWriter(tmp_path, fps=25, encoder=encoder)
    _wrap_writer(sdk)
    CORNER_JOB.configure(parse_corner_lift(inp), mode="batch", fps=25)

    t_audio = time.perf_counter()
    wav, _sr = _load_audio_16k(audio)
    audio_load_ms = int((time.perf_counter() - t_audio) * 1000)

    t_run = time.perf_counter()
    num_f = math.ceil(len(wav) / 16000 * 25)
    print(f"ditto batch expected frames: {num_f}", flush=True)
    smile_ctrl, smile_info = build_smile_ctrl_info(wav, num_f, inp)
    try:
        mouth_info = _configure_mouth_controls(sdk, inp, wav, num_f)
        MOUTH_JOB.smooth_mode = "batch"
        MOUTH_JOB.stitch_ready = True
    except Exception:
        MOUTH_JOB.smooth_mode = "batch"
        MOUTH_JOB.stitch_ready = True
        _reset_mouth_job_state()
        raise
    if smile_ctrl is not None:
        sdk.setup_Nd(N_d=num_f, ctrl_info=smile_ctrl)
    else:
        sdk.setup_Nd(N_d=num_f)
    if getattr(sdk, "online_mode", False):
        wav = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), wav], 0)
        split_len = int(sum(chunksize) * 0.04 * 16000) + 80
        for i in range(0, len(wav), chunksize[1] * 640):
            chunk = wav[i:i + split_len]
            if len(chunk) < split_len:
                chunk = np.pad(chunk, (0, split_len - len(chunk)))
            sdk.run_chunk(chunk, chunksize)
    else:
        feat = sdk.wav2feat.wav2feat(wav)
        sdk.audio2motion_queue.put(feat)
    run_ms = int((time.perf_counter() - t_run) * 1000)

    t_close = time.perf_counter()
    mouth_raise_stats = MOUTH_JOB.raise_stats()
    try:
        sdk.close()
    finally:
        mouth_raise_stats = MOUTH_JOB.raise_stats()
        mouth_smooth_stats = lip_smooth_stats()
        corner_stats = CORNER_JOB.stats()
        CORNER_JOB.reset()
        _reset_neutral_lip_job_state()
        _reset_mouth_job_state()
    close_ms = int((time.perf_counter() - t_close) * 1000)

    writer = _unwrap_timing(getattr(sdk, "writer", None))
    frames_generated = int(getattr(writer, "frames_generated", 0) or 0)
    effective_encoder = encoder
    if isinstance(writer, FastFFmpegWriter):
        effective_encoder = writer.encoder

    mux_ms = 0
    if encoder != "jpeg_only":
        tmp = Path(getattr(sdk, "tmp_output_path", ""))
        if tmp.is_file():
            t_mux = time.perf_counter()
            _mux(tmp, audio, out, trim_to_audio=trim_to_audio)
            mux_ms = int((time.perf_counter() - t_mux) * 1000)
        if not out.is_file() or out.stat().st_size <= 0:
            raise RuntimeError("Ditto finished without writing a video")

    return {
        "setup_ms": setup_ms,
        "audio_load_ms": audio_load_ms,
        "run_ms": run_ms,
        "close_ms": close_ms,
        "mux_ms": mux_ms,
        "face_cache_hit": bool(_JOB_FACE_CACHE_HIT),
        "sampling_timesteps": setup_kwargs["sampling_timesteps"],
        "chunksize": list(chunksize),
        "encoder": effective_encoder,
        "pipeline_ms": _pipeline_ms_snapshot(),
        "frames_generated": frames_generated,
        "ditto_likeness_mode": mode,
        "source_kind": "video" if _source_is_video(face) else "image",
        "neutralize_source_lips": bool(neutralize_lips),
        **({"ditto_smile": smile_info} if smile_info else {}),
        **({"ditto_mouth": {**mouth_info, **mouth_raise_stats, **mouth_smooth_stats}} if mouth_info else {}),
        **({"ditto_corner_lift": corner_stats} if corner_stats.get("ditto_corner_lift") else {}),
    }


def run_musetalk_batch(face: Path, audio: Path, out: Path, inp: dict | None = None) -> dict:
    engine = _MUSETALK.get("engine")
    if engine is None:
        raise RuntimeError("MuseTalk engine is not loaded")
    return engine.run_batch(
        face,
        audio,
        out,
        inp or {},
        writer_cls=FastFFmpegWriter,
        mux_fn=_mux,
        encoder_fn=_encoder,
    )


def telemetry(infer_ms: int, audio_sec: float, backend: str | None = None) -> dict:
    backend = backend or _STATE["backend"]
    rtf = (infer_ms / 1000.0) / audio_sec if audio_sec > 0 else None
    if backend == "musetalk":
        load_ms = _MUSETALK["load_ms"]
        runtime = "musetalk"
        cfg = None
        weights_source = _MUSETALK["weights_source"]
    else:
        load_ms = _STATE["load_ms"]
        runtime = _STATE["runtime"]
        cfg = Path(_STATE["cfg"]).name if _STATE.get("cfg") else None
        weights_source = _STATE["weights_source"]
    return {
        "load_ms": load_ms,
        "infer_ms": infer_ms,
        "audio_sec": round(audio_sec, 3),
        "rtf": None if rtf is None else round(rtf, 4),
        "gpu_name": gpu_name(),
        "backend": backend,
        "runtime": runtime,
        "cfg": cfg,
        "weights_source": weights_source,
        "worker_uptime_ms": int((time.perf_counter() - WORKER_BOOT) * 1000),
    }


def handle_batch(inp: dict) -> dict:
    backend = _resolve_backend(inp)
    load_backend(backend)
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        face = _source_path(inp, work)
        audio = _decode_media(inp, "audio_b64", "audio_url", ".wav", work)
        if audio is None:
            raise ValueError("batch mode requires audio_b64 or audio_url")
        out = work / "result.mp4"
        t0 = time.perf_counter()
        if backend == "musetalk":
            if _source_is_video(face):
                raise ValueError("MuseTalk batch requires a source image; source_video_base64 is Ditto-only")
            stages = run_musetalk_batch(face, audio, out, inp)
        else:
            stages = run_ditto_batch(face, audio, out, inp)
        infer_ms = int((time.perf_counter() - t0) * 1000)
        audio_sec = _audio_seconds(audio)
        tel = telemetry(infer_ms, audio_sec, backend=backend)
        if stages:
            tel.update(stages)
        jpeg_only = bool(stages and stages.get("encoder") == "jpeg_only")
        video_bytes = 0
        if not jpeg_only and out.is_file():
            video_bytes = int(out.stat().st_size)
        # Default True when omitted. Explicit False skips serialization for warm benches.
        return_video_base64 = inp.get("return_video_base64") is not False
        encoded = ""
        if not jpeg_only and return_video_base64:
            encoded = base64.b64encode(out.read_bytes()).decode("ascii")
        payload = {
            "mode": "batch",
            "face_id": inp.get("face_id") or "default",
            "mp4_b64": encoded,
            "video_bytes": video_bytes,
            "telemetry": tel,
        }
        if return_video_base64:
            payload["video_base64"] = encoded
        if jpeg_only:
            payload["frames_generated"] = int((stages or {}).get("frames_generated") or 0)
        if backend == "ditto":
            payload["ditto_likeness_mode"] = (stages or {}).get("ditto_likeness_mode") or likeness_mode(inp)
            payload["neutralize_source_lips"] = bool(
                (stages or {}).get("neutralize_source_lips")
                if stages and "neutralize_source_lips" in stages
                else inp.get("neutralize_source_lips")
            )
            tel["neutralize_source_lips"] = payload["neutralize_source_lips"]
            if stages and stages.get("ditto_mouth"):
                payload["ditto_mouth"] = stages["ditto_mouth"]
                tel["ditto_mouth"] = stages["ditto_mouth"]
        return payload


class _FrameTap:
    """Wrap Ditto's image writer and keep JPEG frames for streaming."""

    def __init__(self, inner):
        self.inner = inner
        self.frames: list[bytes] = []
        self.written = 0
        self._lock = threading.Lock()

    def __call__(self, img, fmt="bgr"):
        import cv2

        if CORNER_JOB.enabled and CORNER_JOB.mode == "live":
            corrected = CORNER_JOB.push(np.asarray(img))
            if corrected:
                img = corrected[0]
        frame = img[..., ::-1] if fmt == "bgr" else img
        ok, buf = cv2.imencode(".jpg", frame[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            with self._lock:
                self.frames.append(buf.tobytes())
                self.written += 1
        if self.inner is not None:
            self.inner(img, fmt)

    def take_unsent(self) -> list[bytes]:
        """Return frames not yet sent, then drop them so a long stream stays small."""
        with self._lock:
            pending = self.frames
            self.frames = []
            return pending

    def close(self):
        if self.inner is not None and hasattr(self.inner, "close"):
            self.inner.close()


LIVE_CLOSE_IDLE_S = 30.0
LIVE_BACKLOG_FRAMES = 48
LIVE_FRAME_GROUP_MAX = 16
LIVE_GROUP_HOLD_MS_DEFAULT = 80.0
# Stay well under RunPod /stream payload limits. A 480x640 JPEG is about 60 KB as base64.
LIVE_GROUP_MAX_B64_CHARS = 4_000_000
_LIVE_CLOSER: threading.Thread | None = None


def live_piece_params(chunksize: tuple[int, int, int]) -> tuple[int, int, int]:
    warmup = int(chunksize[0]) * 640
    step = int(chunksize[1]) * 640
    split_len = int(sum(chunksize) * 0.04 * 16000) + 80
    return warmup, step, split_len


def live_audio_pieces(audio: np.ndarray, chunksize: tuple[int, int, int]) -> list[np.ndarray]:
    """Piece sequence for one continuous live signal, matching the one-chunk path."""
    warmup, step, split_len = live_piece_params(chunksize)
    wav = np.concatenate([np.zeros((warmup,), dtype=np.float32), np.asarray(audio, dtype=np.float32)], 0)
    pieces = []
    for i in range(0, max(len(wav), 1), step):
        piece = wav[i:i + split_len]
        if len(piece) < split_len:
            piece = np.pad(piece, (0, split_len - len(piece)))
        pieces.append(piece.astype(np.float32))
    return pieces


class _LiveAudioBuffer:
    """Hold live samples until each piece's full look-ahead window is present."""

    def __init__(self, chunksize: tuple[int, int, int]):
        warmup, self.step, self.split_len = live_piece_params(chunksize)
        self.buf = np.zeros((warmup,), dtype=np.float32)
        self.cursor = 0

    def add(self, wav: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf, np.asarray(wav, dtype=np.float32)], 0)

    def ready(self, *, final: bool) -> list[np.ndarray]:
        pieces = []
        limit = max(len(self.buf), 1)
        while self.cursor < limit:
            end = self.cursor + self.split_len
            if not final and end > len(self.buf):
                break
            piece = self.buf[self.cursor:end]
            if len(piece) < self.split_len:
                piece = np.pad(piece, (0, self.split_len - len(piece)))
            pieces.append(piece.astype(np.float32))
            self.cursor += self.step
        return pieces


def parse_live_frame_group(inp: dict | None) -> tuple[int, float]:
    """Return (group size, hold ms). Group size 1 keeps one JPEG per message."""
    inp = inp or {}
    raw = inp.get("ditto_live_frame_group")
    if raw is None or raw == "":
        group = 1
    else:
        try:
            group = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ditto_live_frame_group must be an integer; got {raw!r}") from exc
        if group < 1 or group > LIVE_FRAME_GROUP_MAX:
            raise ValueError(f"ditto_live_frame_group must be in 1..{LIVE_FRAME_GROUP_MAX}; got {group}")
    hold_raw = inp.get("ditto_live_group_hold_ms")
    if hold_raw is None or hold_raw == "":
        hold_ms = LIVE_GROUP_HOLD_MS_DEFAULT
    else:
        try:
            hold_ms = float(hold_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ditto_live_group_hold_ms must be a finite number; got {hold_raw!r}") from exc
        if hold_ms < 1.0 or hold_ms > 500.0:
            raise ValueError(f"ditto_live_group_hold_ms must be in 1..500; got {hold_ms}")
    return group, hold_ms


def live_expected_frames(sample_count: int, sample_rate: int = 16000, fps: int = 25) -> int:
    """Audio frame count at 25 fps. Warm-up silence is context, not extra output."""
    if sample_count <= 0:
        return 0
    import math

    return max(1, int(math.ceil(sample_count / float(sample_rate) * fps)))


def _install_tap(sdk) -> _FrameTap:
    """Drop Ditto's unused MP4 writer and keep only JPEG frames for live mode."""
    _close_quietly(getattr(sdk, "writer", None))
    tap = _FrameTap(None)
    sdk.writer = tap
    _wrap_writer(sdk)
    return tap


def handle_live(inp: dict):
    """Yield frame batches. RunPod streams generator yields to /stream."""
    global _JOB_FACE_CACHE_HIT, _LIVE_CLOSER
    backend = _resolve_backend(inp)
    load_backend(backend)
    if backend == "musetalk":
        yield {"error": "live streaming is implemented for Ditto; set MODEL_BACKEND=ditto"}
        return
    face_id = inp.get("face_id") or "default"
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        face = _source_path(inp, work)
        chunks = inp.get("audio_chunks") or []
        if not chunks and (inp.get("audio_b64") or inp.get("audio_url")):
            audio = _decode_media(inp, "audio_b64", "audio_url", ".wav", work)
            chunks = [base64.b64encode(audio.read_bytes()).decode("ascii")] if audio else []
        if not chunks:
            yield {"error": "live mode requires audio_chunks or audio_b64/audio_url"}
            return

        if _LIVE_CLOSER is not None and _LIVE_CLOSER.is_alive():
            yield {"error": "previous live job is still closing; worker refresh required", "refresh_worker": True}
            return
        sdk = _STATE["sdk"]
        out = work / "live.mp4"
        default_mask = apply_putback_mask(sdk, inp, _STATE.get("putback_mask_default"))
        if default_mask is not None:
            _STATE["putback_mask_default"] = default_mask
        setup_kwargs = _setup_kwargs(inp)
        _JOB_FACE_CACHE_HIT = False
        _reset_pipeline_ms()
        neutralize_lips = _configure_neutral_lips(sdk, inp)
        MOUTH_JOB.smooth_mode = "live"
        t_setup = time.perf_counter()
        try:
            sdk.setup(str(face), str(out), **setup_kwargs)
        except Exception:
            _reset_neutral_lip_job_state()
            _reset_mouth_job_state()
            raise
        setup_ms = int((time.perf_counter() - t_setup) * 1000)
        _FACE_CACHE.setdefault(face_id, {"path": str(face)})
        _FACE_CACHE[face_id]["setup_ms"] = setup_ms
        tap = _install_tap(sdk)
        CORNER_JOB.configure(parse_corner_lift(inp), mode="live", fps=25)

        chunksize = _chunksize(inp)
        seq = 0
        first_frame_ms = None
        t_live = time.perf_counter()
        emitted = 0
        live_wav = np.zeros((0,), dtype=np.float32)
        mouth_info = None
        import math

        def _live_frame_message(jpeg: bytes) -> dict:
            nonlocal seq, emitted, first_frame_ms
            seq += 1
            emitted += 1
            if first_frame_ms is None:
                first_frame_ms = int((time.perf_counter() - t_live) * 1000)
            return {
                "mode": "live",
                "face_id": face_id,
                "seq": seq,
                "jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
                "first_frame_ms": first_frame_ms,
                "setup_ms": setup_ms,
                "cached_face": face_id in _FACE_CACHE,
                "face_cache_hit": bool(_JOB_FACE_CACHE_HIT),
                "ditto_likeness_mode": likeness_mode(inp),
                "neutralize_source_lips": bool(neutralize_lips),
            }

        frame_group, group_hold_ms = parse_live_frame_group(inp)
        held: list[dict] = []
        held_started = None
        held_chars = 0
        delivery_messages = 0
        delivery_ms = 0.0

        def _frame_record(jpeg: bytes) -> dict:
            nonlocal seq, first_frame_ms
            seq += 1
            if first_frame_ms is None:
                first_frame_ms = int((time.perf_counter() - t_live) * 1000)
            return {
                "seq": seq,
                "jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
            }

        def _group_message(records: list[dict]) -> dict:
            if frame_group <= 1:
                item = records[0]
                return {
                    "mode": "live",
                    "face_id": face_id,
                    "seq": item["seq"],
                    "jpeg_b64": item["jpeg_b64"],
                    "first_frame_ms": first_frame_ms,
                    "setup_ms": setup_ms,
                    "cached_face": face_id in _FACE_CACHE,
                    "face_cache_hit": bool(_JOB_FACE_CACHE_HIT),
                    "ditto_likeness_mode": likeness_mode(inp),
                    "neutralize_source_lips": bool(neutralize_lips),
                }
            return {
                "mode": "live",
                "face_id": face_id,
                "seq": records[-1]["seq"],
                "seq_start": records[0]["seq"],
                "jpeg_frames": records,
                "first_frame_ms": first_frame_ms,
                "setup_ms": setup_ms,
                "cached_face": face_id in _FACE_CACHE,
                "face_cache_hit": bool(_JOB_FACE_CACHE_HIT),
                "ditto_likeness_mode": likeness_mode(inp),
                "neutralize_source_lips": bool(neutralize_lips),
            }

        def _flush_held(force: bool = False):
            nonlocal held, held_started, held_chars, emitted, delivery_messages, delivery_ms
            if not held:
                return
            age_ms = 0.0 if held_started is None else (time.perf_counter() - held_started) * 1000.0
            full = len(held) >= frame_group or held_chars >= LIVE_GROUP_MAX_B64_CHARS
            if not force and not full and age_ms < group_hold_ms:
                return
            msg = _group_message(held)
            emitted += len(held)
            held = []
            held_started = None
            held_chars = 0
            t0 = time.perf_counter()
            yield msg
            delivery_ms += (time.perf_counter() - t0) * 1000.0
            delivery_messages += 1

        def _drain_ready(cap: int | None = None):
            nonlocal held, held_started, held_chars
            for jpeg in tap.take_unsent():
                if cap is not None and emitted + len(held) >= cap:
                    continue
                record = _frame_record(jpeg)
                # Send the first frame immediately so grouping does not delay it.
                if frame_group <= 1 or (seq == 1 and not held):
                    held = [record]
                    held_started = time.perf_counter()
                    held_chars = len(record["jpeg_b64"])
                    yield from _flush_held(force=True)
                    continue
                if not held:
                    held_started = time.perf_counter()
                held.append(record)
                held_chars += len(record["jpeg_b64"])
                yield from _flush_held()
            yield from _flush_held()

        def _await_backlog():
            idle_start = time.perf_counter()
            seen = tap.written
            while tap.written - emitted >= LIVE_BACKLOG_FRAMES:
                yield from _drain_ready()
                if tap.written != seen:
                    seen = tap.written
                    idle_start = time.perf_counter()
                elif time.perf_counter() - idle_start > LIVE_CLOSE_IDLE_S:
                    break
                else:
                    time.sleep(0.005)

        audio_buf = _LiveAudioBuffer(chunksize)
        for idx, chunk_b64 in enumerate(chunks):
            raw = base64.b64decode(chunk_b64.split(",", 1)[-1])
            cpath = work / f"chunk_{idx}.wav"
            cpath.write_bytes(raw)
            wav, _ = _load_audio_16k(cpath)
            live_wav = np.concatenate([live_wav, wav], 0)
            audio_buf.add(wav)
            live_frames = max(1, int(math.ceil(len(live_wav) / 16000 * 25)))
            # Weights must cover the audio already received before its frames are generated.
            if idx == 0 or mouth_info is None:
                mouth_info = _configure_mouth_controls(sdk, inp, live_wav, live_frames)
                MOUTH_JOB.smooth_mode = "live"
                MOUTH_JOB.stitch_ready = True
            elif MOUTH_JOB.settings is not None:
                weights = pause_close_weights(
                    live_wav,
                    live_frames,
                    strength=float(MOUTH_JOB.settings["ditto_pause_close"]),
                    attack_ms=float(MOUTH_JOB.settings["ditto_pause_attack_ms"]),
                    release_ms=float(MOUTH_JOB.settings["ditto_pause_release_ms"]),
                    min_pause_ms=float(MOUTH_JOB.settings["ditto_pause_min_ms"]),
                )
                MOUTH_JOB.update_weights(weights)
            final = idx == len(chunks) - 1
            for piece in audio_buf.ready(final=final):
                yield from _await_backlog()
                sdk.run_chunk(piece, chunksize)
                yield from _drain_ready()
        expected = live_expected_frames(len(live_wav))
        close_error = None
        close_done = threading.Event()

        def _close_sdk():
            nonlocal close_error
            try:
                sdk.close()
            except Exception as exc:
                close_error = f"{type(exc).__name__}: {exc}"
            finally:
                close_done.set()

        closer = threading.Thread(target=_close_sdk, name="live-sdk-close")
        _LIVE_CLOSER = closer
        closer.start()
        last_progress = time.perf_counter()
        seen_written = tap.written
        stalled = False
        while True:
            yield from _drain_ready(expected)
            if tap.written != seen_written:
                seen_written = tap.written
                last_progress = time.perf_counter()
            if close_done.is_set():
                yield from _drain_ready(expected)
                break
            if time.perf_counter() - last_progress > LIVE_CLOSE_IDLE_S:
                close_error = close_error or "sdk.close stalled"
                stalled = True
                break
            time.sleep(0.005)
        if not stalled:
            closer.join(timeout=0.1)
            _LIVE_CLOSER = None
            yield from _drain_ready(expected)
        yield from _flush_held(force=True)
        mouth_raise_stats = MOUTH_JOB.raise_stats()
        mouth_smooth_stats = lip_smooth_stats()
        corner_stats = CORNER_JOB.stats()
        if not stalled:
            CORNER_JOB.reset()
            _reset_neutral_lip_job_state()
            _reset_mouth_job_state()
        else:
            _STATE["ready"] = False
            _STATE["error"] = close_error
        done = {
            "mode": "live",
            "face_id": face_id,
            "done": True,
            "frames": emitted,
            "frames_sent": emitted,
            "frames_written": int(tap.written),
            "frames_expected": expected,
            "first_frame_ms": first_frame_ms,
            "setup_ms": setup_ms,
            "face_cache_hit": bool(_JOB_FACE_CACHE_HIT),
            "ditto_likeness_mode": likeness_mode(inp),
            "neutralize_source_lips": bool(neutralize_lips),
            "telemetry": {
                **telemetry(int((time.perf_counter() - t_live) * 1000), 0.0),
                "ditto_likeness_mode": likeness_mode(inp),
                "neutralize_source_lips": bool(neutralize_lips),
                "pipeline_ms": _pipeline_ms_snapshot(),
                "delivery": {
                    "messages": delivery_messages,
                    "delivery_ms": int(round(delivery_ms)),
                    "first_frame_ms": first_frame_ms,
                    "frame_group": frame_group,
                    "group_hold_ms": group_hold_ms,
                },
            },
        }
        if close_error:
            done["error"] = close_error
        if stalled:
            done["refresh_worker"] = True
        if mouth_info:
            mouth_info = {**mouth_info, **mouth_raise_stats, **mouth_smooth_stats}
            done["ditto_mouth"] = mouth_info
            done["telemetry"]["ditto_mouth"] = mouth_info
        if corner_stats.get("ditto_corner_lift"):
            done["ditto_corner_lift"] = corner_stats
            done["telemetry"]["ditto_corner_lift"] = corner_stats
        yield done


def handler(job):
    """Generator handler so live mode can stream. Batch/health yield once.

    return_aggregate_stream=True keeps /run and /runsync usable; those
    responses wrap yields in a list.
    """
    inp = job.get("input") or {}
    mode = (inp.get("mode") or "batch").lower()
    try:
        parsed = JobInput.from_mapping(inp, require_source=(mode != "health"))
        inp = parsed.apply_to(inp)
        mode = parsed.mode
        if mode == "health":
            backend = _resolve_backend(inp)
            try:
                load_backend(backend)
            except Exception:
                pass
            if backend == "musetalk":
                yield {
                    "mode": "health",
                    "ready": _MUSETALK["ready"],
                    "error": _MUSETALK["error"],
                    "backend": "musetalk",
                    "runtime": "musetalk" if _MUSETALK["ready"] else None,
                    "weights_source": _MUSETALK["weights_source"],
                    "load_ms": _MUSETALK["load_ms"],
                    "gpu_name": gpu_name(),
                    "faces_cached": sorted(_FACE_CACHE),
                }
                return
            yield {
                "mode": "health",
                "ready": _STATE["ready"],
                "error": _STATE["error"],
                "backend": "ditto",
                "runtime": _STATE["runtime"],
                "weights_source": _STATE["weights_source"],
                "load_ms": _STATE["load_ms"],
                "gpu_name": gpu_name(),
                "faces_cached": sorted(_FACE_CACHE),
            }
            return
        if mode == "live":
            if _LIVE_CLOSER is not None and _LIVE_CLOSER.is_alive():
                yield {"error": "previous live job is still closing; worker refresh required", "refresh_worker": True}
                return
            yield from handle_live(inp)
            return
        if mode == "batch":
            if _LIVE_CLOSER is not None and _LIVE_CLOSER.is_alive():
                yield {"error": "previous live job is still closing; worker refresh required", "refresh_worker": True}
                return
            yield handle_batch(inp)
            return
        yield {"error": f"unknown mode {mode!r}; use batch, live, or health"}
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        yield {"error": f"{type(exc).__name__}: {exc}", "trace": tb}


if __name__ == "__main__":
    # Load models before accepting jobs so cold-start model load is part of boot,
    # then hand off to the RunPod serverless loop.
    try:
        load_backend()
    except Exception as exc:
        print(f"model preload failed: {exc}", flush=True)
        traceback.print_exc()
    import runpod

    runpod.serverless.start({
        "handler": handler,
        "return_aggregate_stream": True,
    })
