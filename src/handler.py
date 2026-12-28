"""RunPod Serverless worker: batch MP4 and live chunked audio-to-frame.

One container, two modes:
  mode=batch  reference image/face_id + audio -> MP4 + timing telemetry
  mode=live   chunked audio -> streamed JPEG frames, face setup cached by face_id
  mode=health readiness probe (no inference)

Backends: MODEL_BACKEND=ditto (default) or musetalk.
"""
from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import sys
import tempfile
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

WORKER_BOOT = time.perf_counter()
BACKEND = os.environ.get("MODEL_BACKEND", "ditto").strip().lower()

_STATE = {
    "ready": False,
    "backend": BACKEND,
    "load_ms": None,
    "weights_source": None,
    "runtime": None,
    "gpu_name": None,
    "error": None,
    "sdk": None,
    "ckpt": None,
    "cfg": None,
    "data_root": None,
}
_FACE_CACHE: dict[str, dict] = {}
_SOURCE_INFO_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_SOURCE_INFO_CACHE_MAX = 16
_JOB_FACE_CACHE_HIT = False
_DEFAULT_CHUNKSIZE = (3, 5, 2)
_SETUP_OPTIONAL_KEYS = ("overlap_v2", "max_size", "crop_scale", "emo", "fade_in", "fade_out")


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


def _setup_kwargs(inp: dict | None = None) -> dict:
    """Build Ditto setup() kwargs from env defaults and optional per-request overrides."""
    inp = inp or {}
    kwargs: dict = {"sampling_timesteps": _sampling_timesteps(inp)}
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
    """Copy outer dict/list containers while reusing numpy arrays and other leaves."""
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
    """Cache AvatarRegistrar source_info by image SHA-256 + kwargs on warm workers."""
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
                return _copy_source_info(cached)
        _JOB_FACE_CACHE_HIT = False
        result = original(*args, **kwargs)
        if key is not None and isinstance(result, dict):
            _SOURCE_INFO_CACHE[key] = _copy_source_info(result)
            _SOURCE_INFO_CACHE.move_to_end(key)
            _bound_source_info_cache()
        return result

    cached_registrar._source_info_cached = True  # type: ignore[attr-defined]
    sdk.avatar_registrar = cached_registrar


def load_backend() -> None:
    if _STATE["ready"]:
        return
    t0 = time.perf_counter()
    try:
        if BACKEND == "musetalk":
            ckpt, source, _ = model_store.ensure_musetalk()
            _STATE["ckpt"] = str(ckpt)
            _STATE["weights_source"] = source
            _STATE["runtime"] = "musetalk"
        else:
            ckpt, source, _ = model_store.ensure_ditto()
            data_root, cfg, runtime = model_store.ditto_runtime_paths(ckpt)
            repo = os.environ.get("DITTO_REPO", "/opt/ditto-talkinghead")
            if repo not in sys.path:
                sys.path.insert(0, repo)
            if "online" in cfg.name:
                from stream_pipeline_online import StreamSDK
            else:
                from stream_pipeline_offline import StreamSDK

            sdk = StreamSDK(str(cfg), str(data_root))
            try:
                _wrap_avatar_registrar(sdk)
            except Exception as exc:
                print(f"avatar_registrar cache wrap skipped: {exc}", flush=True)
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


def _face_path(inp: dict, work: Path) -> Path:
    face_id = inp.get("face_id") or "default"
    cached = _FACE_CACHE.get(face_id)
    if cached and Path(cached["path"]).is_file() and not inp.get("image_b64") and not inp.get("image_url"):
        return Path(cached["path"])
    img = _decode_media(inp, "image_b64", "image_url", ".png", work)
    if img is None:
        # Optional bundled reference, e.g. a face baked or mounted for benchmarks.
        bundled = Path(os.environ.get("FACE_DIR", "/runpod-volume/faces")) / f"{face_id}.png"
        if bundled.is_file():
            img = bundled
        elif cached and Path(cached["path"]).is_file():
            return Path(cached["path"])
        else:
            raise ValueError("Provide image_b64 or image_url, or a cached/bundled face_id")
    # Persist face for later requests with the same face_id on this worker.
    store = Path(tempfile.gettempdir()) / "face_cache"
    store.mkdir(parents=True, exist_ok=True)
    kept = store / f"{face_id}.png"
    kept.write_bytes(img.read_bytes())
    _FACE_CACHE[face_id] = {"path": str(kept), "setup_ms": None}
    return kept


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

    setup_kwargs = _setup_kwargs(inp)
    chunksize = _chunksize(inp)
    trim_to_audio = bool(inp.get("trim_to_audio", True))

    t_setup = time.perf_counter()
    sdk.setup(str(face), str(out), **setup_kwargs)
    setup_ms = int((time.perf_counter() - t_setup) * 1000)

    t_audio = time.perf_counter()
    wav, _sr = _load_audio_16k(audio)
    audio_load_ms = int((time.perf_counter() - t_audio) * 1000)

    t_run = time.perf_counter()
    num_f = math.ceil(len(wav) / 16000 * 25)
    print(f"ditto batch expected frames: {num_f}", flush=True)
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
    sdk.close()
    close_ms = int((time.perf_counter() - t_close) * 1000)

    mux_ms = 0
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
    }


def run_musetalk_batch(face: Path, audio: Path, out: Path) -> None:
    repo = Path(os.environ.get("MUSETALK_REPO", "/opt/MuseTalk"))
    script = repo / "scripts" / "inference.py"
    if not script.is_file():
        raise FileNotFoundError(f"MuseTalk inference script missing: {script}")
    ckpt = _STATE["ckpt"]
    cmd = [
        sys.executable, str(script),
        "--video_path", str(face),
        "--audio_path", str(audio),
        "--result_dir", str(out.parent),
    ]
    env = os.environ.copy()
    env["MUSETALK_CKPT"] = str(ckpt)
    subprocess.run(cmd, check=True, cwd=str(repo), env=env)
    produced = sorted(out.parent.glob("*.mp4"))
    if not produced:
        raise RuntimeError("MuseTalk produced no MP4")
    produced[-1].replace(out)


def telemetry(infer_ms: int, audio_sec: float) -> dict:
    rtf = (infer_ms / 1000.0) / audio_sec if audio_sec > 0 else None
    return {
        "load_ms": _STATE["load_ms"],
        "infer_ms": infer_ms,
        "audio_sec": round(audio_sec, 3),
        "rtf": None if rtf is None else round(rtf, 4),
        "gpu_name": gpu_name(),
        "backend": _STATE["backend"],
        "runtime": _STATE["runtime"],
        "cfg": Path(_STATE["cfg"]).name if _STATE.get("cfg") else None,
        "weights_source": _STATE["weights_source"],
        "worker_uptime_ms": int((time.perf_counter() - WORKER_BOOT) * 1000),
    }


def handle_batch(inp: dict) -> dict:
    load_backend()
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        face = _face_path(inp, work)
        audio = _decode_media(inp, "audio_b64", "audio_url", ".wav", work)
        if audio is None:
            raise ValueError("batch mode requires audio_b64 or audio_url")
        out = work / "result.mp4"
        t0 = time.perf_counter()
        stages = None
        if BACKEND == "musetalk":
            run_musetalk_batch(face, audio, out)
        else:
            stages = run_ditto_batch(face, audio, out, inp)
        infer_ms = int((time.perf_counter() - t0) * 1000)
        audio_sec = _audio_seconds(audio)
        tel = telemetry(infer_ms, audio_sec)
        if stages:
            tel.update(stages)
        payload = {
            "mode": "batch",
            "face_id": inp.get("face_id") or "default",
            "mp4_b64": base64.b64encode(out.read_bytes()).decode("ascii"),
            "telemetry": tel,
        }
        return payload


class _FrameTap:
    """Wrap Ditto's image writer and keep JPEG frames for streaming."""

    def __init__(self, inner):
        self.inner = inner
        self.frames: list[bytes] = []

    def __call__(self, img, fmt="bgr"):
        import cv2

        frame = img[..., ::-1] if fmt == "bgr" else img
        ok, buf = cv2.imencode(".jpg", frame[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            self.frames.append(buf.tobytes())
        if self.inner is not None:
            self.inner(img, fmt)

    def close(self):
        if self.inner is not None and hasattr(self.inner, "close"):
            self.inner.close()


def _install_tap(sdk) -> _FrameTap:
    tap = _FrameTap(getattr(sdk, "writer", None))
    sdk.writer = tap
    return tap


def handle_live(inp: dict):
    """Yield frame batches. RunPod streams generator yields to /stream."""
    global _JOB_FACE_CACHE_HIT
    load_backend()
    if BACKEND == "musetalk":
        yield {"error": "live streaming is implemented for Ditto; set MODEL_BACKEND=ditto"}
        return
    face_id = inp.get("face_id") or "default"
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        face = _face_path(inp, work)
        chunks = inp.get("audio_chunks") or []
        if not chunks and (inp.get("audio_b64") or inp.get("audio_url")):
            audio = _decode_media(inp, "audio_b64", "audio_url", ".wav", work)
            chunks = [base64.b64encode(audio.read_bytes()).decode("ascii")] if audio else []
        if not chunks:
            yield {"error": "live mode requires audio_chunks or audio_b64/audio_url"}
            return

        sdk = _STATE["sdk"]
        out = work / "live.mp4"
        setup_kwargs = _setup_kwargs(inp)
        _JOB_FACE_CACHE_HIT = False
        t_setup = time.perf_counter()
        sdk.setup(str(face), str(out), **setup_kwargs)
        setup_ms = int((time.perf_counter() - t_setup) * 1000)
        _FACE_CACHE.setdefault(face_id, {"path": str(face)})
        _FACE_CACHE[face_id]["setup_ms"] = setup_ms
        tap = _install_tap(sdk)

        chunksize = _chunksize(inp)
        seq = 0
        first_frame_ms = None
        t_live = time.perf_counter()
        emitted = 0
        for idx, chunk_b64 in enumerate(chunks):
            raw = base64.b64decode(chunk_b64.split(",", 1)[-1])
            cpath = work / f"chunk_{idx}.wav"
            cpath.write_bytes(raw)
            wav, _ = _load_audio_16k(cpath)
            if idx == 0:
                wav = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), wav], 0)
            split_len = int(sum(chunksize) * 0.04 * 16000) + 80
            for i in range(0, max(len(wav), 1), chunksize[1] * 640):
                piece = wav[i:i + split_len]
                if len(piece) < split_len:
                    piece = np.pad(piece, (0, split_len - len(piece)))
                before = len(tap.frames)
                sdk.run_chunk(piece.astype(np.float32), chunksize)
                # Writer is asynchronous inside Ditto; give it a brief moment.
                deadline = time.perf_counter() + 2.0
                while len(tap.frames) == before and time.perf_counter() < deadline:
                    time.sleep(0.01)
                new = tap.frames[before:]
                if new and first_frame_ms is None:
                    first_frame_ms = int((time.perf_counter() - t_live) * 1000)
                for jpeg in new:
                    seq += 1
                    emitted += 1
                    yield {
                        "mode": "live",
                        "face_id": face_id,
                        "seq": seq,
                        "jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
                        "first_frame_ms": first_frame_ms,
                        "setup_ms": setup_ms,
                        "cached_face": face_id in _FACE_CACHE,
                        "face_cache_hit": bool(_JOB_FACE_CACHE_HIT),
                    }
        try:
            sdk.close()
        except Exception:
            pass
        yield {
            "mode": "live",
            "face_id": face_id,
            "done": True,
            "frames": emitted,
            "first_frame_ms": first_frame_ms,
            "setup_ms": setup_ms,
            "face_cache_hit": bool(_JOB_FACE_CACHE_HIT),
            "telemetry": telemetry(int((time.perf_counter() - t_live) * 1000), 0.0),
        }


def handler(job):
    """Generator handler so live mode can stream. Batch/health yield once.

    return_aggregate_stream=True keeps /run and /runsync usable; those
    responses wrap yields in a list.
    """
    inp = job.get("input") or {}
    mode = (inp.get("mode") or "batch").lower()
    try:
        if mode == "health":
            try:
                load_backend()
            except Exception:
                pass
            yield {
                "mode": "health",
                "ready": _STATE["ready"],
                "error": _STATE["error"],
                "backend": _STATE["backend"],
                "runtime": _STATE["runtime"],
                "weights_source": _STATE["weights_source"],
                "load_ms": _STATE["load_ms"],
                "gpu_name": gpu_name(),
                "faces_cached": sorted(_FACE_CACHE),
            }
            return
        if mode == "live":
            yield from handle_live(inp)
            return
        if mode == "batch":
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
