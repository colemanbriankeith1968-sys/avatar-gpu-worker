"""RunPod Serverless worker: batch MP4 and live chunked audio-to-frame.

One container, two modes:
  mode=batch  reference image/face_id + audio -> MP4 + timing telemetry
  mode=live   chunked audio -> streamed JPEG frames, face setup cached by face_id
  mode=health readiness probe (no inference)

Backends: MODEL_BACKEND=ditto (default) or musetalk.
"""
from __future__ import annotations

import base64
import os
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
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


def _mux(video: Path, audio: Path, out: Path) -> None:
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-i", str(video), "-i", str(audio),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "copy", "-c:a", "aac", str(out),
    ]
    subprocess.run(cmd, check=True)


def run_ditto_batch(face: Path, audio: Path, out: Path) -> None:
    import math
    import librosa

    sdk = _STATE["sdk"]
    repo = os.environ.get("DITTO_REPO", "/opt/ditto-talkinghead")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    sdk.setup(str(face), str(out))
    wav, _sr = librosa.core.load(str(audio), sr=16000)
    num_f = math.ceil(len(wav) / 16000 * 25)
    print(f"ditto batch expected frames: {num_f}", flush=True)
    sdk.setup_Nd(N_d=num_f)
    if getattr(sdk, "online_mode", False):
        import numpy as np

        chunksize = (3, 5, 2)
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
    sdk.close()
    tmp = Path(getattr(sdk, "tmp_output_path", ""))
    if tmp.is_file():
        _mux(tmp, audio, out)
    if not out.is_file() or out.stat().st_size <= 0:
        raise RuntimeError("Ditto finished without writing a video")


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
        if BACKEND == "musetalk":
            run_musetalk_batch(face, audio, out)
        else:
            run_ditto_batch(face, audio, out)
        infer_ms = int((time.perf_counter() - t0) * 1000)
        audio_sec = _audio_seconds(audio)
        payload = {
            "mode": "batch",
            "face_id": inp.get("face_id") or "default",
            "mp4_b64": base64.b64encode(out.read_bytes()).decode("ascii"),
            "telemetry": telemetry(infer_ms, audio_sec),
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

        import librosa
        import numpy as np

        sdk = _STATE["sdk"]
        out = work / "live.mp4"
        t_setup = time.perf_counter()
        sdk.setup(str(face), str(out))
        setup_ms = int((time.perf_counter() - t_setup) * 1000)
        _FACE_CACHE.setdefault(face_id, {"path": str(face)})
        _FACE_CACHE[face_id]["setup_ms"] = setup_ms
        tap = _install_tap(sdk)

        chunksize = tuple(inp.get("chunksize") or (3, 5, 2))
        seq = 0
        first_frame_ms = None
        t_live = time.perf_counter()
        emitted = 0
        for idx, chunk_b64 in enumerate(chunks):
            raw = base64.b64decode(chunk_b64.split(",", 1)[-1])
            cpath = work / f"chunk_{idx}.wav"
            cpath.write_bytes(raw)
            wav, _ = librosa.core.load(str(cpath), sr=16000)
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
