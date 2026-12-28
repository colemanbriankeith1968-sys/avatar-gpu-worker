#!/usr/bin/env python3
"""Milestone 2 benchmark harness.

Read-only by default: prints account balance, serverless endpoints, and GPU catalog.
It never creates endpoints, pods, or volumes.

Against an existing endpoint (--endpoint-id) it:
  - measures cold start (delayTime after workers are at 0) and warm p50/p95
  - polls worker counts through the idle timeout to verify scale-to-zero
  - compares balance before/after and estimates $/active_speaking_min and idle overhead

Requires RUNPOD_API_KEY in the environment. The key is never printed.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GQL = "https://api.runpod.io/graphql"
REST = "https://api.runpod.io/v2"
JOBS = "https://api.runpod.ai/v2"

# Serverless list prices from the catalog, USD/hour. Confirmed 2026-12-27.
PRICE_PER_HOUR = {
    "L4": 0.75,       # pool AMPERE_24
    "A40": 1.22,      # pool AMPERE_48
}


def key() -> str:
    k = os.environ.get("RUNPOD_API_KEY", "")
    if not k:
        sys.exit("RUNPOD_API_KEY is not set")
    return k


def request(url: str, payload: dict | None = None, method: str | None = None) -> tuple[int, object]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": "Bearer " + key(), "Content-Type": "application/json", "Accept": "application/json"},
        method=method or ("POST" if payload is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode()
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode()[:800]
        try:
            return exc.code, json.loads(body)
        except Exception:
            return exc.code, body


def balance() -> dict:
    st, body = request(GQL, {"query": "query { myself { clientBalance currentSpendPerHr spendLimit } }"})
    if st != 200 or not isinstance(body, dict) or "data" not in body:
        raise RuntimeError(f"balance query failed: HTTP {st}")
    return body["data"]["myself"]


def list_endpoints() -> list:
    st, body = request(REST + "/serverless")
    if st != 200 or not isinstance(body, dict):
        raise RuntimeError(f"endpoint list failed: HTTP {st}")
    return body.get("endpoints") or []


def catalog_targets() -> list[dict]:
    st, body = request(REST + "/catalog/gpus?include=AVAILABILITY&product=SERVERLESS")
    if st != 200 or not isinstance(body, dict):
        raise RuntimeError(f"catalog failed: HTTP {st}")
    out = []
    for g in body.get("gpus") or []:
        if g.get("id") in ("NVIDIA L4", "NVIDIA A40") or g.get("pool") in ("AMPERE_24", "AMPERE_48"):
            out.append({
                "id": g.get("id"),
                "pool": g.get("pool"),
                "availability": g.get("availability"),
                "serverless_usd_per_hr": (g.get("price") or {}).get("serverless"),
                "dataCenters": g.get("dataCenters"),
            })
    return out


def health(endpoint_id: str) -> dict:
    st, body = request(f"{JOBS}/{endpoint_id}/health")
    if st != 200 or not isinstance(body, dict):
        raise RuntimeError(f"health failed: HTTP {st} {body}")
    return body


def submit(endpoint_id: str, payload: dict, stream: bool = False) -> dict:
    path = "runsync" if not stream else "run"
    st, body = request(f"{JOBS}/{endpoint_id}/{path}", {"input": payload})
    if st != 200 or not isinstance(body, dict):
        raise RuntimeError(f"submit failed: HTTP {st} {body}")
    return body


def wait_job(endpoint_id: str, job_id: str, timeout_s: float = 600) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st, body = request(f"{JOBS}/{endpoint_id}/status/{job_id}")
        if isinstance(body, dict) and body.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            return body
        time.sleep(1.0)
    raise TimeoutError(job_id)


def workers_total(h: dict) -> int:
    w = h.get("workers") or {}
    return int(w.get("idle", 0)) + int(w.get("running", 0)) + int(w.get("initializing", 0)) + int(w.get("throttled", 0))


def wait_zero(endpoint_id: str, timeout_s: float = 180) -> dict:
    t0 = time.time()
    last = {}
    while time.time() - t0 < timeout_s:
        last = health(endpoint_id)
        if workers_total(last) == 0:
            return last
        time.sleep(2)
    return last


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100) * (len(s) - 1)))))
    return s[idx]


def b64_file(path: str | None) -> str | None:
    if not path:
        return None
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def job_output(res: dict) -> dict:
    """Unwrap a job payload. Streaming handlers aggregate yields into a list."""
    out = res.get("output")
    if isinstance(out, list):
        for item in reversed(out):
            if isinstance(item, dict):
                return item
        return {}
    return out if isinstance(out, dict) else {}


def run_endpoint(args) -> dict:
    eid = args.endpoint_id
    gpu = args.gpu
    price_hr = PRICE_PER_HOUR.get(gpu, args.price_per_hour)
    price_min = price_hr / 60.0

    bal_before = balance()
    cold_health = wait_zero(eid, timeout_s=args.zero_wait)
    payload = {
        "mode": "batch",
        "face_id": args.face_id,
    }
    img = b64_file(args.image)
    aud = b64_file(args.audio)
    if img:
        payload["image_b64"] = img
    if aud:
        payload["audio_b64"] = aud

    t0 = time.perf_counter()
    cold = submit(eid, payload)
    if cold.get("status") not in ("COMPLETED", "FAILED") and cold.get("id"):
        cold = wait_job(eid, cold["id"])
    cold_wall_ms = int((time.perf_counter() - t0) * 1000)

    warm = []
    for _ in range(args.warm_runs):
        t1 = time.perf_counter()
        res = submit(eid, payload)
        if res.get("status") not in ("COMPLETED", "FAILED") and res.get("id"):
            res = wait_job(eid, res["id"])
        wall = int((time.perf_counter() - t1) * 1000)
        out = job_output(res)
        warm.append({
            "status": res.get("status"),
            "delayTime_ms": res.get("delayTime"),
            "executionTime_ms": res.get("executionTime"),
            "wall_ms": wall,
            "telemetry": out.get("telemetry"),
        })

    # Scale-to-zero: wait past idle timeout and confirm workers return to 0.
    time.sleep(args.idle_timeout + 8)
    after_idle = health(eid)
    scaled_to_zero = workers_total(after_idle) == 0

    bal_after = balance()
    spend = float(bal_before["clientBalance"]) - float(bal_after["clientBalance"])

    warm_exec = [w["executionTime_ms"] for w in warm if isinstance(w.get("executionTime_ms"), (int, float))]
    warm_wall = [w["wall_ms"] for w in warm]
    out = job_output(cold)
    tel = out.get("telemetry") if isinstance(out, dict) else None
    audio_sec = (tel or {}).get("audio_sec") or 0
    infer_ms = (tel or {}).get("infer_ms")
    active_min_cost = None
    if audio_sec and infer_ms:
        # GPU seconds billed for inference, scaled to one minute of generated speech.
        active_min_cost = (infer_ms / 1000.0) / audio_sec * price_min * 60 / 60
        active_min_cost = ((infer_ms / 1000.0) / max(audio_sec, 1e-6)) * price_min

    report = {
        "endpoint_id": eid,
        "gpu_requested": gpu,
        "price_usd_per_hour": price_hr,
        "price_usd_per_min": round(price_min, 5),
        "balance_before": bal_before["clientBalance"],
        "balance_after": bal_after["clientBalance"],
        "spend_delta_usd": round(spend, 4),
        "workers_before_cold": cold_health.get("workers"),
        "cold": {
            "status": cold.get("status"),
            "delayTime_ms": cold.get("delayTime"),
            "executionTime_ms": cold.get("executionTime"),
            "wall_ms": cold_wall_ms,
            "telemetry": tel,
            "error": out.get("error") if isinstance(out, dict) else None,
        },
        "warm": warm,
        "warm_execution_p50_ms": pct(warm_exec, 50),
        "warm_execution_p95_ms": pct(warm_exec, 95),
        "warm_wall_p50_ms": pct(warm_wall, 50),
        "warm_wall_p95_ms": pct(warm_wall, 95),
        "workers_after_idle": after_idle.get("workers"),
        "scaled_to_zero": scaled_to_zero,
        "usd_per_active_speaking_min": None if active_min_cost is None else round(active_min_cost, 5),
        "note": "idle_overhead_pct needs a billed idle window; compare spend_delta against execution seconds * price.",
    }
    billed_exec_s = 0.0
    for part in [cold] + []:
        if isinstance(part.get("executionTime"), (int, float)):
            billed_exec_s += part["executionTime"] / 1000.0
        if isinstance(part.get("delayTime"), (int, float)):
            billed_exec_s += part["delayTime"] / 1000.0
    for w in warm:
        if isinstance(w.get("executionTime_ms"), (int, float)):
            billed_exec_s += w["executionTime_ms"] / 1000.0
        if isinstance(w.get("delayTime_ms"), (int, float)):
            billed_exec_s += w["delayTime_ms"] / 1000.0
    expected = billed_exec_s * (price_hr / 3600.0)
    if spend > 0:
        overhead = max(0.0, spend - expected) / spend * 100.0
        report["expected_compute_usd"] = round(expected, 4)
        report["idle_overhead_pct"] = round(overhead, 2)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Milestone 2 RunPod benchmark (read-only unless --endpoint-id is given)")
    ap.add_argument("--endpoint-id", help="Existing serverless endpoint to benchmark. Does not create one.")
    ap.add_argument("--gpu", default="A40", choices=["L4", "A40"])
    ap.add_argument("--price-per-hour", type=float, default=0.0)
    ap.add_argument("--face-id", default="liora-navy-suit")
    ap.add_argument("--image", help="Reference face image")
    ap.add_argument("--audio", help="Benchmark wav")
    ap.add_argument("--warm-runs", type=int, default=5)
    ap.add_argument("--idle-timeout", type=int, default=5, help="Endpoint idle timeout seconds")
    ap.add_argument("--zero-wait", type=int, default=180)
    ap.add_argument("--out", default="bench/results/latest.json")
    ap.add_argument("--max-spend", type=float, default=15.0, help="Abort guidance threshold, USD")
    args = ap.parse_args()

    snapshot = {
        "account": balance(),
        "endpoints": list_endpoints(),
        "gpus": catalog_targets(),
    }
    if not args.endpoint_id:
        print(json.dumps(snapshot, indent=2))
        return

    if float(snapshot["account"]["clientBalance"]) <= 0:
        sys.exit("balance is zero; not submitting jobs")
    report = run_endpoint(args)
    report["account_snapshot_before"] = snapshot["account"]
    if report["spend_delta_usd"] > args.max_spend:
        report["spend_warning"] = f"spend delta exceeded --max-spend {args.max_spend}"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
