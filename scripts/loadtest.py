"""Latency and memory sample for a running detector. Prints measured percentiles."""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request

import psutil
from PIL import Image


def _jpeg(seed: int) -> bytes:
    image = Image.new("RGB", (256, 256), (seed % 256, 60, 90))
    image.putpixel((0, 0), (seed % 256, (seed * 3) % 256, 7))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _post(url: str, payload: bytes, fields: dict[str, str]) -> tuple[int, float]:
    boundary = "----dinomac"
    chunks = []
    for key, value in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode()
        )
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"a.jpg\"\r\n"
        f"Content-Type: image/jpeg\r\n\r\n".encode()
        + payload
        + f"\r\n--{boundary}--\r\n".encode()
    )
    body = b"".join(chunks)
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    started = time.perf_counter()
    for _ in range(12):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                response.read()
                status = response.status
            return status, (time.perf_counter() - started) * 1000.0
        except urllib.error.HTTPError as exc:
            if exc.code != 503:
                raise
            time.sleep(0.05)
    raise TimeoutError("still busy after retries")


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100) * (len(ordered) - 1)))))
    return ordered[index]


def _memory() -> tuple[float | None, int | None]:
    vram = None
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        vram = float(raw.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        vram = None
    rss = None
    me = os.getpid()
    for proc in psutil.process_iter(["pid"]):
        if proc.pid == me:
            continue
        try:
            command = " ".join(proc.cmdline())
            size = int(proc.memory_info().rss)
        except (psutil.Error, OSError):
            continue
        if "app.main" in command and "--port 8765" in command and (rss is None or size > rss):
            rss = size
    return vram, rss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=30)
    args = parser.parse_args()
    blob = _jpeg(0)
    # One warm-up call, then the timed calls. Each image differs so the result cache misses.
    _post(args.url + "/api/predict", blob, {"model": "f1", "stress": "false", "saliency": "false"})
    timings: dict[str, list[float]] = {"plain": [], "stress": [], "saliency": []}
    errors = 0
    for _ in range(args.requests):
        for name, fields in (
            ("plain", {"model": "f1", "stress": "false", "saliency": "false"}),
            ("stress", {"model": "f1", "stress": "true", "saliency": "false"}),
            ("saliency", {"model": "f1", "stress": "false", "saliency": "true"}),
        ):
            try:
                status, elapsed = _post(args.url + "/api/predict", _jpeg(len(timings[name]) + 1), fields)
            except OSError:
                errors += 1
                continue
            if status != 200:
                errors += 1
            else:
                timings[name].append(elapsed)
    summary = {
        name: {
            "n": len(values),
            "p50_ms": _percentile(values, 50) if values else None,
            "p95_ms": _percentile(values, 95) if values else None,
        }
        for name, values in timings.items()
    }
    started = time.perf_counter()
    boundary = "----dinomacbatch"
    parts = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nf1\r\n".encode()]
    for index in range(20):
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{index}.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n".encode()
            + _jpeg(10_000 + index)
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    request = urllib.request.Request(
        args.url + "/api/predict",
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()
        batch_status = response.status
    batch_ms = (time.perf_counter() - started) * 1000.0
    concurrent = []
    lock = threading.Lock()

    def one(seed: int) -> None:
        status, elapsed = _post(args.url + "/api/predict", _jpeg(20_000 + seed), {"model": "f2", "stress": "false", "saliency": "false"})
        with lock:
            concurrent.append((status, elapsed))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    vram_before, rss_before = _memory()
    for index in range(200):
        status, _elapsed = _post(args.url + "/api/predict", _jpeg(30_000 + index), {"model": "f1", "stress": "false", "saliency": "false"})
        if status != 200:
            errors += 1
    vram_after, rss_after = _memory()
    report = {
        "errors": errors,
        "single": summary,
        "batch20_ms": batch_ms,
        "batch20_status": batch_status,
        "concurrent20_errors": sum(1 for status, _ in concurrent if status != 200),
        "concurrent20_p95_ms": _percentile([elapsed for status, elapsed in concurrent if status == 200], 95),
        "mean_plain_ms": statistics.fmean(timings["plain"]) if timings["plain"] else None,
        "vram_used_mib_before": vram_before,
        "vram_used_mib_after": vram_after,
        "vram_growth_mib": None if vram_before is None or vram_after is None else vram_after - vram_before,
        "server_rss_bytes_before": rss_before,
        "server_rss_bytes_after": rss_after,
        "server_rss_growth_mib": None if rss_before is None or rss_after is None else (rss_after - rss_before) / (1024 * 1024),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
