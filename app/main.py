"""Local detector API. Binds to 127.0.0.1 and serves the built UI when it exists."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import socket
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.queue import GpuQueue, QueueFull, QueueTimeout, ResultCache
from app.results_data import build_results
from app.thresholds import build_thresholds
from dinomac.serve import (
    ROOT,
    UploadRejected,
    analyze_rgb,
    decode_upload,
    file_sha256,
    load_runtime,
)

log = logging.getLogger("dinomac.ui")
_STEM = re.compile(r"^fig\d{2}_[a-z0-9_]+$")
_MAX_FILES = 20


def _safe_name(name: str | None) -> str:
    base = Path(name or "image").name
    cleaned = "".join(ch for ch in base if ch.isprintable() and ch not in "\\/")[:120]
    return cleaned or "image"


def _flag(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def choose_samples(root: Path = ROOT, n: int = 4, seed: int = 42) -> list[dict[str, Any]]:
    """Fixed-seed sample list. Labels stay server-side until a prediction is returned."""
    rng = np.random.default_rng(seed)
    catalog: list[dict[str, Any]] = []
    serial = 0
    for label, folder in (("real", "Real"), ("fake", "Fake")):
        directory = root / "Dataset" / "Test" / folder
        files = sorted(directory.glob("*.jpg")) if directory.is_dir() else []
        if len(files) < n:
            continue
        picks = sorted(int(i) for i in rng.choice(len(files), size=n, replace=False))
        for index in picks:
            serial += 1
            catalog.append({
                "id": f"s{serial}",
                "path": files[index],
                "known_label": label,
            })
    return catalog


def _thumbs(root: Path) -> None:
    dest_dir = root / "app" / "cache" / "thumbs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    folder = root / "figures"
    for png in sorted(folder.glob("fig*.png")):
        if not _STEM.match(png.stem):
            continue
        dest = dest_dir / f"{png.stem}.webp"
        if dest.is_file() and dest.stat().st_mtime >= png.stat().st_mtime:
            continue
        with Image.open(png) as im:
            frame = im.convert("RGB")
            frame.thumbnail((640, 640))
            frame.save(dest, "WEBP", quality=75, method=4)


def _analysis_job(runtime, cache: ResultCache, items: list[dict[str, Any]], model: str, stress: bool, saliency: bool):
    results: list[dict[str, Any]] = [None] * len(items)  # type: ignore[list-item]
    pending: list[tuple[int, dict[str, Any], tuple]] = []
    for index, item in enumerate(items):
        key = (file_sha256(item["data"]), model, stress, saliency)
        hit = cache.get(key)
        if hit is not None:
            row = dict(hit)
            row["name"] = item["name"]
            row["known_label"] = item.get("known_label")
            row["cache"] = "hit"
            results[index] = row
        else:
            pending.append((index, item, key))
    for index, item, key in pending:
        rgb, decoded = decode_upload(item["data"])
        body = analyze_rgb(runtime, model, rgb, decoded, stress=stress, saliency=saliency)
        body["name"] = item["name"]
        body["known_label"] = item.get("known_label")
        body["cache"] = "miss"
        stored = {k: v for k, v in body.items() if k not in {"name", "known_label", "cache"}}
        cache.put(key, stored)
        results[index] = body
    return results


def create_app(
    *,
    device: str = "cuda",
    runtime=None,
    autoload: bool = True,
    origin: str = "http://127.0.0.1:8000",
    root: Path = ROOT,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started = time.perf_counter()
        app.state.booting = True
        if app.state.runtime is None and app.state.autoload:
            app.state.thresholds = build_thresholds(app.state.root)
            app.state.runtime = load_runtime(app.state.device, app.state.root, app.state.thresholds)
        elif app.state.runtime is not None and not getattr(app.state.runtime, "thresholds", None):
            app.state.runtime.thresholds = build_thresholds(app.state.root)
        app.state.samples = {row["id"]: row for row in choose_samples(app.state.root)}
        try:
            _thumbs(app.state.root)
        except (OSError, ValueError) as exc:
            log.warning("thumbnail generation failed: %s", type(exc).__name__)
        app.state.ready_seconds = time.perf_counter() - started
        app.state.booting = False
        _write_startup(app)
        log.info(
            "ready device=%s cpu_mode=%s seconds=%.2f",
            app.state.device,
            bool(app.state.runtime and app.state.runtime.cpu_mode),
            app.state.ready_seconds,
        )
        yield
        queue = getattr(app.state, "queue", None)
        if queue is not None:
            queue.close()

    app = FastAPI(title="DINO-MAC Detector", lifespan=lifespan)
    app.state.device = device
    app.state.runtime = runtime
    app.state.autoload = autoload and runtime is None
    app.state.origin = origin
    app.state.root = root
    app.state.cache = ResultCache(64)
    app.state.queue = GpuQueue(_call_job, max_pending=8, timeout_s=30.0)
    app.state.booting = True
    app.state.ready_seconds = None
    app.state.samples = {}
    app.state.thresholds = None
    app.state.results = None

    app.add_middleware(GZipMiddleware, minimum_size=512)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(UploadRejected)
    async def _rejected(_request: Request, exc: UploadRejected) -> JSONResponse:
        log.info("rejected code=%s status=%s", exc.code, exc.status)
        return JSONResponse({"error": exc.code, "detail": exc.detail}, status_code=exc.status)

    @app.exception_handler(QueueFull)
    async def _full(_request: Request, _exc: QueueFull) -> JSONResponse:
        return JSONResponse(
            {"error": "busy", "detail": "The detector is busy. Try again in a moment."},
            status_code=503,
            headers={"Retry-After": "2"},
        )

    @app.exception_handler(QueueTimeout)
    async def _timeout(_request: Request, _exc: QueueTimeout) -> JSONResponse:
        return JSONResponse(
            {"error": "timeout", "detail": "Scoring did not finish within 30 seconds."},
            status_code=504,
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        rt = app.state.runtime
        return {
            "status": "ready" if rt is not None and not app.state.booting else "loading",
            "device": app.state.device,
            "gpu_name": None if rt is None else rt.gpu_name,
            "models_loaded": [] if rt is None else sorted(rt.models),
            "cpu_mode": bool(rt and rt.cpu_mode),
            "warmup": bool(rt and rt.ready and not app.state.booting),
            "ready_seconds": app.state.ready_seconds,
            "versions": {} if rt is None else rt.versions,
        }

    @app.get("/api/model-info")
    async def model_info() -> dict[str, Any]:
        rt = _require_runtime(app)
        models = {}
        for key, loaded in rt.models.items():
            block = rt.thresholds["models"][key]
            models[key] = {
                "checkpoint_hash": loaded.frozen.get("checkpoint_hash"),
                "head_type": loaded.config.get("head_type"),
                "backbone": loaded.config.get("repo_id"),
                "samples_seen": loaded.config.get("n_seen"),
                "precision": loaded.frozen.get("precision"),
                "lora_start_block": loaded.config.get("lora_start_block"),
                "thresholds": block,
            }
        return {"models": models, "limitation": "Scores are uncalibrated estimates from one dataset of about 256 px face images."}

    @app.get("/api/samples")
    async def samples() -> dict[str, Any]:
        rows = [{"id": row["id"], "url": f"/api/samples/{row['id']}"} for row in app.state.samples.values()]
        if not rows:
            return {"samples": [], "detail": "not available"}
        return {"samples": rows}

    @app.get("/api/samples/{sample_id}")
    async def sample_file(sample_id: str) -> Response:
        row = app.state.samples.get(sample_id)
        if row is None:
            return JSONResponse({"error": "unknown_sample", "detail": "Unknown sample."}, status_code=404)
        path = Path(row["path"])
        if not path.is_file():
            return JSONResponse({"error": "missing_sample", "detail": "not available"}, status_code=404)
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/predict")
    async def predict(
        files: list[UploadFile] | None = File(default=None),
        sample_ids: str | None = Form(default=None),
        model: str = Form(default="f1"),
        stress: str = Form(default="false"),
        saliency: str = Form(default="false"),
    ) -> dict[str, Any]:
        if model not in {"f1", "f2"}:
            raise UploadRejected("unknown_model", "Model must be f1 or f2.")
        items = await _collect_items(app, files, sample_ids)
        if not items:
            raise UploadRejected("no_image", "Add an image or choose a sample.")
        if len(items) > _MAX_FILES:
            raise UploadRejected("too_many", "At most 20 images per request.")
        rt = _require_runtime(app)
        if model not in rt.models:
            raise UploadRejected("unknown_model", "Model must be f1 or f2.")
        log.info("predict model=%s count=%s stress=%s saliency=%s", model, len(items), _flag(stress), _flag(saliency))
        job = {
            "runtime": rt,
            "cache": app.state.cache,
            "items": items,
            "model": model,
            "stress": _flag(stress),
            "saliency": _flag(saliency),
        }
        try:
            rows = await asyncio.to_thread(app.state.queue.submit, _predict_job, job)
        except UploadRejected:
            raise
        return {
            "model": model,
            "device": rt.device.type,
            "cpu_mode": rt.cpu_mode,
            "results": rows,
        }

    @app.get("/api/results")
    async def results() -> dict[str, Any]:
        if app.state.results is None:
            app.state.results = await asyncio.to_thread(build_results, app.state.root)
        return app.state.results

    @app.get("/api/figures/{name}")
    async def figure(name: str) -> Response:
        thumb = name.endswith(".webp")
        stem = name[:-5] if thumb else name[:-4] if name.endswith(".png") else name
        if not _STEM.match(stem):
            return JSONResponse({"error": "unknown_figure", "detail": "not available"}, status_code=404)
        if thumb:
            path = app.state.root / "app" / "cache" / "thumbs" / f"{stem}.webp"
            media = "image/webp"
        else:
            path = app.state.root / "figures" / f"{stem}.png"
            media = "image/png"
        if not path.is_file():
            return JSONResponse({"error": "missing_figure", "detail": "not available"}, status_code=404)
        return FileResponse(path, media_type=media)

    dist = root / "ui" / "dist"
    if (dist / "index.html").is_file():
        assets = dist / "assets"
        if assets.is_dir():
            app.mount("/assets", _HashedAssets(directory=assets), name="assets")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

        @app.get("/{path:path}")
        async def spa(path: str) -> Response:
            if path.startswith("api/"):
                return JSONResponse({"error": "not_found", "detail": "not available"}, status_code=404)
            candidate = (dist / path).resolve()
            if candidate.is_file() and dist.resolve() in candidate.parents:
                return FileResponse(candidate, headers={"Cache-Control": "no-cache"})
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    return app


def _call_job(fn, job):
    return fn(job)


def _predict_job(job: dict[str, Any]):
    return _analysis_job(job["runtime"], job["cache"], job["items"], job["model"], job["stress"], job["saliency"])


def _require_runtime(app: FastAPI):
    rt = app.state.runtime
    if rt is None or app.state.booting:
        raise UploadRejected("loading", "The model is still loading.", 503)
    return rt


async def _collect_items(app: FastAPI, files: list[UploadFile] | None, sample_ids: str | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for upload in files or []:
        if upload is None:
            continue
        data = await upload.read()
        name = _safe_name(upload.filename)
        # Validate early so a bad file never reaches the GPU or the logs.
        decode_upload(data)
        items.append({"name": name, "data": data, "known_label": None})
    ids = [part.strip() for part in (sample_ids or "").split(",") if part.strip()]
    for sample_id in ids:
        row = app.state.samples.get(sample_id)
        if row is None:
            raise UploadRejected("unknown_sample", "Unknown sample.")
        data = Path(row["path"]).read_bytes()
        items.append({"name": f"sample-{sample_id}.jpg", "data": data, "known_label": row["known_label"]})
    return items


def _write_startup(app: FastAPI) -> None:
    rt = app.state.runtime
    payload = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": app.state.device,
        "cpu_mode": bool(rt and rt.cpu_mode),
        "gpu_name": None if rt is None else rt.gpu_name,
        "ready_seconds": app.state.ready_seconds,
        "model_load_seconds": None if rt is None else rt.warmup_seconds,
        "models": [] if rt is None else sorted(rt.models),
    }
    path = app.state.root / "logs" / "ui_startup.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


class _HashedAssets(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def _free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="DINO-MAC Detector")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    host = "127.0.0.1"
    if args.host != host:
        raise SystemExit("The detector binds to 127.0.0.1 only.")
    if args.port == 0:
        port = _free_port(host)
    elif _port_free(host, args.port):
        port = args.port
    else:
        port = _free_port(host)
        print(f"Port {args.port} is in use; using {port}", flush=True)
    origin = f"http://{host}:{port}"
    app = create_app(device=args.device, origin=origin)
    import uvicorn

    print(f"DINO-MAC Detector at {origin}/", flush=True)
    uvicorn.run(app, host=host, port=port, workers=1, reload=False, access_log=False, log_level="info")


if __name__ == "__main__":
    main()
