"""Hugging Face Space entry: Gradio deepfake detector (F1 CLS / F2 MAC)."""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

# Gradio 5 also starts a Node server on 7861. Spaces already uses that port, so the app exits.
os.environ["GRADIO_SSR_MODE"] = "false"

# ZeroGPU patches torch only if this import runs before torch is loaded.
import spaces
import gradio as gr
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

ROOT = Path(__file__).resolve().parent

# Spaces injects HF_TOKEN as an env secret; make it visible to huggingface_hub/transformers.
_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
print("HF_TOKEN is set." if _token else "HF_TOKEN is missing. Gated DINOv3 cannot download.", flush=True)
if _token:
    os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", _token)
    try:
        from huggingface_hub import login

        login(token=_token, add_to_git_credential=False)
    except Exception:
        pass

from dinomac.metrics import sigmoid  # noqa: E402
from dinomac.serve import (  # noqa: E402
    LIMITATION,
    ZONE_LABEL,
    ZONE_MEANING,
    decode_upload,
    describe,
    load_one,
    preprocess_rgb,
    score_uint8,
    zone_for,
)

_REQUIRED = (
    ROOT / "thresholds.json",
    ROOT / "runs" / "f1_cls" / "best.pt",
    ROOT / "runs" / "f1_cls" / "config.json",
    ROOT / "runs" / "f1_cls" / "frozen.json",
    ROOT / "runs" / "f2_mac" / "best.pt",
    ROOT / "runs" / "f2_mac" / "config.json",
    ROOT / "runs" / "f2_mac" / "frozen.json",
)
_missing = [str(p.relative_to(ROOT)) for p in _REQUIRED if not p.is_file() or p.stat().st_size == 0]
if _missing:
    raise FileNotFoundError(
        "Space pack is incomplete (missing or empty): " + ", ".join(_missing)
    )

THRESHOLDS = json.loads((ROOT / "thresholds.json").read_text(encoding="utf-8"))
_MODELS: dict | None = None
_DEVICE: torch.device | None = None


def device() -> torch.device:
    """ZeroGPU forbids torch.cuda.is_available() / _cuda_init in the main process.

    Call this only from the @spaces.GPU function. The string device is what the
    ZeroGPU patch intercepts; an integer device id is not.
    """
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cuda")
    return _DEVICE


def models():
    global _MODELS
    if _MODELS is None:
        dev = device()
        _MODELS = {
            "f1": load_one("f1", ROOT / "runs" / "f1_cls", dev),
            "f2": load_one("f2", ROOT / "runs" / "f2_mac", dev),
        }
        dummy = np.zeros((1, 224, 224, 3), dtype=np.uint8)
        for loaded in _MODELS.values():
            score_uint8(loaded.model, dummy, dev)
    return _MODELS


def _predict_impl(image: Image.Image | None, model_name: str):
    if image is None:
        return "Please upload an image.", "", ""
    key = "f1" if str(model_name).startswith("F1") else "f2"
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=95)
    try:
        rgb, decoded = decode_upload(buf.getvalue())
        crop, report = preprocess_rgb(rgb, decoded)
        loaded = models()[key]
        logit = float(score_uint8(loaded.model, crop[None], device())[0])
        score = float(sigmoid(np.asarray([logit]))[0])
    except Exception as exc:  # noqa: BLE001 — surface decode/score errors in the UI
        return f"Error: {exc}", "", LIMITATION

    block = THRESHOLDS["models"][key]
    balanced = float(block["balanced"]["value"])
    strict = float(block["strict"]["value"])
    zone = zone_for(score, balanced, strict)
    detail = (
        f"Model: {model_name}\n"
        f"Score (P fake): {score:.5f}\n"
        f"Logit: {logit:.5f}\n"
        f"Balanced threshold: {balanced:.5f}\n"
        f"Strict threshold: {strict:.5f}\n"
        f"Input: {report.get('original_width')}×{report.get('original_height')} → 224 crop\n"
        f"Device: {device()}"
    )
    return ZONE_LABEL[zone], ZONE_MEANING[zone], detail + "\n\n" + LIMITATION


def _row_for(image: Image.Image, model_name: str, filename: str) -> dict:
    """One score as the JSON shape the Vercel Detect page already expects."""
    key = "f1" if str(model_name).startswith("F1") or model_name == "f1" else "f2"
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=95)
    started = time.perf_counter()
    rgb, decoded = decode_upload(buf.getvalue())
    crop, report = preprocess_rgb(rgb, decoded)
    prepared = time.perf_counter()
    logit = float(score_uint8(models()[key].model, crop[None], device())[0])
    score = float(sigmoid(np.asarray([logit]))[0])
    inferred = time.perf_counter()
    body = describe(score, THRESHOLDS["models"][key])
    body.update(
        {
            "name": filename or "image",
            "logit": logit,
            "preprocess": report,
            "stress": None,
            "saliency": None,
            "known_label": None,
            "cache": "miss",
            "timings_ms": {
                "preprocess": (prepared - started) * 1000.0,
                "infer": (inferred - prepared) * 1000.0,
                "total": (inferred - started) * 1000.0,
            },
        }
    )
    return body


@spaces.GPU(duration=120)
def predict(image: Image.Image | None, model_name: str):
    """Gradio App tab. Runs on a ZeroGPU worker. Must not return CUDA tensors."""
    return _predict_impl(image, model_name)


@spaces.GPU(duration=120)
def score_batch(images: list[Image.Image], model_name: str, names: list[str]) -> list[dict]:
    """Vercel /api/predict. One GPU reservation for the whole request."""
    return [_row_for(image, model_name, name) for image, name in zip(images, names)]


api = FastAPI()
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@api.get("/api/health")
def health() -> dict:
    return {
        "status": "ready",
        "cpu_mode": False,
        "gpu_name": "ZeroGPU",
        "models_loaded": ["f1", "f2"],
        "warmup": True,
    }


@api.get("/api/samples")
def samples() -> dict:
    return {"samples": []}


@api.get("/api/results", response_model=None)
def results():
    return JSONResponse(
        {"detail": "Charts stay in the project files. This Space only scores uploaded images."},
        status_code=404,
    )


@api.post("/api/predict", response_model=None)
async def api_predict(
    files: list[UploadFile] | None = File(default=None),
    model: str = Form(default="f1"),
    stress: str = Form(default="false"),
    saliency: str = Form(default="false"),
):
    del stress, saliency  # Vercel sends these off. Extra passes would burn the free GPU quota.
    if model not in {"f1", "f2"}:
        return JSONResponse({"detail": "Model must be f1 or f2."}, status_code=400)
    uploads = [item for item in (files or []) if item is not None]
    if not uploads:
        return JSONResponse({"detail": "Add an image."}, status_code=400)
    if len(uploads) > 8:
        return JSONResponse({"detail": "At most 8 images per request on the free Space."}, status_code=400)
    images: list[Image.Image] = []
    names: list[str] = []
    for upload in uploads:
        data = await upload.read()
        if len(data) > 10 * 1024 * 1024:
            return JSONResponse({"detail": "Each image must be at most 10 MB."}, status_code=413)
        try:
            images.append(Image.open(io.BytesIO(data)).convert("RGB"))
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"detail": f"Could not read {upload.filename or 'image'}: {exc}"}, status_code=400)
        names.append(upload.filename or "image")
    label = "F1 CLS" if model == "f1" else "F2 MAC"
    try:
        rows = score_batch(images, label, names)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"detail": str(exc)}, status_code=500)
    return {"model": model, "cpu_mode": False, "results": rows}


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Face image"),
        gr.Radio(choices=["F1 CLS", "F2 MAC"], value="F1 CLS", label="Model"),
    ],
    outputs=[
        gr.Textbox(label="Verdict"),
        gr.Textbox(label="Meaning"),
        gr.Textbox(label="Details"),
    ],
    title="Robust Deepfake Detection",
    description=(
        "Upload a face image. DINOv3-Small + LoRA scores it as real or fake.\n\n"
        "**F1 CLS** = class-token head. **F2 MAC** = multi-token head.\n\n"
        "Scores are uncalibrated estimates from one dataset — not proof an image is authentic."
    ),
    flagging_mode="never",
)

app = gr.mount_gradio_app(api, demo.queue(), path="/", ssr_mode=False)

if __name__ == "__main__":
    # Spaces sets PORT. / serves Gradio; /api/* serves the Vercel UI.
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
