"""Inference helpers for the local detector.

Reuses the training project's model export, crop, normalization and corruptions.
Does not write into ``runs/``, ``Dataset/``, ``reports/`` or ``figures/``.
"""

from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from . import corruptions as C
from . import data as D
from . import engine
from .metrics import fpr_at_threshold, sigmoid
from .model import DinoMacModel

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000
CROP = 224
SHORT_SIDE = 256
STRESS_NAMES: tuple[str, ...] = ("clean",) + tuple(C.SEEN_CONDITIONS)
GRID = 7
PATCH = CROP // GRID  # 32

LIMITATION = (
    "This score is an uncalibrated estimate, not a probability of truth. "
    "The model was trained on one dataset of about 256 px face images and may fail "
    "on other generators, non-face images, or heavily edited photos."
)

_MAGIC = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"RIFF", "webp"),
)


class UploadRejected(ValueError):
    """A user image failed validation. ``code`` is a stable machine string."""

    def __init__(self, code: str, detail: str, status: int = 400) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status = status


def _sniff(data: bytes) -> str:
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    for magic, kind in _MAGIC:
        if kind == "webp":
            continue
        if data.startswith(magic):
            return kind
    raise UploadRejected("unsupported_type", "Only JPEG, PNG and WebP images are accepted.")


def _reject_declared_png(data: bytes) -> None:
    """Refuse a PNG from its header so Pillow never warns about a decompression bomb."""
    if len(data) < 24 or data[12:16] != b"IHDR":
        return
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if width > 0 and height > 0 and width * height > MAX_PIXELS:
        raise UploadRejected("too_many_pixels", "The image exceeds the pixel cap.", 413)


def _open_image(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise UploadRejected("too_large", "Each image must be at most 10 MB.", 413)
    kind = _sniff(data)
    if kind == "png":
        _reject_declared_png(data)
    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        im = Image.open(io.BytesIO(data))
        if kind == "jpeg" and len(data) >= 1_500_000:
            im.draft("RGB", (SHORT_SIDE * 4, SHORT_SIDE * 4))
        im.load()
    except Image.DecompressionBombError as exc:
        raise UploadRejected("too_many_pixels", "The image exceeds the pixel cap.", 413) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadRejected("corrupt", "The file could not be decoded as an image.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous
    n_frames = int(getattr(im, "n_frames", 1) or 1)
    if n_frames > 1 or bool(getattr(im, "is_animated", False)):
        raise UploadRejected("animated", "Animated images are not accepted.")
    if im.width * im.height > MAX_PIXELS:
        raise UploadRejected("too_many_pixels", "The image exceeds the pixel cap.", 413)
    return im


def decode_upload(data: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Bytes to uint8 RGB, with EXIF orientation and alpha flattened onto white."""
    im = _open_image(data)
    orientation = im.getexif().get(274)
    transposed = ImageOps.exif_transpose(im)
    if transposed is None:
        transposed = im
    exif_applied = orientation not in (None, 0, 1)
    im = transposed
    alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
    if alpha:
        rgba = im.convert("RGBA")
        base = Image.new("RGB", rgba.size, (255, 255, 255))
        base.paste(rgba, mask=rgba.getchannel("A"))
        im = base
    rgb_im = im.convert("RGB")
    rgb = np.asarray(rgb_im, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise UploadRejected("corrupt", "The file did not decode to an RGB image.")
    info = {
        "original_width": int(rgb.shape[1]),
        "original_height": int(rgb.shape[0]),
        "exif_transposed": bool(exif_applied),
        "alpha_flattened": bool(alpha),
    }
    return np.ascontiguousarray(rgb), info


def _crop_box(top: int, left: int, src_h: int, src_w: int, out_h: int, out_w: int) -> dict[str, float]:
    return {
        "left": left / src_w,
        "top": top / src_h,
        "width": CROP / out_w,
        "height": CROP / out_h,
    }


def preprocess_rgb(rgb: np.ndarray, decoded: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """224 crop. Native-like images use the evaluation crop; others follow the upload spec."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise UploadRejected("corrupt", "Expected a uint8 RGB image.")
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    warnings: list[str] = []
    if min(h, w) < CROP:
        warnings.append("Short side below 224: the image was upscaled and the estimate is less reliable.")
    if max(h, w) >= 2048:
        warnings.append("Very large image: it was heavily downscaled before scoring.")
    if h != w:
        warnings.append("Non-square image: a center crop was used.")
    if decoded and decoded.get("alpha_flattened"):
        warnings.append("Alpha channel flattened onto white.")
    if decoded and decoded.get("exif_transposed"):
        warnings.append("EXIF orientation was applied.")

    native = bool(D.is_native_like(h, w, CROP))
    if native:
        crop = D.center_crop(rgb, CROP)
        top, left = (h - CROP) // 2, (w - CROP) // 2
        box = _crop_box(top, left, h, w, h, w)
        steps = ["EXIF orientation and RGB conversion", "center crop 224 (native size, no resize)"]
        resized_to = None
    else:
        resized = D._resize_short_side(rgb, SHORT_SIDE)
        rh, rw = int(resized.shape[0]), int(resized.shape[1])
        top, left = (rh - CROP) // 2, (rw - CROP) // 2
        crop = np.ascontiguousarray(resized[top : top + CROP, left : left + CROP])
        # Map the crop back onto the original so the preview box lines up.
        box = {
            "left": (left / rw),
            "top": (top / rh),
            "width": CROP / rw,
            "height": CROP / rh,
        }
        steps = [
            "EXIF orientation and RGB conversion",
            "resize short side to 256 (bicubic)",
            "center crop 224",
        ]
        resized_to = SHORT_SIDE
    if crop.shape != (CROP, CROP, 3):
        raise UploadRejected("corrupt", "Preprocessing did not produce a 224 px crop.")
    report = {
        "original_width": h,
        "original_height": w,
        "native_like": native,
        "resized_short_side_to": resized_to,
        "crop_px": CROP,
        "crop_box": box,
        "steps": steps,
        "warnings": warnings,
        "exif_transposed": bool(decoded and decoded.get("exif_transposed")),
        "alpha_flattened": bool(decoded and decoded.get("alpha_flattened")),
    }
    return crop, report


def stress_crops(rgb: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Clean plus the 15 seen corruptions, applied before the crop. Deterministic."""
    image_hash = D.pixel_sha256(rgb)
    out: list[tuple[str, np.ndarray]] = []
    for name in STRESS_NAMES:
        seed = 0 if name == "clean" else C.condition_seed(image_hash, name)
        corrupted = C.apply_condition(name, rgb, seed)
        crop, _ = preprocess_rgb(corrupted)
        out.append((name, crop))
    if len(out) != 16:
        raise RuntimeError(f"stress grid produced {len(out)} images, expected 16")
    return out


def occlusion_batch(crop: np.ndarray) -> np.ndarray:
    """49 copies of ``crop`` with one 32 px gray patch each, row-major."""
    if crop.shape != (CROP, CROP, 3):
        raise ValueError(f"occlusion expects {(CROP, CROP, 3)}, got {crop.shape}")
    batch = np.empty((GRID * GRID, CROP, CROP, 3), dtype=np.uint8)
    k = 0
    for row in range(GRID):
        for col in range(GRID):
            view = crop.copy()
            y0, x0 = row * PATCH, col * PATCH
            view[y0 : y0 + PATCH, x0 : x0 + PATCH] = 128
            batch[k] = view
            k += 1
    return batch


def zone_for(score: float, balanced: float, strict: float) -> str:
    """Three zones. A score at or above the strict threshold is always Likely fake."""
    if score >= strict:
        return "likely_fake"
    if score >= balanced:
        return "uncertain_leans_fake"
    return "likely_real"


ZONE_LABEL = {
    "likely_fake": "Likely fake",
    "uncertain_leans_fake": "Uncertain, leans fake",
    "likely_real": "Likely real",
}

ZONE_MEANING = {
    "likely_fake": "The score is at or above the strict threshold from clean validation reals.",
    "uncertain_leans_fake": "The score sits between the balanced threshold and the strict threshold.",
    "likely_real": "The score is below the balanced threshold.",
}


def youden_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """Threshold maximizing TPR minus FPR. Ties keep the lower threshold.

    ``probabilities`` are P(fake). A sample is called fake when ``score >= threshold``.
    """
    y = np.asarray(labels).astype(np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("labels and probabilities must be non-empty and the same length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Youden's J needs both classes")
    order = np.argsort(p, kind="mergesort")
    y_s = y[order]
    p_s = p[order]
    tp = 0
    fp = 0
    best_j = -np.inf
    best_t = float(p_s[-1])
    i = p_s.shape[0] - 1
    while i >= 0:
        t = float(p_s[i])
        while i >= 0 and float(p_s[i]) == t:
            if y_s[i] == 1:
                tp += 1
            else:
                fp += 1
            i -= 1
        j = tp / n_pos - fp / n_neg
        if j > best_j + 1e-15 or (abs(j - best_j) <= 1e-15 and t < best_t):
            best_j = float(j)
            best_t = t
    return best_t, float(best_j)


def operating_rates(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(labels).astype(np.int64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    pos = p[y == 1]
    recall = float(np.mean(pos >= threshold)) if pos.size else float("nan")
    return {
        "fpr": float(fpr_at_threshold(y, p, threshold)),
        "recall": recall,
        "n": int(y.shape[0]),
    }


@dataclass
class LoadedModel:
    key: str
    run_dir: Path
    model: DinoMacModel
    frozen: dict[str, Any]
    config: dict[str, Any]


@dataclass
class Runtime:
    device: torch.device
    cpu_mode: bool
    gpu_name: str
    models: dict[str, LoadedModel]
    thresholds: dict[str, Any]
    warmup_seconds: float
    ready: bool = True
    versions: dict[str, str] = field(default_factory=dict)

    def model(self, key: str) -> LoadedModel:
        if key not in self.models:
            raise UploadRejected("unknown_model", "Model must be f1 or f2.")
        return self.models[key]


def _gpu_name(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    return str(torch.cuda.get_device_name(device))


def load_one(key: str, run_dir: Path, device: torch.device) -> LoadedModel:
    cfg = engine._read_config(run_dir / "config.json")
    frozen = engine.load_frozen(run_dir)
    model = engine.build_model(cfg, device=device)
    engine.load_checkpoint(run_dir / "best.pt", model)
    model.export_inference()
    model.eval()
    return LoadedModel(key=key, run_dir=run_dir, model=model, frozen=frozen, config=cfg.to_dict())


def score_uint8(model: DinoMacModel, batch: np.ndarray, device: torch.device) -> np.ndarray:
    """Final-head logits for uint8 ``[B,224,224,3]``, fp32, same normalization as evaluation."""
    if batch.dtype != np.uint8 or batch.ndim != 4 or batch.shape[1:] != (CROP, CROP, 3):
        raise ValueError(f"expected uint8 [B,224,224,3], got {batch.dtype} {batch.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(batch))
    if device.type == "cuda":
        tensor = tensor.pin_memory()
    with torch.inference_mode():
        logits = model(engine.prepare_images(tensor, device), return_aux=False)["logits_final"]
        out = logits.detach().float().cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite logits")
    return out


def warmup(runtime: Runtime, rounds: int = 3) -> None:
    dummy = np.zeros((1, CROP, CROP, 3), dtype=np.uint8)
    for _ in range(rounds):
        for loaded in runtime.models.values():
            score_uint8(loaded.model, dummy, runtime.device)
    if runtime.device.type == "cuda":
        torch.cuda.synchronize()


def load_runtime(device_name: str, root: Path = ROOT, thresholds: dict[str, Any] | None = None) -> Runtime:
    """Load F1 and F2, export them, and run three warm-up forwards."""
    if device_name == "cuda":
        device = engine.require_cuda()
        cpu_mode = False
    elif device_name == "cpu":
        device = torch.device("cpu")
        cpu_mode = True
    else:
        raise RuntimeError(f"device must be 'cuda' or 'cpu', got {device_name!r}")
    t0 = time.perf_counter()
    models = {
        "f1": load_one("f1", root / "runs" / "f1_cls", device),
        "f2": load_one("f2", root / "runs" / "f2_mac", device),
    }
    if thresholds is None:
        from app.thresholds import build_thresholds

        thresholds = build_thresholds(root)
    runtime = Runtime(
        device=device,
        cpu_mode=cpu_mode,
        gpu_name=_gpu_name(device),
        models=models,
        thresholds=thresholds,
        warmup_seconds=0.0,
        versions={"torch": torch.__version__, "numpy": np.__version__},
    )
    warmup(runtime, 3)
    runtime.warmup_seconds = time.perf_counter() - t0
    return runtime


def _rates_note(block: dict[str, Any], which: str) -> dict[str, Any]:
    stats = block["test_at_" + which]
    return {
        "threshold": which,
        "fpr": stats["fpr"],
        "recall": stats["recall"],
        "note": stats["note"],
    }


def describe(score: float, block: dict[str, Any]) -> dict[str, Any]:
    balanced = float(block["balanced"]["value"])
    strict = float(block["strict"]["value"])
    zone = zone_for(score, balanced, strict)
    return {
        "score": score,
        "zone": zone,
        "zone_label": ZONE_LABEL[zone],
        "meaning": ZONE_MEANING[zone],
        "limitation": LIMITATION,
        "thresholds": {"balanced": balanced, "strict": strict},
        "test_at_thresholds": {
            "strict": _rates_note(block, "strict"),
            "balanced": _rates_note(block, "balanced"),
        },
    }


def score_crop(runtime: Runtime, key: str, crop: np.ndarray) -> tuple[float, float]:
    logit = float(score_uint8(runtime.model(key).model, crop[None], runtime.device)[0])
    return logit, float(sigmoid(np.asarray([logit]))[0])


def analyze_rgb(
    runtime: Runtime,
    key: str,
    rgb: np.ndarray,
    decoded: dict[str, Any],
    *,
    stress: bool,
    saliency: bool,
) -> dict[str, Any]:
    """Score one decoded RGB image. Optional stress (16) and occlusion (49) batches."""
    t0 = time.perf_counter()
    crop, report = preprocess_rgb(rgb, decoded)
    t_prep = time.perf_counter()
    logit, score = score_crop(runtime, key, crop)
    t_infer = time.perf_counter()
    block = runtime.thresholds["models"][key]
    body = describe(score, block)
    body["logit"] = logit
    body["preprocess"] = report
    stress_payload = None
    saliency_payload = None
    if stress:
        pairs = stress_crops(rgb)
        batch = np.stack([c for _, c in pairs], axis=0)
        logits = score_uint8(runtime.model(key).model, batch, runtime.device)
        probs = sigmoid(logits)
        clean_zone = None
        rows = []
        same = 0
        for (name, _), prob in zip(pairs, probs):
            row = describe(float(prob), block)
            row["name"] = name
            row.pop("test_at_thresholds", None)
            row.pop("limitation", None)
            rows.append({"name": name, "score": row["score"], "zone": row["zone"], "zone_label": row["zone_label"]})
            if name == "clean":
                clean_zone = row["zone"]
        for row in rows:
            if row["name"] != "clean" and row["zone"] == clean_zone:
                same += 1
        stress_payload = {"conditions": rows, "unchanged": same, "of": 15}
    if saliency:
        occ = occlusion_batch(crop)
        occ_logits = score_uint8(runtime.model(key).model, occ, runtime.device)
        occ_probs = sigmoid(occ_logits).reshape(GRID, GRID)
        delta = occ_probs - score
        saliency_payload = {
            "grid": GRID,
            "scores": occ_probs.tolist(),
            "delta": delta.tolist(),
            "note": "How the score reacts to hiding regions. This does not show where an image was altered.",
        }
    t_end = time.perf_counter()
    body["stress"] = stress_payload
    body["saliency"] = saliency_payload
    body["timings_ms"] = {
        "preprocess": (t_prep - t0) * 1000.0,
        "infer": (t_infer - t_prep) * 1000.0,
        "total": (t_end - t0) * 1000.0,
    }
    return body


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
