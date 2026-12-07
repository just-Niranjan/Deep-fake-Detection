"""Image corruptions for DINO-MAC Lite (numpy + Pillow only).

All functions take and return ``uint8`` arrays of shape ``[H, W, 3]`` and never
modify their input. Corruptions are applied to the full native image, before
any crop.

Fixed operation order (for every multi-operation condition and for the
training sampler)::

    blur -> noise -> resample -> JPEG

* noise is Gaussian, added on the 0-255 scale and clipped;
* resample = bicubic down by ``factor`` then bicubic back up to the original size.

Training sampler (label-free by construction: its signature has no label):
20% clean, 50% one operation, 30% a mixture of 2-4 operations.
Parameters: JPEG quality U[10,90], blur radius U[0.3,2.5], noise sigma U[1,20],
downsample factor U[0.2,0.9]. Unseen families are never sampled in training.

Evaluation conditions are deterministic: the seed is derived from
``(image_hash, condition_name)`` via :func:`condition_seed`, so the same
(image, condition) always yields identical bytes (for a fixed Pillow/libjpeg/
libwebp build).
"""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageFilter

__all__ = [
    "OP_ORDER",
    "TRAIN_OPS",
    "Condition",
    "SEEN_CONDITIONS",
    "UNSEEN_CONDITIONS",
    "ALL_EVAL_CONDITIONS",
    "VAL_CORRUPTED_CONDITIONS",
    "apply_blur",
    "apply_noise",
    "apply_resample",
    "apply_jpeg",
    "apply_webp",
    "apply_motion_blur",
    "apply_shot_noise",
    "apply_color_shift",
    "apply_condition",
    "condition_seed",
    "training_corruption_sampler",
    "psnr",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

OP_ORDER: tuple[str, ...] = ("blur", "noise", "resample", "jpeg")
TRAIN_OPS: tuple[str, ...] = OP_ORDER  # the only ops the training sampler may use

P_CLEAN = 0.20
P_ONE_OP = 0.50
P_MIXTURE = 0.30

JPEG_Q_RANGE = (10.0, 90.0)
BLUR_RADIUS_RANGE = (0.3, 2.5)
NOISE_SIGMA_RANGE = (1.0, 20.0)
DOWNSAMPLE_RANGE = (0.2, 0.9)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _check_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy array, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape [H, W, 3], got {image.shape}")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError(f"image is empty: {image.shape}")


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(image))  # uint8 HWC3 -> RGB


def _from_pil(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"), dtype=np.uint8)  # np.array copies


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB between two uint8 images of equal shape (``inf`` if identical)."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return math.inf
    return float(20.0 * math.log10(255.0) - 10.0 * math.log10(mse))


# --------------------------------------------------------------------------- #
# Primitive operations
# --------------------------------------------------------------------------- #

def apply_blur(image: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur with the given radius (Pillow ``GaussianBlur``)."""
    _check_image(image)
    if radius < 0:
        raise ValueError("radius must be >= 0")
    if radius == 0:
        return image.copy()
    return _from_pil(_pil(image).filter(ImageFilter.GaussianBlur(radius=float(radius))))


def apply_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise on the 0-255 scale, rounded and clipped."""
    _check_image(image)
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    noise = rng.standard_normal(image.shape, dtype=np.float32) * np.float32(sigma)
    return _to_uint8(image.astype(np.float32) + noise)


def apply_resample(image: np.ndarray, factor: float) -> np.ndarray:
    """Bicubic downsample by ``factor`` (0 < factor <= 1) then bicubic upsample back."""
    _check_image(image)
    if not 0.0 < factor <= 1.0:
        raise ValueError("factor must be in (0, 1]")
    h, w = image.shape[:2]
    small_size = (max(1, int(round(w * factor))), max(1, int(round(h * factor))))
    img = _pil(image)
    small = img.resize(small_size, resample=Image.Resampling.BICUBIC)
    return _from_pil(small.resize((w, h), resample=Image.Resampling.BICUBIC))


def _roundtrip(image: np.ndarray, fmt: str, **save_kwargs: Any) -> np.ndarray:
    buf = io.BytesIO()
    _pil(image).save(buf, format=fmt, **save_kwargs)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return _from_pil(decoded)


def apply_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    """JPEG encode/decode round trip at the given quality (1-100)."""
    _check_image(image)
    q = int(round(quality))
    if not 1 <= q <= 100:
        raise ValueError("JPEG quality must be in [1, 100]")
    return _roundtrip(image, "JPEG", quality=q)


def apply_webp(image: np.ndarray, quality: int) -> np.ndarray:
    """Lossy WebP encode/decode round trip at the given quality (0-100)."""
    _check_image(image)
    q = int(round(quality))
    if not 0 <= q <= 100:
        raise ValueError("WebP quality must be in [0, 100]")
    return _roundtrip(image, "WEBP", quality=q, lossless=False)


def apply_motion_blur(image: np.ndarray, length: int = 9) -> np.ndarray:
    """Horizontal motion blur: ``length``-pixel box kernel, edge-replicated borders."""
    _check_image(image)
    length = int(length)
    if length < 1:
        raise ValueError("length must be >= 1")
    if length == 1:
        return image.copy()
    left = (length - 1) // 2
    right = length - 1 - left
    padded = np.pad(image.astype(np.float32), ((0, 0), (left, right), (0, 0)), mode="edge")
    w = image.shape[1]
    acc = np.zeros(image.shape, dtype=np.float32)
    for k in range(length):
        acc += padded[:, k : k + w, :]
    return _to_uint8(acc / np.float32(length))


def apply_shot_noise(image: np.ndarray, peak: float, rng: np.random.Generator) -> np.ndarray:
    """Poisson (shot) noise: ``Poisson(x/255 * peak) / peak * 255``."""
    _check_image(image)
    if peak <= 0:
        raise ValueError("peak must be > 0")
    lam = image.astype(np.float64) / 255.0 * float(peak)
    return _to_uint8(rng.poisson(lam).astype(np.float64) / float(peak) * 255.0)


def apply_color_shift(image: np.ndarray, gamma: float = 0.6, contrast: float = 0.7) -> np.ndarray:
    """Gamma (``x**gamma`` on [0,1]) followed by contrast scaling about the mean luminance."""
    _check_image(image)
    if gamma <= 0 or contrast < 0:
        raise ValueError("gamma must be > 0 and contrast >= 0")
    x = (image.astype(np.float64) / 255.0) ** float(gamma) * 255.0
    x = np.clip(np.rint(x), 0, 255)  # intermediate 8-bit image, as a real pipeline would store
    lum = x @ np.array([0.299, 0.587, 0.114])
    mean = float(lum.mean())
    return _to_uint8(mean + float(contrast) * (x - mean))


# --------------------------------------------------------------------------- #
# Conditions
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Condition:
    """A named, fully specified, deterministic evaluation corruption."""

    name: str
    family: str
    severity: int | None  # 1/2/3 for the seen grid, None for unseen
    seen: bool
    ops: tuple[tuple[str, Any], ...]  # applied in this order


def _fmt(x: float) -> str:
    return f"{x:g}"


def _build_seen() -> dict[str, Condition]:
    jpeg_q = (70, 40, 15)
    blur_r = (0.5, 1.0, 2.0)
    noise_s = (3.0, 8.0, 15.0)
    down_f = (0.75, 0.5, 0.25)
    out: dict[str, Condition] = {}
    for sev, q in enumerate(jpeg_q, 1):
        n = f"jpeg_{_fmt(q)}"
        out[n] = Condition(n, "jpeg", sev, True, (("jpeg", q),))
    for sev, r in enumerate(blur_r, 1):
        n = f"blur_{_fmt(r)}"
        out[n] = Condition(n, "blur", sev, True, (("blur", r),))
    for sev, s in enumerate(noise_s, 1):
        n = f"noise_{_fmt(s)}"
        out[n] = Condition(n, "noise", sev, True, (("noise", s),))
    for sev, f in enumerate(down_f, 1):
        n = f"down_{_fmt(f)}"
        out[n] = Condition(n, "downsample", sev, True, (("resample", f),))
    # Mixed: all four ops in the fixed order, at the mild/medium/severe levels above.
    for sev, label in enumerate(("mild", "medium", "severe"), 1):
        n = f"mixed_{label}"
        ops = (
            ("blur", blur_r[sev - 1]),
            ("noise", noise_s[sev - 1]),
            ("resample", down_f[sev - 1]),
            ("jpeg", jpeg_q[sev - 1]),
        )
        out[n] = Condition(n, "mixed", sev, True, ops)
    return out


def _build_unseen() -> dict[str, Condition]:
    specs = [
        Condition("webp_30", "webp", None, False, (("webp", 30),)),
        Condition("motion_9", "motion_blur", None, False, (("motion_blur", 9),)),
        Condition("shot_30", "shot_noise", None, False, (("shot_noise", 30.0),)),
        Condition("color_shift", "color_shift", None, False, (("color_shift", (0.6, 0.7)),)),
    ]
    return {c.name: c for c in specs}


SEEN_CONDITIONS: dict[str, Condition] = _build_seen()
UNSEEN_CONDITIONS: dict[str, Condition] = _build_unseen()
ALL_EVAL_CONDITIONS: dict[str, Condition] = {**SEEN_CONDITIONS, **UNSEEN_CONDITIONS}

# Val-S corrupted: 4 families at severity 2 (the middle level of the seen grid).
VAL_CORRUPTED_CONDITIONS: tuple[str, ...] = ("jpeg_40", "blur_1", "noise_8", "down_0.5")

assert len(SEEN_CONDITIONS) == 15 and len(UNSEEN_CONDITIONS) == 4
assert all(c in SEEN_CONDITIONS for c in VAL_CORRUPTED_CONDITIONS)


def _apply_op(image: np.ndarray, op: str, param: Any, rng: np.random.Generator) -> np.ndarray:
    if op == "blur":
        return apply_blur(image, param)
    if op == "noise":
        return apply_noise(image, param, rng)
    if op == "resample":
        return apply_resample(image, param)
    if op == "jpeg":
        return apply_jpeg(image, param)
    if op == "webp":
        return apply_webp(image, param)
    if op == "motion_blur":
        return apply_motion_blur(image, param)
    if op == "shot_noise":
        return apply_shot_noise(image, param, rng)
    if op == "color_shift":
        gamma, contrast = param
        return apply_color_shift(image, gamma, contrast)
    raise ValueError(f"unknown operation {op!r}")


def condition_seed(image_hash: str, condition: str) -> int:
    """Deterministic 64-bit seed from (image pixel hash, condition name)."""
    digest = hashlib.sha256(f"{image_hash}|{condition}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def apply_condition(name: str, image_uint8_HWC: np.ndarray, seed: int) -> np.ndarray:
    """Apply the named evaluation condition deterministically.

    ``name`` may be any key of ``ALL_EVAL_CONDITIONS`` or ``"clean"``. Identical
    (image, name, seed) always produces identical bytes.
    """
    _check_image(image_uint8_HWC)
    if name == "clean":
        return image_uint8_HWC.copy()
    try:
        cond = ALL_EVAL_CONDITIONS[name]
    except KeyError:
        raise ValueError(
            f"unknown condition {name!r}; valid: clean, {', '.join(ALL_EVAL_CONDITIONS)}"
        ) from None
    rng = np.random.default_rng(int(seed))
    out = image_uint8_HWC
    for op, param in cond.ops:
        out = _apply_op(out, op, param, rng)
    return out.copy() if out is image_uint8_HWC else out


# --------------------------------------------------------------------------- #
# Training sampler (label-free)
# --------------------------------------------------------------------------- #

def _sample_param(op: str, rng: np.random.Generator) -> float | int:
    if op == "jpeg":
        return int(round(rng.uniform(*JPEG_Q_RANGE)))
    if op == "blur":
        return float(rng.uniform(*BLUR_RADIUS_RANGE))
    if op == "noise":
        return float(rng.uniform(*NOISE_SIGMA_RANGE))
    if op == "resample":
        return float(rng.uniform(*DOWNSAMPLE_RANGE))
    raise ValueError(f"op {op!r} is not a training operation")


def training_corruption_sampler(
    image_uint8: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, tuple[tuple[str, float | int], ...]]:
    """Randomly corrupt a training image. Takes NO label by design.

    Returns ``(corrupted_image, applied_ops)`` where ``applied_ops`` is the tuple of
    ``(op, param)`` pairs in the order applied (empty for a clean sample).
    """
    _check_image(image_uint8)
    u = float(rng.random())
    if u < P_CLEAN:
        chosen: set[str] = set()
    elif u < P_CLEAN + P_ONE_OP:
        chosen = {OP_ORDER[int(rng.integers(len(OP_ORDER)))]}
    else:
        k = int(rng.integers(2, len(OP_ORDER) + 1))  # 2, 3 or 4
        idx = rng.choice(len(OP_ORDER), size=k, replace=False)
        chosen = {OP_ORDER[int(i)] for i in idx}

    out = image_uint8
    applied: list[tuple[str, float | int]] = []
    for op in OP_ORDER:  # fixed order
        if op not in chosen:
            continue
        param = _sample_param(op, rng)
        out = _apply_op(out, op, param, rng)
        applied.append((op, param))
    if out is image_uint8:
        out = image_uint8.copy()
    return out, tuple(applied)


# Type alias for dataset code that accepts a sampler.
TrainingSampler = Callable[[np.ndarray, np.random.Generator], tuple[np.ndarray, tuple]]
