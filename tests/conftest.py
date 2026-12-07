"""Shared fixtures. Environment contract: MPLBACKEND=Agg (and PYTHONUTF8=1, checked in test_env)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def device() -> str:
    """CUDA when present (the real target); CPU only for pure-math unit tests on machines without a GPU.

    ``test_env.py`` asserts that CUDA exists, so a CPU-only machine still fails the suite.
    """
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def textured_image(seed: int, size: int = 256) -> np.ndarray:
    """Deterministic uint8 [size, size, 3] image with edges, gradients and fine texture.

    Every corruption family visibly changes it, and PSNR is strictly ordered by severity.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    base = np.stack(
        [
            0.5 + 0.4 * np.sin(2 * np.pi * (3 * xx + rng.uniform())),
            0.5 + 0.4 * np.cos(2 * np.pi * (4 * yy + rng.uniform())),
            0.5 + 0.4 * np.sin(2 * np.pi * (2 * xx + 2 * yy + rng.uniform())),
        ],
        axis=-1,
    )
    blocks = rng.uniform(0, 1, (size // 16, size // 16, 3)).astype(np.float32)
    blocks = np.kron(blocks, np.ones((16, 16, 1), dtype=np.float32))
    texture = rng.normal(0, 0.08, (size, size, 3)).astype(np.float32)
    img = 0.5 * base + 0.3 * blocks + texture + 0.1
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def images() -> list[np.ndarray]:
    return [textured_image(s) for s in (1, 2, 3)]


def write_image(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, format="PNG")  # lossless: decoded pixels == arr


def tiny_dinov3_config(**overrides):
    """A small random-init DINOv3 ViT config (12 blocks, 4 registers) for fast structural tests."""
    from transformers import DINOv3ViTConfig

    kw = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=12,
        num_attention_heads=2,
        num_register_tokens=4,
        patch_size=16,
        image_size=64,
        drop_path_rate=0.0,
        # RoPE coordinate augmentation is random in train mode; dinomac.model.load_backbone disables it
        # for the real model, so the test backbone must match.
        pos_embed_shift=None,
        pos_embed_jitter=None,
        pos_embed_rescale=None,
    )
    kw.update(overrides)
    return DINOv3ViTConfig(**kw)


def build_random_backbone(config, device: str, seed: int = 0):
    """Random-init DINOv3 backbone with SDPA attention (no download)."""
    import torch
    from transformers import DINOv3ViTModel

    torch.manual_seed(seed)
    model = DINOv3ViTModel._from_config(config, attn_implementation="sdpa")
    return model.to(device)


@pytest.fixture()
def tiny_backbone(device):
    """Fresh tiny random backbone per test (the model wrapper mutates it in place)."""
    return build_random_backbone(tiny_dinov3_config(drop_path_rate=0.1), device)
