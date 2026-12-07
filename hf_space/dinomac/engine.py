"""Training / evaluation engine for DINO-MAC Lite (Fast).

Protocol implemented here (see ``prompt.md.md`` section 4.3)
------------------------------------------------------------
* Device is **always CUDA**; :func:`require_cuda` raises ``RuntimeError`` otherwise (no
  silent CPU fallback). TF32 matmuls are enabled.
* AdamW with two parameter groups (LoRA lr 2e-4, heads lr 1e-3, weight decay 0.01 on
  both), 5 % linear warmup then cosine decay, gradient clipping at 1.0, effective batch 64
  through gradient accumulation over ``microbatch``-sized steps.
* Fixed samples-seen budget ``n_seen`` (a multiple of the effective batch): the sampler
  yields exactly ``n_seen`` ``(index, epoch)`` keys, a pure function of ``(seed, position)``,
  so a resumed run sees exactly the data it would have seen without the interruption.
* ``n_val_passes`` (default 4) validation passes, evenly spaced in optimizer steps. A pass
  scores clean Val-S plus the four severity-2 corrupted Val-S families and the checkpoint
  criterion is the **mean ROC-AUC over those five conditions**. The best checkpoint is
  written to ``best.pt``; ``last.pt`` (model + optimizer + scheduler + scaler + RNG) allows
  exact resume.
* After training: reload ``best.pt``, pick ONE threshold on the clean Val-S **real**
  images (smallest value with FPR <= 1 %) and write ``frozen.json`` (checkpoint hash,
  threshold, manifest hash, seed, config hash). :func:`evaluate` raises
  :class:`FrozenMissingError` if ``frozen.json`` is missing, so the test split cannot
  be touched earlier.

Windows / DataLoader note
-------------------------
Workers are started with ``spawn``. Anything that creates a multi-worker ``DataLoader``
(:func:`train_loop`, :func:`evaluate`, :mod:`dinomac.features`, :mod:`dinomac.probe`)
**must be called from a module guarded by** ``if __name__ == "__main__":`` (this module's
:func:`main` is such an entry point: ``python -m dinomac.engine train --config X.yaml``).
Datasets only hold paths/labels so they pickle cheaply; batches are ``uint8`` tensors
that are normalised on the GPU.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import json
import logging
import math
import os
import queue
import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch
import yaml
from torch import Tensor
from torch.utils.data import DataLoader, Sampler

from . import corruptions as C
from . import data as D
from .losses import compute_loss
from .metrics import (
    compute_binary_metrics,
    find_threshold_fpr,
    fpr_at_threshold,
    roc_auc,
    sigmoid,
    summarize_robustness,
)
from .model import DEFAULT_REPO_ID, DinoMacModel, load_backbone

log = logging.getLogger("dinomac.engine")

__all__ = [
    "DEVICE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "AmpPrecision",
    "TrainConfig",
    "TrainData",
    "StepStats",
    "set_seed",
    "require_cuda",
    "build_model",
    "create_optimizer",
    "create_scheduler",
    "collate_uint8",
    "prepare_images",
    "SeenSampler",
    "make_train_loader",
    "iter_record_batches",
    "iter_array_batches",
    "predict_logits",
    "check_materialized_order",
    "load_train_data",
    "validate",
    "train_one_step",
    "train_loop",
    "trainable_state_dict",
    "save_checkpoint",
    "load_checkpoint",
    "write_frozen",
    "load_frozen",
    "summarize_predictions",
    "evaluate",
    "train",
    "benchmark",
    "FrozenMissingError",
    "main",
]

DEVICE = "cuda"  # fixed by protocol; never falls back
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Determinism, device, precision
# --------------------------------------------------------------------------- #

def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch (CPU + CUDA). ``deterministic`` also asks cuDNN/torch
    for deterministic algorithms (slower; off by default)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def require_cuda() -> torch.device:
    """Return the CUDA device and enable TF32; raise ``RuntimeError`` without CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required (protocol forbids silent CPU fallback) but "
            "torch.cuda.is_available() is False"
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return torch.device(DEVICE)


class AmpPrecision:
    """bf16 / fp16 / fp32 autocast helper. ``GradScaler`` is active only for fp16.

    ``fp32`` runs without autocast (TF32 matmuls still apply, see :func:`require_cuda`).
    """

    MODES = ("bf16", "fp16", "fp32")

    def __init__(self, mode: str = "bf16") -> None:
        if mode not in self.MODES:
            raise ValueError(f"precision must be one of {self.MODES}, got {mode!r}")
        require_cuda()
        if mode == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but this GPU does not support it")
        self.mode = mode
        self.dtype: torch.dtype | None = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[mode]
        self.scaler = torch.amp.GradScaler("cuda", enabled=(mode == "fp16"))

    def autocast(self) -> contextlib.AbstractContextManager:
        return torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None)

    def backward(self, loss: Tensor) -> None:
        self.scaler.scale(loss).backward()  # identity scaling when disabled

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        if self.scaler.is_enabled():
            self.scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> bool:
        """Optimizer step; returns False if fp16 loss scaling skipped it (inf/NaN grads)."""
        before = self.scaler.get_scale()
        self.scaler.step(optimizer)
        self.scaler.update()
        return self.scaler.get_scale() >= before

    def state_dict(self) -> dict:
        return {"mode": self.mode, "scaler": self.scaler.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if state.get("mode") != self.mode:
            raise ValueError(f"checkpoint precision {state.get('mode')!r} != {self.mode!r}")
        self.scaler.load_state_dict(state["scaler"])


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

def _resolve(path: str | os.PathLike | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else D.PROJECT_ROOT / p


# Fields that do not change the learned model; excluded from ``config_hash``.
_HASH_EXCLUDE = frozenset({
    "name", "output_dir", "data_dir", "cache_dir", "num_workers", "eval_num_workers",
    "prefetch_factor", "resume", "checkpoint_every_steps", "log_every",
})


@dataclass
class TrainConfig:
    """Tier-1 training configuration (loadable from yaml; unknown keys are an error)."""

    name: str = "run"
    seed: int = 42
    # model
    repo_id: str = DEFAULT_REPO_ID
    head_type: str = "mac"  # "mac" (F2) | "cls" (F1 baseline)
    use_aux: bool = True  # 3 auxiliary heads on the previous three blocks (mac only)
    n_aux_heads: int = 3
    use_supcon: bool = True  # SupCon term (mac only; the cls baseline is BCE-only)
    supcon_temperature: float = 0.1
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_start_block: int = 6
    drop_path: float = 0.1
    head_dropout: float = 0.2
    # optimisation
    n_seen: int = 64_000
    effective_batch: int = 64
    microbatch: int = 16
    lr_lora: float = 2e-4
    lr_heads: float = 1e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    n_val_passes: int = 4
    precision: str = "bf16"
    fpr_target: float = 0.01
    image_size: int = D.CROP_SIZE
    # loading
    num_workers: int = 4
    prefetch_factor: int = 4
    eval_batch_size: int = 64
    eval_num_workers: int = 4
    # io
    data_dir: str = str(D.DATA_DIR)
    cache_dir: str | None = None
    manifest_file: str = "manifest_dedup.csv"
    subsets_file: str = "subsets.json"
    output_dir: str = "runs/run"
    resume: bool = True
    checkpoint_every_steps: int = 250
    log_every: int = 1

    def __post_init__(self) -> None:
        if self.head_type not in ("mac", "cls"):
            raise ValueError(f"head_type must be 'mac' or 'cls', got {self.head_type!r}")
        if self.precision not in AmpPrecision.MODES:
            raise ValueError(f"precision must be one of {AmpPrecision.MODES}")
        if self.microbatch < 1 or self.effective_batch % self.microbatch:
            raise ValueError("effective_batch must be a positive multiple of microbatch")
        if self.n_seen < self.effective_batch or self.n_seen % self.effective_batch:
            raise ValueError(f"n_seen={self.n_seen} must be a positive multiple of effective_batch={self.effective_batch}")
        if self.use_supcon and self.head_type == "mac" and self.microbatch < 3:
            raise ValueError("SupCon needs microbatch >= 3")
        if self.n_val_passes < 1:
            raise ValueError("n_val_passes must be >= 1")
        if not 0 <= self.warmup_frac < 1:
            raise ValueError("warmup_frac must be in [0, 1)")
        if self.log_every < 1 or self.checkpoint_every_steps < 1:
            raise ValueError("log_every and checkpoint_every_steps must be >= 1")

    # -- derived ---------------------------------------------------------------
    @property
    def accumulation_steps(self) -> int:
        return self.effective_batch // self.microbatch

    @property
    def total_steps(self) -> int:
        return self.n_seen // self.effective_batch

    @property
    def n_aux(self) -> int:
        return self.n_aux_heads if (self.head_type == "mac" and self.use_aux) else 0

    @property
    def run_dir(self) -> Path:
        return _resolve(self.output_dir)

    def val_steps(self) -> list[int]:
        total = self.total_steps
        steps = {min(total, max(1, round(total * k / self.n_val_passes))) for k in range(1, self.n_val_passes + 1)}
        return sorted(steps)

    # -- io --------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any], **overrides: Any) -> "TrainConfig":
        merged = {**d, **overrides}
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(merged) - known)
        if unknown:
            raise ValueError(f"unknown config key(s): {unknown}")
        return cls(**merged)

    @classmethod
    def from_yaml(cls, path: str | os.PathLike, **overrides: Any) -> "TrainConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: top level must be a mapping")
        return cls.from_dict(raw, **overrides)

    def to_yaml(self, path: str | os.PathLike) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
        return path

    def config_hash(self) -> str:
        payload = {k: v for k, v in self.to_dict().items() if k not in _HASH_EXCLUDE}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Model / optimiser / scheduler
# --------------------------------------------------------------------------- #

def build_model(cfg: TrainConfig, device: str | torch.device | None = None) -> DinoMacModel:
    """Backbone (fp32) + LoRA + heads on CUDA, in the configuration described by ``cfg``."""
    device = device or require_cuda()
    # Space checkpoints are DINOv3 LoRA. A DINOv2 fallback loads, then best.pt mismatches.
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    backbone = load_backbone(
        cfg.repo_id,
        "cpu",
        drop_path_rate=cfg.drop_path,
        allow_fallback=False,
        token=token,
    ).float()
    model = DinoMacModel(
        backbone,
        head_type=cfg.head_type,
        n_aux_heads=cfg.n_aux,
        lora_start_block=cfg.lora_start_block,
        lora_rank=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        head_dropout=cfg.head_dropout,
    )
    model.repo_id = backbone.dinomac_repo_id
    model.to(device)
    bad = [n for n, p in model.named_parameters() if p.dtype != torch.float32]
    if bad:
        raise RuntimeError(f"model must be fp32 (autocast handles reduced precision); got {bad[:3]}")
    return model


def create_optimizer(model: DinoMacModel, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW, group 0 = LoRA (``lr_lora``), group 1 = heads (``lr_heads``), shared decay."""
    lora = [p for p in model.lora_parameters() if p.requires_grad]
    heads = [p for p in model.heads_parameters() if p.requires_grad]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if {id(p) for p in lora + heads} != trainable or len(lora) + len(heads) != len(trainable):
        raise RuntimeError("trainable parameters are not exactly LoRA + heads")
    groups = [
        {"params": lora, "lr": cfg.lr_lora, "weight_decay": cfg.weight_decay, "name": "lora"},
        {"params": heads, "lr": cfg.lr_heads, "weight_decay": cfg.weight_decay, "name": "heads"},
    ]
    fused = all(p.is_cuda for p in lora + heads)
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, fused=fused)


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup over ``round(warmup_frac * total)`` steps, then cosine to ``min_lr_ratio``.

    The multiplier at 0-based optimizer step ``s`` is used for step ``s`` itself.
    """
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    warm = max(1, round(warmup_frac * total_steps)) if warmup_frac > 0 else 0

    def factor(s: int) -> float:
        if warm and s < warm:
            return (s + 1) / warm
        progress = min(1.0, (s - warm) / max(1, total_steps - warm))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# --------------------------------------------------------------------------- #
# Data plumbing
# --------------------------------------------------------------------------- #

def collate_uint8(batch: Sequence[tuple[np.ndarray, int]]) -> tuple[Tensor, Tensor]:
    """``[(uint8 HxWx3, label)] -> (uint8 [B,H,W,3], int64 [B])`` (module-level: picklable)."""
    imgs = torch.from_numpy(np.stack([b[0] for b in batch]))
    labels = torch.tensor([b[1] for b in batch], dtype=torch.int64)
    return imgs, labels


_NORM_CACHE: dict[str, tuple[Tensor, Tensor]] = {}


def prepare_images(x: Tensor, device: str | torch.device = DEVICE) -> Tensor:
    """uint8 ``[B,H,W,3]`` (CPU, ideally pinned) -> normalised float32 ``[B,3,H,W]`` on GPU."""
    dev = torch.device(device)
    key = str(dev)
    if key not in _NORM_CACHE:
        _NORM_CACHE[key] = (
            torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1),
            torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1),
        )
    mean, std = _NORM_CACHE[key]
    x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - mean) / std


class SeenSampler(Sampler):
    """Yields exactly ``n_seen - start`` ``(index, epoch)`` keys.

    Epoch ``e`` is a permutation drawn from ``default_rng([seed, 7919, e])``; positions
    ``[start, n_seen)`` of the concatenated epochs are produced, so resuming at
    ``start = samples_seen`` continues the identical sequence. Keys are consumed by
    :class:`dinomac.data.ImageDataset`, which seeds its augmentation with
    ``(seed, epoch, index)``.
    """

    def __init__(self, n_items: int, n_seen: int, seed: int, start: int = 0) -> None:
        if not 0 <= start <= n_seen:
            raise ValueError("start must be in [0, n_seen]")
        self.n_items, self.n_seen, self.seed, self.start = int(n_items), int(n_seen), int(seed), int(start)

    def __len__(self) -> int:
        return self.n_seen - self.start

    def __iter__(self) -> Iterator[tuple[int, int]]:
        pos = self.start
        while pos < self.n_seen:
            epoch, off = divmod(pos, self.n_items)
            perm = np.random.default_rng([self.seed, 7919, epoch]).permutation(self.n_items)
            stop = min(self.n_items, off + (self.n_seen - pos))
            for i in range(off, stop):
                yield int(perm[i]), epoch
            pos += stop - off


def make_train_loader(
    records: Sequence[D.ImageRecord], cfg: TrainConfig, start: int = 0
) -> DataLoader:
    """Training loader: random crop + hflip(p=0.5) + label-free training corruption.

    Persistent workers, pinned memory, ``prefetch_factor`` batches per worker. Must be
    iterated from under a ``__main__`` guard when ``num_workers > 0`` (spawn).
    """
    ds = D.ImageDataset.from_records(
        records, train=True, size=cfg.image_size,
        corruption=C.training_corruption_sampler, hflip=True, seed=cfg.seed,
    )
    sampler = SeenSampler(len(ds), cfg.n_seen, cfg.seed, start)
    nw = cfg.num_workers
    return DataLoader(
        ds, batch_size=cfg.microbatch, sampler=sampler, drop_last=True,
        num_workers=nw, collate_fn=collate_uint8, pin_memory=True,
        persistent_workers=nw > 0, prefetch_factor=cfg.prefetch_factor if nw > 0 else None,
    )


def _prefetch(it: Iterable, depth: int = 3) -> Iterator:
    """Run ``it`` in a background thread, keeping up to ``depth`` items ready."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    sentinel = object()

    def work() -> None:
        try:
            for item in it:
                q.put(item)
            q.put(sentinel)
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer thread
            q.put(exc)

    t = threading.Thread(target=work, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        if isinstance(item, BaseException):
            raise item
        yield item
    t.join()


def iter_record_batches(
    records: Sequence[D.ImageRecord], batch_size: int, num_workers: int = 0, size: int = D.CROP_SIZE
) -> Iterator[tuple[Tensor, Tensor]]:
    """Center-crop eval batches decoded from files (order preserved)."""
    ds = D.ImageDataset.from_records(records, train=False, size=size)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=collate_uint8, pin_memory=True, persistent_workers=False,
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return iter(loader)


def iter_array_batches(
    arr: np.ndarray, labels: np.ndarray, batch_size: int
) -> Iterator[tuple[Tensor, Tensor]]:
    """Batches from a (memory-mapped) uint8 ``[N,H,W,3]`` array, read ahead in a thread."""
    if len(arr) != len(labels):
        raise ValueError("array and labels differ in length")

    def gen() -> Iterator[tuple[Tensor, Tensor]]:
        for s in range(0, len(arr), batch_size):
            # memmap slices are read-only; copy so pin_memory does not warn or alias the file
            x = torch.from_numpy(np.array(arr[s : s + batch_size], dtype=np.uint8, copy=True)).pin_memory()
            yield x, torch.from_numpy(np.asarray(labels[s : s + batch_size], dtype=np.int64))

    return _prefetch(gen())


@torch.inference_mode()
def predict_logits(
    model: DinoMacModel,
    batches: Iterable[tuple[Tensor, Tensor]],
    amp: AmpPrecision,
    device: str | torch.device = DEVICE,
) -> tuple[np.ndarray, np.ndarray]:
    """Final-head logits (float32) and labels for ``batches``; model is left in its prior mode."""
    was_training = model.training
    model.eval()
    logits, labels = [], []
    try:
        for x, y in batches:
            with amp.autocast():
                out = model(prepare_images(x, device), return_aux=False)
            logits.append(out["logits_final"].float().cpu())
            labels.append(y.cpu())
    finally:
        model.train(was_training)
    if not logits:
        raise ValueError("no batches to predict on")
    lg = torch.cat(logits).numpy()
    if not np.isfinite(lg).all():
        raise FloatingPointError("non-finite logits during prediction")
    return lg, torch.cat(labels).numpy()


def _materialized_meta(set_name: str, cache_dir: str | os.PathLike | None) -> dict:
    path = D.materialized_dir(cache_dir) / f"{set_name}__meta.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_materialized_order(
    set_name: str, records: Sequence[D.ImageRecord], cache_dir: str | os.PathLike | None = None
) -> np.ndarray:
    """Verify a materialized set was rendered for exactly ``records`` (same order); return labels."""
    meta = _materialized_meta(set_name, cache_dir)
    if meta["rel_paths"] != [r.rel_path for r in records] or meta["hashes"] != [r.hash for r in records]:
        raise RuntimeError(
            f"materialized set {set_name!r} does not match the subset records (different manifest/order); "
            "re-run materialization"
        )
    return np.asarray(meta["labels"], dtype=np.int64)


@dataclass
class TrainData:
    """Everything the training loop reads."""

    train_records: Sequence[D.ImageRecord]
    val_clean_records: Sequence[D.ImageRecord]
    val_corrupted: dict[str, tuple[np.ndarray, np.ndarray]]  # condition -> (uint8 [N,H,W,3], labels)
    manifest_hash: str


def _load_manifest_and_subsets(cfg: TrainConfig) -> tuple[list[D.ImageRecord], dict[str, list[D.ImageRecord]], str]:
    data_dir = _resolve(cfg.data_dir)
    records = D.load_manifest(data_dir / cfg.manifest_file)
    subsets = D.load_subsets(data_dir / cfg.subsets_file, records, check_hash=True)
    return D.canonical_order(records), subsets, D.manifest_hash(records)


def load_train_data(cfg: TrainConfig) -> TrainData:
    """Pool (train), clean Val-S and the materialized Val-S corrupted arrays (severity 2)."""
    _, subsets, mhash = _load_manifest_and_subsets(cfg)
    cache = _resolve(cfg.cache_dir)
    val_c: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    vc_records = subsets["val_s_corrupted"]
    labels = check_materialized_order("val_s_corrupted", vc_records, cache)
    for cond in C.VAL_CORRUPTED_CONDITIONS:
        val_c[cond] = (D.load_eval_array("val_s_corrupted", cond, cache), labels)
    return TrainData(subsets["pool"], subsets["val_s"], val_c, mhash)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def validate(
    model: DinoMacModel, data: TrainData, cfg: TrainConfig, amp: AmpPrecision
) -> dict[str, float]:
    """ROC-AUC on clean Val-S and each corrupted family; ``mean_auc`` is the checkpoint criterion."""
    res: dict[str, float] = {}
    lg, y = predict_logits(
        model,
        iter_record_batches(data.val_clean_records, cfg.eval_batch_size, cfg.eval_num_workers, cfg.image_size),
        amp,
    )
    res["clean"] = roc_auc(y, lg)
    for cond, (arr, labels) in data.val_corrupted.items():
        lg, y = predict_logits(model, iter_array_batches(arr, labels, cfg.eval_batch_size), amp)
        res[cond] = roc_auc(y, lg)
    vals = list(res.values())
    if not np.isfinite(vals).all():
        raise FloatingPointError(f"non-finite validation AUC: {res}")
    res["mean_auc"] = float(np.mean(vals))
    return res


# --------------------------------------------------------------------------- #
# One optimisation step
# --------------------------------------------------------------------------- #

@dataclass
class StepStats:
    loss: float
    loss_final: float
    loss_aux: list[float]
    bce_final: float
    supcon_final: float
    grad_norm: float
    lrs: list[float]
    stepped: bool
    samples: int


def train_one_step(
    model: DinoMacModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    amp: AmpPrecision,
    microbatches: Iterable[tuple[Tensor, Tensor]],
    cfg: TrainConfig,
    device: str | torch.device = DEVICE,
) -> StepStats:
    """One optimizer step over ``cfg.accumulation_steps`` microbatches.

    Each microbatch loss is divided by the number of microbatches so the accumulated
    gradient equals that of the effective batch (SupCon stays per microbatch by design).
    Raises ``FloatingPointError`` on a non-finite loss *before* the weights are touched.
    """
    mbs = list(microbatches)
    accum = len(mbs)
    if accum != cfg.accumulation_steps:
        raise ValueError(f"expected {cfg.accumulation_steps} microbatches, got {accum}")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    n_aux = cfg.n_aux
    acc = torch.zeros(4 + n_aux, device=device)  # total, final, bce_final, supcon_final, aux...
    samples = 0
    for x, y in mbs:
        xb = prepare_images(x, device)
        yb = y.to(device, non_blocking=True)
        with amp.autocast():
            out = model(xb)
        losses = compute_loss(
            out, yb, use_supcon=cfg.use_supcon, use_aux=cfg.use_aux,
            temperature=cfg.supcon_temperature,
        )
        amp.backward(losses["total"] / accum)
        parts = [losses["total"], losses["loss_final"], losses["bce_final"], losses["supcon_final"], *losses["loss_aux"]]
        if len(parts) != acc.numel():
            raise RuntimeError(f"expected {n_aux} auxiliary losses, got {len(losses['loss_aux'])}")
        acc += torch.stack([p.detach().float() for p in parts]) / accum
        samples += int(yb.shape[0])
    vals = acc.tolist()  # single host sync per step
    if not all(math.isfinite(v) for v in vals):
        raise FloatingPointError(f"non-finite loss: {vals}")

    amp.unscale_(optimizer)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
    if not math.isfinite(grad_norm) and amp.mode != "fp16":
        raise FloatingPointError("non-finite gradient norm")
    lrs = [float(g["lr"]) for g in optimizer.param_groups]
    stepped = amp.step(optimizer)
    if scheduler is not None:
        scheduler.step()
    return StepStats(vals[0], vals[1], vals[4:], vals[2], vals[3], grad_norm, lrs, stepped, samples)


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #

def trainable_state_dict(model: torch.nn.Module) -> dict[str, Tensor]:
    """State of the trainable tensors only (LoRA + heads); the frozen backbone is reloaded from the Hub."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def _set_rng_state(s: dict[str, Any]) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"].cpu())
    torch.cuda.set_rng_state(s["cuda"].cpu())


def _atomic_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    path: str | os.PathLike,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    amp: AmpPrecision | None = None,
    extra: dict[str, Any] | None = None,
    save_rng: bool = True,
) -> Path:
    """Atomically write trainable weights (+ optimizer/scheduler/scaler/RNG when given)."""
    payload: dict[str, Any] = {"format": 1, "model": trainable_state_dict(model), "extra": extra or {}}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if amp is not None:
        payload["amp"] = amp.state_dict()
    if save_rng:
        payload["rng"] = _rng_state()
    path = Path(path)
    _atomic_save(payload, path)
    return path


def load_checkpoint(
    path: str | os.PathLike,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    amp: AmpPrecision | None = None,
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint written by :func:`save_checkpoint`; returns its ``extra`` dict.

    The file is produced by this code base, hence ``weights_only=False`` (it stores RNG
    state tuples). Raises if the trainable-parameter names do not match the model.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    got = set(payload["model"])
    if expected != got:
        raise RuntimeError(
            f"checkpoint/model mismatch: missing={sorted(expected - got)[:3]} unexpected={sorted(got - expected)[:3]}"
        )
    result = model.load_state_dict(payload["model"], strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected keys: {result.unexpected_keys[:3]}")
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if amp is not None and "amp" in payload:
        amp.load_state_dict(payload["amp"])
    if restore_rng:
        _set_rng_state(payload["rng"])
    return payload["extra"]


# --------------------------------------------------------------------------- #
# History logging
# --------------------------------------------------------------------------- #

class HistoryLogger:
    """Append-only ``history.csv`` with a fixed header (one row per logged step)."""

    def __init__(self, path: Path, columns: list[str]) -> None:
        self.path, self.columns = path, columns
        if not path.exists():
            with open(path, "w", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow(columns)
        else:
            with open(path, "r", encoding="utf-8", newline="") as f:
                header = next(csv.reader(f), None)
            if header != columns:
                raise RuntimeError(f"{path} has a different header than this run: {header} vs {columns}")

    def truncate_after(self, step: int) -> None:
        """Drop rows with ``step > step`` (used when resuming from an older checkpoint)."""
        with open(self.path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        keep = [r for r in rows if int(r["step"]) <= step]
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.columns, lineterminator="\n")
            w.writeheader()
            w.writerows(keep)
        os.replace(tmp, self.path)

    def write(self, row: dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=self.columns, restval="", extrasaction="raise", lineterminator="\n").writerow(row)


def _history_columns(cfg: TrainConfig) -> list[str]:
    cols = ["step", "samples_seen", "elapsed_s", "imgs_per_s", "loss", "loss_final", "bce_final", "supcon_final"]
    cols += [f"loss_aux_{i + 1}" for i in range(cfg.n_aux)]
    cols += ["lr_lora", "lr_heads", "grad_norm", "stepped", "val_mean_auc", "val_auc_clean"]
    cols += [f"val_auc_{c}" for c in C.VAL_CORRUPTED_CONDITIONS]
    return cols


# --------------------------------------------------------------------------- #
# Freezing and the evaluation gate
# --------------------------------------------------------------------------- #

def _json_write(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _read_config(path: Path) -> TrainConfig:
    """Read a ``config.json`` written by :func:`train_loop` (it carries an extra ``config_hash``)."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw.pop("config_hash", None)
    return TrainConfig.from_dict(raw)


def write_frozen(
    run_dir: str | os.PathLike,
    *,
    checkpoint_path: str | os.PathLike,
    threshold: float,
    manifest_hash: str,
    seed: int,
    config_hash: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``frozen.json`` (immutable: refuses to overwrite)."""
    run_dir = Path(run_dir)
    path = run_dir / "frozen.json"
    if path.exists():
        raise RuntimeError(f"{path} already exists; frozen runs are immutable")
    payload = {
        "checkpoint": Path(checkpoint_path).name,
        "checkpoint_hash": D.file_sha256(checkpoint_path),
        "threshold": float(threshold),
        "threshold_space": "probability (sigmoid of the final-head logit)",
        "manifest_hash": manifest_hash,
        "seed": int(seed),
        "config_hash": config_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **(extra or {}),
    }
    _json_write(payload, path)
    return payload


class FrozenMissingError(RuntimeError):
    """``frozen.json`` is absent, so test data must not be opened."""


def load_frozen(run_dir: str | os.PathLike) -> dict[str, Any]:
    """Read ``frozen.json``; :class:`FrozenMissingError` if it does not exist (the evaluation gate)."""
    path = Path(run_dir) / "frozen.json"
    if not path.is_file():
        raise FrozenMissingError(
            f"{path} not found: refusing to evaluate. Test data may only be used after the "
            "checkpoint and threshold were frozen on validation data."
        )
    with open(path, "r", encoding="utf-8") as f:
        frozen = json.load(f)
    missing = {"checkpoint_hash", "threshold", "manifest_hash", "seed", "config_hash"} - set(frozen)
    if missing:
        raise RuntimeError(f"{path} is incomplete, missing {sorted(missing)}")
    return frozen


def _freeze_after_training(
    cfg: TrainConfig, model: DinoMacModel, data: TrainData, amp: AmpPrecision, run_dir: Path, best: dict[str, Any]
) -> dict[str, Any]:
    ckpt = run_dir / "best.pt"
    load_checkpoint(ckpt, model)
    lg, y = predict_logits(
        model,
        iter_record_batches(data.val_clean_records, cfg.eval_batch_size, cfg.eval_num_workers, cfg.image_size),
        amp,
    )
    prob = sigmoid(lg)
    thr = find_threshold_fpr(y, prob, cfg.fpr_target)
    val_fpr = fpr_at_threshold(y, prob, thr)
    np.savez_compressed(run_dir / "val_clean_scores.npz", logits=lg, labels=y.astype(np.int8))
    return write_frozen(
        run_dir, checkpoint_path=ckpt, threshold=thr, manifest_hash=data.manifest_hash,
        seed=cfg.seed, config_hash=cfg.config_hash(),
        extra={
            "val_fpr_at_threshold": val_fpr,
            "val_n_real": int((y == 0).sum()),
            "fpr_target": cfg.fpr_target,
            "best_step": best["step"],
            "best_val_mean_auc": best["mean_auc"],
            "clean_val_auc_best_checkpoint": roc_auc(y, lg),
            "precision": cfg.precision,
            "repo_id": getattr(model, "repo_id", cfg.repo_id),
        },
    )


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #

def train_loop(
    cfg: TrainConfig,
    *,
    model: DinoMacModel | None = None,
    data: TrainData | None = None,
    stop_after_step: int | None = None,
) -> dict[str, Any]:
    """Run (or resume) a Tier-1 training run in ``cfg.output_dir``.

    ``model`` / ``data`` may be injected (tests); by default they are built from ``cfg``.
    ``stop_after_step`` is a test/debug hook: save ``last.pt`` after that step and return
    without freezing. Call from under ``if __name__ == "__main__":`` (spawned workers).
    """
    device = require_cuda()
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "frozen.json").exists():
        raise RuntimeError(f"{run_dir} is already frozen; runs are immutable")
    set_seed(cfg.seed)

    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        old = _read_config(cfg_path)
        if old.config_hash() != cfg.config_hash():
            raise RuntimeError(f"{cfg_path} belongs to a different configuration (hash mismatch)")
    _json_write({**cfg.to_dict(), "config_hash": cfg.config_hash()}, cfg_path)

    data = data or load_train_data(cfg)
    model = model or build_model(cfg, device)
    model.to(device)
    amp = AmpPrecision(cfg.precision)
    optimizer = create_optimizer(model, cfg)
    scheduler = create_scheduler(optimizer, cfg.total_steps, cfg.warmup_frac)
    total, val_steps, accum = cfg.total_steps, set(cfg.val_steps()), cfg.accumulation_steps

    state = {"step": 0, "samples_seen": 0, "elapsed_s": 0.0, "best": {"mean_auc": -math.inf, "step": None}}
    history = HistoryLogger(run_dir / "history.csv", _history_columns(cfg))
    last = run_dir / "last.pt"
    resumed_rng = None
    if cfg.resume and last.exists():
        extra = load_checkpoint(last, model, optimizer, scheduler, amp)
        if extra["config_hash"] != cfg.config_hash():
            raise RuntimeError("last.pt was written with a different configuration")
        state.update({k: extra[k] for k in ("step", "samples_seen", "elapsed_s", "best")})
        resumed_rng = torch.load(last, map_location="cpu", weights_only=False)["rng"]
        history.truncate_after(state["step"])
        log.info("resumed from step %d (%d samples seen)", state["step"], state["samples_seen"])
    elif last.exists():
        raise RuntimeError(f"{last} exists but cfg.resume is False; refusing to overwrite a run")

    def save_last() -> None:
        save_checkpoint(
            last, model, optimizer, scheduler, amp,
            extra={"config_hash": cfg.config_hash(), "manifest_hash": data.manifest_hash, **{
                k: state[k] for k in ("step", "samples_seen", "elapsed_s", "best")}},
        )

    summary: dict[str, Any] = {"completed": False}
    if state["step"] < total:
        loader = make_train_loader(data.train_records, cfg, start=state["samples_seen"])
        it = iter(loader)
        if resumed_rng is not None:  # restore after the loader consumed torch's CPU RNG
            _set_rng_state(resumed_rng)
        t_mark = time.perf_counter()
        for step in range(state["step"] + 1, total + 1):
            stats = train_one_step(model, optimizer, scheduler, amp, [next(it) for _ in range(accum)], cfg, device)
            now = time.perf_counter()
            dt = now - t_mark
            state["step"], state["samples_seen"] = step, state["samples_seen"] + stats.samples
            state["elapsed_s"] += dt

            row: dict[str, Any] = {
                "step": step, "samples_seen": state["samples_seen"], "elapsed_s": round(state["elapsed_s"], 3),
                "imgs_per_s": round(stats.samples / dt, 3), "loss": stats.loss, "loss_final": stats.loss_final,
                "bce_final": stats.bce_final, "supcon_final": stats.supcon_final,
                "lr_lora": stats.lrs[0], "lr_heads": stats.lrs[1], "grad_norm": stats.grad_norm,
                "stepped": int(stats.stepped),
            }
            row.update({f"loss_aux_{i + 1}": v for i, v in enumerate(stats.loss_aux)})

            if step in val_steps:
                val = validate(model, data, cfg, amp)
                row["val_mean_auc"] = val["mean_auc"]
                row["val_auc_clean"] = val["clean"]
                row.update({f"val_auc_{c}": val[c] for c in C.VAL_CORRUPTED_CONDITIONS})
                if val["mean_auc"] > state["best"]["mean_auc"]:
                    state["best"] = {"mean_auc": val["mean_auc"], "step": step, "val": val}
                    save_checkpoint(
                        run_dir / "best.pt", model,
                        extra={"step": step, "val": val, "config_hash": cfg.config_hash(),
                               "manifest_hash": data.manifest_hash},
                        save_rng=False,
                    )
                log.info("step %d/%d val %s", step, total, {k: round(v, 4) for k, v in val.items()})
            if step % cfg.log_every == 0 or step in val_steps or step == total:
                history.write(row)

            if step in val_steps or step % cfg.checkpoint_every_steps == 0 or step == total or step == stop_after_step:
                save_last()
            if stop_after_step is not None and step == stop_after_step:
                summary["stopped_at"] = step
                return summary
            t_mark = time.perf_counter()  # exclude validation/checkpoint time from step timing

    if state["best"]["step"] is None:
        raise RuntimeError("training finished without any validation pass; cannot freeze")
    frozen = _freeze_after_training(cfg, model, data, amp, run_dir, state["best"])
    summary.update(completed=True, frozen=frozen, steps=state["step"], samples_seen=state["samples_seen"],
                   train_time_s=state["elapsed_s"], best_step=state["best"]["step"],
                   best_val_mean_auc=state["best"]["mean_auc"])
    _json_write(summary, run_dir / "train_summary.json")
    return summary


# --------------------------------------------------------------------------- #
# Final evaluation (test data) - gated on frozen.json
# --------------------------------------------------------------------------- #

def summarize_predictions(
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    threshold: float,
    *,
    seen: Sequence[str] = tuple(C.SEEN_CONDITIONS),
    unseen: Sequence[str] = tuple(C.UNSEEN_CONDITIONS),
) -> dict[str, Any]:
    """``{condition: (labels, logits)} -> {"conditions": {...metrics...}, "summary": {...}}``.

    Metrics use ``sigmoid(logit)`` against the frozen probability threshold. ``summary`` is
    produced only if every seen/unseen condition and ``clean`` are present.
    """
    per: dict[str, Any] = {}
    for cond, (y, lg) in preds.items():
        per[cond] = compute_binary_metrics(y, sigmoid(lg), threshold)
    out: dict[str, Any] = {"conditions": per, "threshold": float(threshold)}
    needed = ["clean", *seen, *unseen]
    if all(c in per for c in needed):
        out["summary"] = summarize_robustness({c: per[c]["roc_auc"] for c in per}, list(seen), list(unseen))
        out["summary"]["clean_fpr_at_frozen_threshold"] = per["clean"]["fpr"]
        out["summary"]["clean_recall_at_frozen_threshold"] = per["clean"]["recall"]
    return out


# --------------------------------------------------------------------------- #
# CLI entry points (project yaml -> TrainConfig / eval / benchmark)
# --------------------------------------------------------------------------- #

_BENCH_WARMUP = 50
_BENCH_ITERS = 200
_TIER1_MODELS = ("f1_cls", "f2_mac")
_HEAD_MODELS = ("m0", "e1")


def _json_safe(obj: Any) -> Any:
    """Drop tensors and turn numpy / paths into JSON values."""
    if isinstance(obj, torch.Tensor):
        return None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items() if not isinstance(v, torch.Tensor)}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj if not isinstance(v, torch.Tensor)]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _project_paths():
    from .config import experiment_dir, resolve_path

    return experiment_dir, resolve_path


def _train_config_from_project(cfg: dict, *, resume: bool = False, smoke: bool = False) -> TrainConfig:
    """Map a nested project config (``configs/base.yaml`` shape) onto :class:`TrainConfig`.

    ``train.lr_head`` is the yaml name of :attr:`TrainConfig.lr_heads`. ``train.samples_seen``
    is ``n_seen`` and ``train.n_validations`` is ``n_val_passes``. A smoke run writes
    ``runs/<exp>_smoke`` and never the real ``runs/<exp>`` directory.
    """
    from .config import resolve_path

    model, lora, loss = cfg["model"], cfg["model"]["lora"], cfg["loss"]
    train, ev = cfg["train"], cfg.get("eval") or {}
    exp = str(cfg["exp"])
    runs = resolve_path(cfg, "runs_dir")
    effective = int(train["effective_batch"])
    if smoke:
        out = runs / f"{exp}_smoke"
        real = (runs / exp).resolve()
        if out.resolve() == real:
            raise RuntimeError(f"smoke output {out} would overwrite the real run {real}")
        n_seen = int(math.ceil(8000 / effective) * effective)
        n_val, ckpt_every = 2, 25
    else:
        out = runs / exp
        if train.get("samples_seen") is None:
            raise ValueError(
                "train.samples_seen is unset; run `python -m dinomac probe` so "
                "configs/generated/fast.yaml can fill it"
            )
        n_seen = int(train["samples_seen"])
        n_val = int(train["n_validations"])
        ckpt_every = int(train.get("checkpoint_every_steps") or 250)
    for key in ("microbatch", "precision", "num_workers"):
        if train.get(key) is None:
            raise ValueError(
                f"train.{key} is unset; run `python -m dinomac probe` so "
                "configs/generated/fast.yaml can fill it"
            )
    workers = int(train["num_workers"])
    cache = cfg.get("cache_dir")
    return TrainConfig(
        name=f"{exp}_smoke" if smoke else exp,
        seed=int(cfg.get("seed", train.get("seed", 42))),
        repo_id=str(cfg["backbone"]),
        head_type=str(model["head_type"]),
        use_aux=bool(loss["use_aux"]),
        n_aux_heads=int(model["n_aux_heads"]),
        use_supcon=bool(loss["use_supcon"]),
        supcon_temperature=float(loss.get("supcon_temperature", 0.1)),
        lora_rank=int(lora["rank"]),
        lora_alpha=float(lora["alpha"]),
        lora_start_block=int(lora["start_block"]),
        drop_path=float(model["drop_path"]),
        head_dropout=float(model["head_dropout"]),
        n_seen=n_seen,
        effective_batch=effective,
        microbatch=int(train["microbatch"]),
        lr_lora=float(train["lr_lora"]),
        lr_heads=float(train["lr_head"]),
        weight_decay=float(train["weight_decay"]),
        warmup_frac=float(train["warmup_frac"]),
        grad_clip=float(train["grad_clip"]),
        n_val_passes=n_val,
        precision=str(train["precision"]),
        fpr_target=float(ev.get("max_val_fpr", 0.01)),
        image_size=int(cfg.get("image_size", D.CROP_SIZE)),
        num_workers=workers,
        prefetch_factor=int(train.get("prefetch_factor") or 4),
        eval_batch_size=int(ev.get("batch_size", 64)),
        eval_num_workers=min(workers, 4) if workers > 0 else 0,
        data_dir=str(resolve_path(cfg, "data_dir")),
        cache_dir=None if not cache else str(resolve_path(cfg, "cache_dir")),
        output_dir=str(out),
        resume=bool(resume),
        checkpoint_every_steps=ckpt_every,
        log_every=int(train.get("log_every") or 1),
    )


def train(cfg: dict, resume: bool = False, smoke: bool = False) -> dict:
    """Train the experiment in ``cfg`` (tier-1 yaml). Smoke uses 8,000 samples in ``runs/<exp>_smoke``.

    ``resume`` is forwarded to :class:`TrainConfig` (and therefore to :func:`train_loop`).
    The returned summary is JSON-safe: tensors are dropped.
    """
    tcfg = _train_config_from_project(cfg, resume=resume, smoke=smoke)
    if smoke:
        log.info(
            "smoke train: n_seen=%d val_passes=%d checkpoint_every=%d output=%s",
            tcfg.n_seen, tcfg.n_val_passes, tcfg.checkpoint_every_steps, tcfg.output_dir,
        )
    return _json_safe(train_loop(tcfg))


def _overlay_tier_model(cfg: dict, name: str) -> dict:
    """Project config whose ``model`` / ``loss`` match ``configs/tier1/<name>.yaml``.

    Path, seed and train-budget keys stay with ``cfg`` so CLI ``--set`` overrides apply.
    When ``cfg`` itself is that experiment, its ``model`` and ``loss`` overrides are kept.
    """
    from .config import deep_merge, load_config

    if name not in _TIER1_MODELS:
        return cfg
    specific = load_config(D.PROJECT_ROOT / "configs" / "tier1" / f"{name}.yaml")
    keep = ("data_dir", "cache_dir", "runs_dir", "dataset_root", "seed", "image_size",
            "backbone", "train", "eval", "generated_config")
    merged = deep_merge(specific, {k: cfg[k] for k in keep if k in cfg})
    if cfg.get("exp") == name:
        if isinstance(cfg.get("model"), dict):
            merged["model"] = deep_merge(merged["model"], cfg["model"])
        if isinstance(cfg.get("loss"), dict):
            merged["loss"] = deep_merge(merged["loss"], cfg["loss"])
    return merged


def _train_config_for_build(cfg: dict) -> TrainConfig:
    """:class:`TrainConfig` for :func:`build_model` when the probe has not filled the budget."""
    import copy

    filled = copy.deepcopy(cfg)
    train = filled.setdefault("train", {})
    effective = int(train.get("effective_batch") or 64)
    train["effective_batch"] = effective
    micro = int(train["microbatch"]) if train.get("microbatch") else 16
    if effective % micro:
        micro = 16 if effective % 16 == 0 else effective
    train["microbatch"] = micro
    seen = train.get("samples_seen")
    if seen is None:
        train["samples_seen"] = effective * 10
    else:
        seen = int(seen)
        if seen % effective:
            seen = int(math.ceil(seen / effective) * effective)
        train["samples_seen"] = max(seen, effective)
    if train.get("precision") not in AmpPrecision.MODES:
        train["precision"] = "fp32"
    if train.get("num_workers") is None:
        train["num_workers"] = 0
    if train.get("n_validations") is None:
        train["n_validations"] = 4
    return _train_config_from_project(filled, resume=False, smoke=False)


def _config_for_checkpoint(cfg: dict, name: str, ckpt: Path) -> TrainConfig:
    """Prefer the ``config.json`` stored next to a Tier-1 checkpoint."""
    cfg_json = ckpt.parent / "config.json"
    if cfg_json.is_file():
        try:
            return _read_config(cfg_json)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            log.info("checkpoint config %s is not a TrainConfig (%s); using the project yaml", cfg_json, exc)
    return _train_config_for_build(_overlay_tier_model(cfg, name))


def _candidate_run_dirs(cfg: dict, name: str) -> list[Path]:
    experiment_dir, resolve_path = _project_paths()
    primary = experiment_dir(cfg, name)
    alt = resolve_path(cfg, "runs_dir") / name
    dirs = [primary]
    if alt.resolve() != primary.resolve():
        dirs.append(alt)
    return dirs


def _frozen_run_dir(cfg: dict, name: str) -> Path:
    """Directory whose ``frozen.json`` gates evaluation (canonical experiment dir first)."""
    dirs = _candidate_run_dirs(cfg, name)
    for d in dirs:
        if (d / "frozen.json").is_file():
            return d
    return dirs[0]


def _find_weight_files(cfg: dict, name: str) -> tuple[Path | None, Path | None]:
    best = head = None
    for d in _candidate_run_dirs(cfg, name):
        if best is None and (d / "best.pt").is_file():
            best = d / "best.pt"
        if head is None and (d / "head.pt").is_file():
            head = d / "head.pt"
    return best, head


def _chosen_precision(cfg: dict) -> str:
    """AMP precision selected by the probe, or bf16 when the GPU supports it."""
    prec = (cfg.get("train") or {}).get("precision")
    if prec in AmpPrecision.MODES:
        return str(prec)
    gen = cfg.get("generated_config")
    if gen:
        path = Path(gen)
        if not path.is_absolute():
            path = D.PROJECT_ROOT / path
        if path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            prec = (raw.get("train") or {}).get("precision")
            if prec in AmpPrecision.MODES:
                return str(prec)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "bf16"
    return "fp32"


def _nvidia_smi_once() -> dict[str, Any] | None:
    """One ``nvidia-smi`` sample, or ``None`` when the tool is missing."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    fields = ("memory.used", "utilization.gpu", "clocks.sm", "temperature.gpu", "power.draw")
    try:
        proc = subprocess.run(
            [exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    vals = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")]
    row: dict[str, Any] = {}
    for name, raw in zip(fields, vals):
        try:
            row[name.replace(".", "_")] = float(raw)
        except ValueError:
            row[name.replace(".", "_")] = None
    return row


def _bench_forwards(model: DinoMacModel, x: Tensor, precision: str, warmup: int, iters: int) -> tuple[dict[str, float], int]:
    """Timed batch-1 forwards. ``x`` is already a CUDA tensor (no H2D in the measurement)."""
    amp = AmpPrecision(precision)
    model.eval()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            with amp.autocast():
                model(x)
        torch.cuda.synchronize()
        for _ in range(iters):
            start.record()
            with amp.autocast():
                model(x)
            end.record()
            torch.cuda.synchronize()
            samples.append(float(start.elapsed_time(end)))
    peak = int(torch.cuda.max_memory_allocated())
    arr = np.asarray(samples, dtype=np.float64)
    stats = {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "p95_ms": float(np.percentile(arr, 95)),
    }
    return stats, peak


def _try_frozen_head_model(head_pt: Path) -> DinoMacModel | None:
    """Backbone + final head for an M0/E1 cache, or ``None`` when the backbone will not load.

    A frozen-head run stores only the head. Timings are recorded only when ``config.json``
    names a backbone that :func:`load_backbone` can open from the local cache. Otherwise the
    caller records ``{"status": "missing"}`` instead of inventing a latency.
    """
    meta_path = head_pt.parent / "config.json"
    repo = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
        repo = meta.get("repo_id")
    blob = torch.load(head_pt, map_location="cpu", weights_only=False)
    if repo is None:
        repo = blob.get("repo_id") if isinstance(blob, dict) else None
    if not repo or not isinstance(blob, dict) or "final_head" not in blob:
        log.info("benchmark: %s has no loadable backbone config", head_pt)
        return None
    spec = blob.get("spec") or {}
    if hasattr(spec, "mac"):
        mac, dropout = bool(spec.mac), float(spec.dropout)
    else:
        mac, dropout = bool(spec.get("mac", True)), float(spec.get("dropout", 0.2))
    try:
        backbone = load_backbone(
            str(repo), "cpu", drop_path_rate=0.0, allow_fallback=False, local_files_only=True,
        ).float()
        model = DinoMacModel(
            backbone, head_type="mac" if mac else "cls", n_aux_heads=0,
            lora_start_block=6, head_dropout=dropout,
        )
        model.final_head.load_state_dict(blob["final_head"])
    except Exception as exc:  # noqa: BLE001 - missing weights are a status, not a crash
        log.info("benchmark: backbone %s is not loadable for %s (%s)", repo, head_pt, exc)
        return None
    model.repo_id = getattr(backbone, "dinomac_repo_id", repo)
    return model.to(require_cuda()).float()


def _model_for_benchmark(cfg: dict, name: str) -> tuple[DinoMacModel | None, str | None]:
    """Load a model for latency measurement, or ``(None, None)`` when nothing honest exists."""
    best, head = _find_weight_files(cfg, name)
    if name in _TIER1_MODELS:
        if best is None:
            return None, None
        tcfg = _config_for_checkpoint(cfg, name, best)
        model = build_model(tcfg)
        load_checkpoint(best, model)
        return model, str(best)
    # m0 / e1: a full backbone checkpoint if one was actually saved, else a frozen head
    # only when its backbone loads. Never synthesize timings.
    if best is not None:
        try:
            blob = torch.load(best, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001
            log.info("benchmark: cannot read %s (%s)", best, exc)
            blob = None
        if isinstance(blob, dict) and "model" in blob:
            try:
                tcfg = _config_for_checkpoint(cfg, name, best)
                model = build_model(tcfg)
                load_checkpoint(best, model)
                return model, str(best)
            except Exception as exc:  # noqa: BLE001 - do not invent a timing for a head-only run
                log.info("benchmark: %s is not a loadable full checkpoint (%s)", best, exc)
    if head is not None:
        model = _try_frozen_head_model(head)
        if model is not None:
            return model, str(head)
    return None, None


def benchmark(cfg: dict, models: list[str]) -> dict:
    """Batch-1 latency and peak VRAM for ``models``.

    50 warmup and 200 timed CUDA-event forwards, then ``torch.cuda.synchronize``, in FP32
    and the chosen AMP precision. :meth:`DinoMacModel.export_inference` strips auxiliary
    heads first. The input is a random CUDA tensor ``1x3x224x224`` already on device
    (decode, preprocess and host-to-device transfer are not included). A model with no
    checkpoint is recorded as ``{"status": "missing"}``. Writes ``runs/eval/benchmark.json``.
    """
    from .config import EVAL_MODELS, resolve_path

    require_cuda()
    names = [str(m) for m in models]
    unknown = [m for m in names if m not in EVAL_MODELS]
    if unknown:
        raise ValueError(f"unknown benchmark model(s) {unknown}; expected {list(EVAL_MODELS)}")
    amp_precision = _chosen_precision(cfg)
    precisions = ["fp32"] if amp_precision == "fp32" else ["fp32", amp_precision]
    device = require_cuda()
    x = torch.randn(1, 3, 224, 224, device=device, dtype=torch.float32)
    per_model: dict[str, Any] = {}
    for name in names:
        model, ckpt = _model_for_benchmark(cfg, name)
        if model is None:
            per_model[name] = {"status": "missing"}
            log.info("benchmark %s: no loadable checkpoint", name)
            continue
        model.export_inference()
        latency: dict[str, Any] = {}
        peaks: dict[str, int] = {}
        for prec in precisions:
            stats, peak = _bench_forwards(model, x, prec, _BENCH_WARMUP, _BENCH_ITERS)
            latency[prec] = stats
            peaks[prec] = peak
        per_model[name] = {
            "status": "ok",
            "checkpoint": ckpt,
            "latency_ms": latency,
            "peak_memory_allocated_bytes": max(peaks.values()) if peaks else 0,
            "peak_memory_allocated_by_precision": peaks,
        }
        log.info("benchmark %s: %s", name, {p: latency[p]["median_ms"] for p in latency})
        del model
        torch.cuda.empty_cache()
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "batch_size": 1,
        "image_size": 224,
        "warmup": _BENCH_WARMUP,
        "iters": _BENCH_ITERS,
        "amp_precision": amp_precision,
        "device": torch.cuda.get_device_name(0),
        "nvidia_smi": _nvidia_smi_once(),
        "models": per_model,
    }
    out = resolve_path(cfg, "runs_dir") / "eval" / "benchmark.json"
    result["path"] = str(out)
    _json_write(_json_safe(result), out)
    return result


def _require_feature_cache(cfg: dict, name: str, run_dir: Path):
    """Feature cache for a frozen head. Raises when test features were not extracted."""
    from .features import tag_for

    meta: dict[str, Any] = {}
    cfg_path = run_dir / "config.json"
    if cfg_path.is_file():
        meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    tag = meta.get("tag")
    if not tag:
        repo = meta.get("repo_id") or (cfg["base_backbone"] if name == "e1" else cfg["backbone"])
        tag = tag_for(str(repo))
    raw = cfg.get("cache_dir")
    root = D.get_cache_dir() if not raw else Path(raw)
    if not root.is_absolute():
        root = D.PROJECT_ROOT / root
    cache_dir = root / "features" / tag
    needed = ["test_clean", *[f"test_s__{c}" for c in C.ALL_EVAL_CONDITIONS]]
    missing = [n for n in needed if not (cache_dir / f"{n}.npy").is_file() or not (cache_dir / f"{n}.json").is_file()]
    if missing:
        shown = ", ".join(missing[:4]) + ("..." if len(missing) > 4 else "")
        raise FileNotFoundError(
            f"feature cache for {name} is missing {len(missing)} set(s) under {cache_dir} "
            f"({shown}). Refusing to skip; extract test_clean and test_s features before evaluation."
        )
    from .features import FeatureCache

    return FeatureCache(tag, root)


def _evaluate_cli(cfg: dict, models: list[str]) -> dict[str, Any]:
    """Evaluate each frozen model. ``frozen.json`` is required before any test image is opened."""
    from .config import EVAL_MODELS, resolve_path
    from .features import evaluate_head_run

    names = list(models) if models else list(EVAL_MODELS)
    unknown = [n for n in names if n not in EVAL_MODELS]
    if unknown:
        raise ValueError(f"unknown evaluation model(s) {unknown}; expected {list(EVAL_MODELS)}")
    # One pass over every model before any of them touches an image or a test feature.
    run_dirs: dict[str, Path] = {}
    for name in names:
        run_dir = _frozen_run_dir(cfg, name)
        load_frozen(run_dir)
        run_dirs[name] = run_dir
    caches = {}
    for name in names:
        if name in _HEAD_MODELS:
            caches[name] = _require_feature_cache(cfg, name, run_dirs[name])
    out_root = resolve_path(cfg, "runs_dir") / "eval"
    results: dict[str, Any] = {}
    for name in names:
        out_dir = out_root / name
        if name in _TIER1_MODELS:
            results[name] = _evaluate_path(run_dirs[name], out_dir=out_dir)
        else:
            results[name] = evaluate_head_run(run_dirs[name], caches[name], out_dir=out_dir)
    return {"models": names, "results": results}


def evaluate(run_dir_or_cfg, models=None, **kwargs):
    """Evaluate one frozen run directory, or every model named by a project config.

    A ``dict`` is the CLI config: each model must already have ``frozen.json`` or
    :class:`FrozenMissingError` is raised before any test image is opened. Anything else
    is the original path-based evaluation.
    """
    if isinstance(run_dir_or_cfg, dict):
        return _evaluate_cli(run_dir_or_cfg, list(models or []))
    return _evaluate_path(run_dir_or_cfg, **kwargs)


def _evaluate_path(
    run_dir: str | os.PathLike,
    *,
    conditions: Sequence[str] | None = None,
    clean_full_test: bool = True,
    out_dir: str | os.PathLike | None = None,
    overwrite: bool = False,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen run on test data: clean on the full test split, corrupted on Test-S.

    **Raises :class:`FrozenMissingError` if ``run_dir/frozen.json`` is missing** (checked
    before any data or GPU access), or ``RuntimeError`` if the checkpoint / manifest hashes
    do not match it. Writes
    ``preds_<condition>.npz`` (labels, logits) and ``metrics.json`` into ``out_dir``
    (default ``runs/eval/<run name>``); an existing ``metrics.json`` is not overwritten
    unless ``overwrite``. ``clean_test_s`` (clean metrics restricted to Test-S images) is
    added when the full clean pass is run.
    """
    run_dir = Path(run_dir)
    frozen = load_frozen(run_dir)  # the gate: first thing, before touching anything else
    device = require_cuda()
    cfg = _read_config(run_dir / "config.json")
    if cfg.config_hash() != frozen["config_hash"]:
        raise RuntimeError("config.json does not match frozen.json (config hash)")
    ckpt = run_dir / frozen.get("checkpoint", "best.pt")
    if D.file_sha256(ckpt) != frozen["checkpoint_hash"]:
        raise RuntimeError(f"{ckpt} does not match the frozen checkpoint hash")

    out = Path(out_dir) if out_dir is not None else run_dir.parent / "eval" / run_dir.name
    if (out / "metrics.json").exists() and not overwrite:
        raise RuntimeError(f"{out / 'metrics.json'} exists; test data is evaluated once per model (pass overwrite=True)")
    out.mkdir(parents=True, exist_ok=True)

    records, subsets, mhash = _load_manifest_and_subsets(cfg)
    if mhash != frozen["manifest_hash"]:
        raise RuntimeError("manifest hash differs from the one frozen with this run")

    conds = list(conditions) if conditions is not None else list(C.ALL_EVAL_CONDITIONS)
    unknown = [c for c in conds if c not in C.ALL_EVAL_CONDITIONS]
    if unknown:
        raise ValueError(f"unknown conditions {unknown}")

    model = build_model(cfg, device)
    load_checkpoint(ckpt, model)
    model.eval()
    amp = AmpPrecision(cfg.precision)
    bs = batch_size or cfg.eval_batch_size
    nw = cfg.eval_num_workers if num_workers is None else num_workers
    cache = _resolve(cfg.cache_dir)

    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    test_s = subsets["test_s"]
    clean_rel: list[str] | None = None
    if clean_full_test:
        test_recs = [r for r in records if r.split == "test"]
        lg, y = predict_logits(model, iter_record_batches(test_recs, bs, nw, cfg.image_size), amp, device)
        preds["clean"] = (y, lg)
        clean_rel = [r.rel_path for r in test_recs]
        np.savez_compressed(out / "preds_clean.npz", logits=lg, labels=y.astype(np.int8),
                            rel_paths=np.asarray(clean_rel))
    if conds:
        labels = check_materialized_order("test_s", test_s, cache)
        for cond in conds:
            arr = D.load_eval_array("test_s", cond, cache)
            lg, y = predict_logits(model, iter_array_batches(arr, labels, bs), amp, device)
            preds[cond] = (y, lg)
            np.savez_compressed(out / f"preds_{cond}.npz", logits=lg, labels=y.astype(np.int8))
            del arr

    result = summarize_predictions(preds, frozen["threshold"])
    if clean_rel is not None:
        pos = {p: i for i, p in enumerate(clean_rel)}
        idx = np.array([pos[r.rel_path] for r in test_s], dtype=np.int64)
        y, lg = preds["clean"]
        result["conditions"]["clean_test_s"] = compute_binary_metrics(y[idx], sigmoid(lg[idx]), frozen["threshold"])
    result["frozen"] = frozen
    _json_write(result, out / "metrics.json")
    return result


# --------------------------------------------------------------------------- #
# Command line (the documented ``__main__`` entry point)
# --------------------------------------------------------------------------- #

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dinomac.engine")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train", help="train (or resume) a run from a yaml config")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config entries (yaml syntax)")
    p_eval = sub.add_parser("evaluate", help="evaluate a frozen run on the test data")
    p_eval.add_argument("--run-dir", required=True)
    p_eval.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "train":
        overrides = {}
        for item in args.set:
            k, _, v = item.partition("=")
            overrides[k] = yaml.safe_load(v)
        cfg = TrainConfig.from_yaml(args.config, **overrides)
        res = train_loop(cfg)
        print(json.dumps({k: v for k, v in res.items() if k != "frozen"}, indent=2))
    else:
        res = evaluate(args.run_dir, overwrite=args.overwrite)
        print(json.dumps(res.get("summary", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
