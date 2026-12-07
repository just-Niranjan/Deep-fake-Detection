"""Section 4.6 calibration probe: precision parity, throughput, sustained clocks, CPU data rate, N_seen.

Run it as a script/module (it spawns DataLoader workers, so it must live under a main guard)::

    python -m dinomac.probe [--base-config configs/base.yaml] [--target-minutes 45]

Stages
------
1. **Parity** (bf16 and fp16 vs FP32, 256 validation images). The reference is *true* FP32
   (TF32 switched off for that pass). The final head of the freshly built model is random, so
   it is first fitted for a few hundred full-batch steps on the FP32 features of 512
   *different* validation images; this gives realistically scaled logits and a meaningful
   AUC. Accept a precision only if ``max |logit diff| < 0.05`` and ``|AUC diff| < 0.001`` (and
   everything is finite). Preference order bf16, fp16, fp32.
2. **Throughput** at microbatch 32/16/8/4: forward-only (eval, inference mode) and
   forward+backward (train mode, full DINO-MAC loss) images/s on synthetic GPU data, with
   ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved``. The chosen microbatch is the
   largest one whose peak *reserved* memory is below the limit (default 5 GiB) and whose
   forward+backward rate is within 10 % of the best.
3. **Sustained run** (default 180 s) of real :func:`dinomac.engine.train_one_step` calls
   (effective batch 64, optimizer included) with ``nvidia-smi`` sampled every 2 s
   (SM/memory clocks, temperature, power, utilisation, throttle reasons).
   ``sustained_ips = min(overall rate after a 10 s warm-up, rate over the last 60 s)`` so a
   cool-GPU burst never inflates the budget.
4. **CPU augmentation** rate (random crop + flip + training corruption, from the Pool) with
   4/6/8 workers; stops adding workers when free RAM drops below 4 GiB.
5. ``N_seen = floor(0.9 * target_min * 60 * ips / 256) * 256`` with
   ``ips = min(sustained_ips, best CPU rate)``: if data loading is slower than the GPU it is
   the real throughput limit (``limiting_factor`` records which one applied). ``N_seen`` below
   40,000 sets ``fallback_required`` (fallback ladder, prompt section 11).

Outputs: ``runs/probe/probe.json`` (plus ``throughput.csv``, ``sustained.csv``,
``cpu_aug.csv`` for the figures) and ``configs/generated/fast.yaml``.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import json
import logging
import math
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from . import data as D
from .engine import (
    AmpPrecision,
    TrainConfig,
    _load_manifest_and_subsets,
    build_model,
    create_optimizer,
    create_scheduler,
    make_train_loader,
    prepare_images,
    require_cuda,
    set_seed,
    train_one_step,
)
from .losses import compute_loss
from .metrics import roc_auc

log = logging.getLogger("dinomac.probe")

__all__ = [
    "ProbeSettings",
    "parity_check",
    "measure_throughput",
    "choose_microbatch",
    "sustained_run",
    "cpu_aug_throughput",
    "compute_n_seen",
    "run_probe",
    "main",
]

OUT_DIR = D.PROJECT_ROOT / "runs" / "probe"
CONFIG_OUT = D.PROJECT_ROOT / "configs" / "generated" / "fast.yaml"
NVSMI_BASE_FIELDS = ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw", "utilization.gpu", "memory.used")
NVSMI_THROTTLE_FIELDS = ("clocks_throttle_reasons.active", "clocks_event_reasons.active")


@dataclass
class ProbeSettings:
    target_minutes: float = 45.0
    parity_images: int = 256
    parity_fit_images: int = 512
    logit_tol: float = 0.05
    auc_tol: float = 0.001
    microbatches: tuple[int, ...] = (32, 16, 8, 4)
    throughput_seconds: float = 6.0
    best_within: float = 0.10
    vram_limit_gib: float = 5.0
    sustained_seconds: float = 180.0
    sustained_warmup_s: float = 10.0
    sustained_tail_s: float = 60.0
    nvsmi_interval_s: float = 2.0
    worker_options: tuple[int, ...] = (4, 6, 8)
    cpu_seconds: float = 20.0
    min_free_ram_gib: float = 4.0
    cpu_headroom: float = 1.2
    n_seen_multiple: int = 256
    min_n_seen: int = 40_000
    safety: float = 0.9


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_jsonable(obj), f, indent=2)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(_jsonable(rows))


class _Tf32:
    """Context manager forcing TF32 on/off for matmul and cuDNN, restoring the old setting."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def __enter__(self) -> None:
        self.old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = self.enabled
        torch.backends.cudnn.allow_tf32 = self.enabled

    def __exit__(self, *exc: object) -> None:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.old


def _timed(fn: Callable[[], int], seconds: float, warmup: int = 3) -> tuple[int, float]:
    """Run ``fn`` (returns images processed) repeatedly for ``seconds``; return (images, elapsed)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    images, t0 = 0, time.perf_counter()
    while True:
        images += fn()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if elapsed >= seconds:
            return images, elapsed


def _balanced_sample(records: Sequence[D.ImageRecord], per_class: int, seed: int) -> list[D.ImageRecord]:
    rng = np.random.default_rng(seed)
    out: list[D.ImageRecord] = []
    for label in (0, 1):
        pool = [r for r in records if r.label == label]
        if len(pool) < per_class:
            raise ValueError(f"need {per_class} images of class {label}, have {len(pool)}")
        out += [pool[i] for i in sorted(rng.choice(len(pool), size=per_class, replace=False))]
    return out


def _load_images(records: Sequence[D.ImageRecord], size: int) -> tuple[torch.Tensor, np.ndarray]:
    ds = D.ImageDataset.from_records(records, train=False, size=size)
    imgs = np.stack([ds[i][0] for i in range(len(ds))])
    return torch.from_numpy(imgs), ds.labels.copy()


# --------------------------------------------------------------------------- #
# 1. parity
# --------------------------------------------------------------------------- #

@torch.no_grad()
def _forward_all(model, x_u8: torch.Tensor, mode: str, tf32: bool, bs: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    amp = AmpPrecision(mode)
    model.eval()
    feats, logits = [], []
    with _Tf32(tf32):
        for s in range(0, x_u8.shape[0], bs):
            with amp.autocast():
                out = model(prepare_images(x_u8[s : s + bs]), return_aux=False)
            feats.append(out["features_fused"][-1].float().cpu())
            logits.append(out["logits_final"].float().cpu())
    return torch.cat(feats), torch.cat(logits)


def parity_check(
    model, val_records: Sequence[D.ImageRecord], settings: ProbeSettings, image_size: int = D.CROP_SIZE,
    seed: int = 42,
) -> dict[str, Any]:
    """bf16 / fp16 versus FP32 on ``parity_images`` validation images (see module docstring)."""
    require_cuda()
    n_eval, n_fit = settings.parity_images, settings.parity_fit_images
    recs = _balanced_sample(val_records, (n_eval + n_fit) // 2, seed)
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(recs))
    eval_recs = [recs[i] for i in perm[:n_eval]]
    fit_recs = [recs[i] for i in perm[n_eval : n_eval + n_fit]]
    x_eval, y_eval = _load_images(eval_recs, image_size)
    x_fit, y_fit = _load_images(fit_recs, image_size)

    # Fit the (random) final head on FP32 features of disjoint images -> realistic logit scale.
    f_fit, _ = _forward_all(model, x_fit, "fp32", tf32=False)
    head = model.final_head
    head.eval()
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    xf = f_fit.to("cuda")
    yf = torch.from_numpy(y_fit).float().to("cuda")
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(head(xf).squeeze(-1), yf).backward()
        opt.step()
    model.freeze_backbone_enable_lora()  # restore requires_grad (LoRA + all heads trainable)

    ref_f, ref_l = _forward_all(model, x_eval, "fp32", tf32=False)
    ref_auc = roc_auc(y_eval, ref_l.numpy())
    results: dict[str, Any] = {
        "n_eval": n_eval, "n_head_fit": n_fit, "reference": "fp32 (TF32 disabled)",
        "fp32_auc": ref_auc, "fp32_logit_std": float(ref_l.std()),
        "criteria": {"max_abs_logit_diff": settings.logit_tol, "abs_auc_diff": settings.auc_tol},
    }
    for mode in ("bf16", "fp16"):
        try:
            f, l = _forward_all(model, x_eval, mode, tf32=True)
        except RuntimeError as exc:  # e.g. bf16 unsupported on this device
            results[mode] = {"accepted": False, "error": f"{type(exc).__name__}: {exc}"}
            continue
        finite = bool(torch.isfinite(f).all() and torch.isfinite(l).all())
        entry: dict[str, Any] = {"finite": finite}
        if finite:
            entry.update(
                max_abs_logit_diff=float((l - ref_l).abs().max()),
                mean_abs_logit_diff=float((l - ref_l).abs().mean()),
                max_abs_feature_diff=float((f - ref_f).abs().max()),
                rel_feature_l2_diff=float((f - ref_f).norm() / ref_f.norm()),
                auc=roc_auc(y_eval, l.numpy()),
            )
            entry["abs_auc_diff"] = abs(entry["auc"] - ref_auc)
            entry["accepted"] = bool(
                entry["max_abs_logit_diff"] < settings.logit_tol and entry["abs_auc_diff"] < settings.auc_tol
            )
        else:
            entry["accepted"] = False
        results[mode] = entry
    results["chosen"] = next((m for m in ("bf16", "fp16") if results[m].get("accepted")), "fp32")
    if ref_auc < 0.6:
        log.warning("probe head reached only AUC %.3f on the reference; parity AUC test is weak", ref_auc)
    return results


# --------------------------------------------------------------------------- #
# 2. throughput
# --------------------------------------------------------------------------- #

def measure_throughput(
    model, cfg: TrainConfig, precision: str, microbatches: Sequence[int], seconds: float,
) -> list[dict[str, Any]]:
    """Forward-only and forward+backward images/s and peak memory per microbatch (synthetic data)."""
    require_cuda()
    amp = AmpPrecision(precision)
    dev = torch.device("cuda")
    rows: list[dict[str, Any]] = []
    for mb in microbatches:
        row: dict[str, Any] = {"microbatch": mb, "precision": precision}
        x = torch.randn(mb, 3, cfg.image_size, cfg.image_size, device=dev)
        y = (torch.arange(mb, device=dev) % 2).long()

        def fwd() -> int:
            with torch.inference_mode(), amp.autocast():
                model(x, return_aux=False)
            return mb

        def fwdbwd() -> int:
            with amp.autocast():
                out = model(x)
            loss = compute_loss(out, y, use_supcon=cfg.use_supcon, use_aux=cfg.use_aux,
                                temperature=cfg.supcon_temperature)["total"]
            amp.backward(loss)
            model.zero_grad(set_to_none=True)
            return mb

        for key, fn, train in (("fwd", fwd, False), ("fwdbwd", fwdbwd, True)):
            model.train(train)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                images, elapsed = _timed(fn, seconds)
                row[f"{key}_ips"] = images / elapsed
                row[f"{key}_oom"] = False
            except torch.cuda.OutOfMemoryError:
                row[f"{key}_ips"] = float("nan")
                row[f"{key}_oom"] = True
                model.zero_grad(set_to_none=True)
            row[f"{key}_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            row[f"{key}_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        row["peak_allocated_gib"] = max(row["fwd_peak_allocated_gib"], row["fwdbwd_peak_allocated_gib"])
        row["peak_reserved_gib"] = max(row["fwd_peak_reserved_gib"], row["fwdbwd_peak_reserved_gib"])
        log.info("microbatch %d: fwd %.1f img/s, fwd+bwd %.1f img/s, peak reserved %.2f GiB", mb,
                 row["fwd_ips"], row["fwdbwd_ips"], row["peak_reserved_gib"])
        rows.append(row)
        del x, y
    model.train()
    return rows


def choose_microbatch(rows: Sequence[dict[str, Any]], settings: ProbeSettings) -> int:
    """Largest microbatch that fits (reserved < limit) and is within ``best_within`` of the best rate."""
    fit = [r for r in rows if not r["fwdbwd_oom"] and r["fwdbwd_peak_reserved_gib"] <= settings.vram_limit_gib]
    if not fit:
        raise RuntimeError(
            f"no microbatch fits under {settings.vram_limit_gib} GiB reserved VRAM; "
            "activation checkpointing on the LoRA blocks is required (not implemented in model.py)"
        )
    best = max(r["fwdbwd_ips"] for r in fit)
    ok = [r for r in fit if r["fwdbwd_ips"] >= (1.0 - settings.best_within) * best]
    return int(max(r["microbatch"] for r in ok))


# --------------------------------------------------------------------------- #
# 3. sustained run + nvidia-smi
# --------------------------------------------------------------------------- #

def _nvsmi_fields() -> list[str] | None:
    """Query fields supported by the installed driver (throttle-reason naming differs by version)."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    for extra in (*NVSMI_THROTTLE_FIELDS, None):
        fields = list(NVSMI_BASE_FIELDS) + ([extra] if extra else [])
        proc = subprocess.run([exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            return fields
    return None


def _nvsmi_sample(fields: list[str]) -> dict[str, Any]:
    proc = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=15)
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {proc.stderr.strip()}")
    vals = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")]
    row: dict[str, Any] = {}
    for name, v in zip(fields, vals):
        key = name.split(".")[0] + ("_" + name.split(".")[1] if "." in name else "")
        if "throttle" in name or "event_reasons" in name:
            row["throttle_reasons"] = v
            continue
        try:
            row[key] = float(v)
        except ValueError:
            row[key] = float("nan")  # "[N/A]"
    return row


class _SmiSampler(threading.Thread):
    """Background thread sampling ``nvidia-smi`` every ``interval`` seconds."""

    def __init__(self, fields: list[str], interval: float, progress: dict[str, float], t0: float) -> None:
        super().__init__(daemon=True)
        self.fields, self.interval, self.progress, self.t0 = fields, interval, progress, t0
        self.rows: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self._stop_evt = threading.Event()

    def run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                row = _nvsmi_sample(self.fields)
                row["t_s"] = time.perf_counter() - self.t0
                row["images_cum"] = self.progress["images"]
                self.rows.append(row)
            except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                self.errors.append(str(exc))
            self._stop_evt.wait(self.interval)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=20)


def sustained_run(
    model, cfg: TrainConfig, precision: str, microbatch: int, settings: ProbeSettings
) -> dict[str, Any]:
    """Timed run of real training steps; returns rates, memory and the nvidia-smi series."""
    require_cuda()
    run_cfg = dataclasses.replace(cfg, microbatch=microbatch, precision=precision)
    amp = AmpPrecision(precision)
    model.train()
    opt = create_optimizer(model, run_cfg)
    sched = create_scheduler(opt, 100_000, run_cfg.warmup_frac)
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (microbatch, cfg.image_size, cfg.image_size, 3), dtype=torch.uint8, generator=gen).pin_memory()
    y = (torch.arange(microbatch) % 2).long()
    micro = [(x, y)] * run_cfg.accumulation_steps

    fields = _nvsmi_fields()
    progress = {"images": 0}
    t0 = time.perf_counter()
    sampler = _SmiSampler(fields, settings.nvsmi_interval_s, progress, t0) if fields else None
    if sampler is None:
        log.warning("nvidia-smi unavailable; clocks/temperature/power are not recorded")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    steps: list[tuple[float, int]] = []
    try:
        if sampler:
            sampler.start()
        while True:
            st = train_one_step(model, opt, sched, amp, micro, run_cfg)
            torch.cuda.synchronize()
            progress["images"] += st.samples
            now = time.perf_counter() - t0
            steps.append((now, progress["images"]))
            if now >= settings.sustained_seconds:
                break
    finally:
        if sampler:
            sampler.stop()
    arr = np.array(steps)
    t_end, img_end = arr[-1]

    def rate_from(t_start: float) -> float:
        i = int(np.searchsorted(arr[:, 0], t_start))
        i = min(i, len(arr) - 2)
        return float((img_end - arr[i, 1]) / (t_end - arr[i, 0]))

    overall = rate_from(settings.sustained_warmup_s)
    tail = rate_from(max(settings.sustained_warmup_s, t_end - settings.sustained_tail_s))
    first = rate_from(0.0) if len(arr) > 2 else overall
    series = []
    prev_t, prev_img = 0.0, 0
    for r in (sampler.rows if sampler else []):
        dt = r["t_s"] - prev_t
        row = dict(r)
        row["window_ips"] = (r["images_cum"] - prev_img) / dt if dt > 0 else float("nan")
        prev_t, prev_img = r["t_s"], r["images_cum"]
        series.append(row)
    return {
        "microbatch": microbatch, "precision": precision, "duration_s": float(t_end), "images": int(img_end),
        "steps": len(steps), "initial_ips": first, "overall_ips": overall, "tail_ips": tail,
        "sustained_ips": min(overall, tail),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "nvidia_smi_fields": fields, "nvidia_smi_errors": sampler.errors[:5] if sampler else [],
        "series": series,
        "sm_clock_start_mhz": series[0].get("clocks_sm") if series else None,
        "sm_clock_end_mhz": series[-1].get("clocks_sm") if series else None,
        "max_temp_c": max((r.get("temperature_gpu", float("nan")) for r in series), default=float("nan")),
        "mean_power_w": float(np.nanmean([r.get("power_draw", float("nan")) for r in series])) if series else None,
    }


# --------------------------------------------------------------------------- #
# 4. CPU augmentation
# --------------------------------------------------------------------------- #

def cpu_aug_throughput(
    records: Sequence[D.ImageRecord], cfg: TrainConfig, microbatch: int, settings: ProbeSettings,
) -> list[dict[str, Any]]:
    """Images/s of the training DataLoader (no GPU) for each worker count; honours the RAM floor.

    Must be called from under ``if __name__ == "__main__":`` (spawned workers).
    """
    rows: list[dict[str, Any]] = []
    # workers=0 is always measured in-process. Extra processes are added only while free RAM
    # stays at or above the floor (master prompt: stop adding workers below 4 GB).
    options = (0, *tuple(w for w in settings.worker_options if w > 0))
    for w in options:
        free = psutil.virtual_memory().available / 2**30
        if w > 0 and free < settings.min_free_ram_gib:
            rows.append({"workers": w, "skipped": True, "reason": f"free RAM {free:.2f} GiB < {settings.min_free_ram_gib}"})
            log.warning("stopping worker sweep before %d workers: only %.2f GiB free", w, free)
            break
        wcfg = dataclasses.replace(
            cfg, num_workers=w, microbatch=microbatch, n_seen=cfg.effective_batch * 4000,
        )
        loader = make_train_loader(records, wcfg, start=0)
        it = iter(loader)
        for _ in range(2):  # worker start-up and first prefetch are not part of the steady-state rate
            next(it)
        n_img, t0, min_free = 0, time.perf_counter(), free
        while time.perf_counter() - t0 < settings.cpu_seconds:
            xb, _ = next(it)
            n_img += xb.shape[0]
            min_free = min(min_free, psutil.virtual_memory().available / 2**30)
        elapsed = time.perf_counter() - t0
        rows.append({"workers": w, "images_per_s": n_img / elapsed, "images": n_img, "seconds": elapsed,
                     "min_free_ram_gib": min_free, "skipped": False})
        log.info("CPU aug with %d workers: %.1f img/s (min free RAM %.1f GiB)", w, n_img / elapsed, min_free)
        del it, loader
        gc.collect()
        if min_free < settings.min_free_ram_gib:
            log.warning("free RAM fell below %.1f GiB with %d workers; not adding more", settings.min_free_ram_gib, w)
            break
    return rows


# --------------------------------------------------------------------------- #
# 5. budget
# --------------------------------------------------------------------------- #

def compute_n_seen(ips: float, target_minutes: float, safety: float = 0.9, multiple: int = 256) -> int:
    """``floor(safety * target_minutes * 60 * ips / multiple) * multiple``."""
    if ips <= 0 or not math.isfinite(ips):
        raise ValueError(f"invalid throughput {ips}")
    return int(math.floor(safety * target_minutes * 60.0 * ips / multiple) * multiple)


def _settings_from_project(cfg: dict) -> ProbeSettings:
    """Map ``configs/base.yaml`` ``probe:`` / ``train.target_minutes`` onto :class:`ProbeSettings`."""
    p = cfg.get("probe") or {}
    target = float((cfg.get("train") or {}).get("target_minutes") or 45.0)
    return ProbeSettings(
        target_minutes=target,
        parity_images=int(p.get("parity_images", 256)),
        logit_tol=float(p.get("max_logit_diff", 0.05)),
        auc_tol=float(p.get("max_auc_diff", 0.001)),
        microbatches=tuple(int(x) for x in p.get("microbatches", (32, 16, 8, 4))),
        vram_limit_gib=float(p.get("max_reserved_gb", 5.0)),
        sustained_seconds=float(p.get("sustained_minutes", 3)) * 60.0,
        nvsmi_interval_s=float(p.get("nvidia_smi_interval_s", 2.0)),
        worker_options=tuple(int(x) for x in p.get("worker_candidates", (4, 6, 8))),
        min_free_ram_gib=float(p.get("min_free_ram_gb", 4.0)),
        n_seen_multiple=int(p.get("n_seen_multiple", 256)),
        min_n_seen=int(p.get("min_n_seen", 40_000)),
        safety=float(p.get("budget_fraction", 0.9)),
    )


def _train_config_for_probe(cfg: dict) -> TrainConfig:
    """A valid :class:`TrainConfig` for the probe. Budget fields are placeholders; the probe overwrites them."""
    from .config import resolve_path

    model, lora, loss = cfg["model"], cfg["model"]["lora"], cfg["loss"]
    train = cfg["train"]
    effective = int(train["effective_batch"])
    micro = 16 if effective % 16 == 0 else 8
    return TrainConfig(
        name="probe",
        seed=int(cfg.get("seed", 42)),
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
        n_seen=effective,
        effective_batch=effective,
        microbatch=micro,
        lr_lora=float(train["lr_lora"]),
        lr_heads=float(train["lr_head"]),
        weight_decay=float(train["weight_decay"]),
        warmup_frac=float(train["warmup_frac"]),
        grad_clip=float(train["grad_clip"]),
        n_val_passes=1,
        precision="bf16",
        fpr_target=float((cfg.get("eval") or {}).get("max_val_fpr", 0.01)),
        image_size=int(cfg.get("image_size", D.CROP_SIZE)),
        num_workers=0,
        data_dir=str(resolve_path(cfg, "data_dir")),
        cache_dir=str(resolve_path(cfg, "cache_dir")),
        output_dir=str(resolve_path(cfg, "runs_dir") / "probe"),
    )


def run_probe(
    base_cfg: TrainConfig | dict | None = None,
    settings: ProbeSettings | None = None,
    *,
    out_dir: str | os.PathLike = OUT_DIR,
    config_out: str | os.PathLike = CONFIG_OUT,
    model=None,
    val_records: Sequence[D.ImageRecord] | None = None,
    pool_records: Sequence[D.ImageRecord] | None = None,
) -> dict[str, Any]:
    """Run all probe stages and write ``probe.json`` and the generated ``fast.yaml``.

    ``model`` / ``val_records`` / ``pool_records`` can be injected (tests); otherwise the
    backbone and the subsets named by ``base_cfg`` are loaded. A project-config dict (what
    the CLI passes) is accepted and mapped onto :class:`TrainConfig`.
    """
    if isinstance(base_cfg, dict):
        from .config import resolve_path

        settings = settings or _settings_from_project(base_cfg)
        out_dir = resolve_path(base_cfg, "runs_dir") / "probe"
        config_out = resolve_path(base_cfg, "generated_config")
        base_cfg = _train_config_for_probe(base_cfg)
    base_cfg = base_cfg or TrainConfig(name="fast", output_dir="runs/fast")
    settings = settings or ProbeSettings()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = require_cuda()
    set_seed(base_cfg.seed)
    t_start = time.time()

    if model is None:
        model = build_model(base_cfg, device)
    if val_records is None or pool_records is None:
        _, subsets, _ = _load_manifest_and_subsets(base_cfg)
        val_records = val_records or subsets["val_s"]
        pool_records = pool_records or subsets["pool"]

    props = torch.cuda.get_device_properties(0)
    result: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "gpu": props.name, "vram_total_gib": props.total_memory / 2**30, "torch": torch.__version__,
            "cuda": torch.version.cuda, "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "cpu_count": os.cpu_count(), "ram_total_gib": psutil.virtual_memory().total / 2**30,
            "ram_free_gib": psutil.virtual_memory().available / 2**30,
            "backbone": getattr(model, "repo_id", base_cfg.repo_id),
        },
        "settings": dataclasses.asdict(settings),
    }

    log.info("probe 1/4: precision parity")
    parity = parity_check(model, val_records, settings, base_cfg.image_size, base_cfg.seed)
    precision = parity["chosen"]
    result["parity"] = parity
    result["precision"] = precision
    log.info("parity -> %s", precision)

    log.info("probe 2/4: throughput")
    rows = measure_throughput(model, base_cfg, precision, settings.microbatches, settings.throughput_seconds)
    mb = choose_microbatch(rows, settings)
    result["throughput"] = rows
    result["microbatch"] = mb
    _write_csv(out / "throughput.csv", rows)

    log.info("probe 3/4: sustained run (%.0f s, microbatch %d, %s)", settings.sustained_seconds, mb, precision)
    sustained = sustained_run(model, base_cfg, precision, mb, settings)
    _write_csv(out / "sustained.csv", sustained["series"])
    result["sustained"] = {k: v for k, v in sustained.items() if k != "series"}
    gpu_ips = sustained["sustained_ips"]

    # Free GPU memory before spawning workers.
    del model
    gc.collect()
    torch.cuda.empty_cache()

    log.info("probe 4/4: CPU augmentation throughput")
    cpu_rows = cpu_aug_throughput(pool_records, base_cfg, mb, settings)
    _write_csv(out / "cpu_aug.csv", cpu_rows)
    result["cpu_aug"] = cpu_rows
    measured = [r for r in cpu_rows if not r.get("skipped")]
    if not measured:
        raise RuntimeError("CPU augmentation could not be measured (low free RAM?)")
    best_cpu = max(r["images_per_s"] for r in measured)
    enough = [r for r in measured if r["images_per_s"] >= settings.cpu_headroom * gpu_ips]
    workers = min(r["workers"] for r in enough) if enough else max(measured, key=lambda r: r["images_per_s"])["workers"]
    cpu_ok = best_cpu > gpu_ips
    ips = min(gpu_ips, best_cpu)
    n_seen = compute_n_seen(ips, settings.target_minutes, settings.safety, settings.n_seen_multiple)
    result.update(
        sustained_ips=gpu_ips,
        best_cpu_ips=best_cpu,
        cpu_exceeds_training=cpu_ok,
        limiting_factor="gpu" if cpu_ok else "cpu_data_loading",
        budget_ips=ips,
        workers=workers,
        target_minutes=settings.target_minutes,
        n_seen_formula=f"floor({settings.safety} * {settings.target_minutes} * 60 * ips / {settings.n_seen_multiple}) * {settings.n_seen_multiple}",
        N_seen=n_seen,
        n_seen=n_seen,
        n_seen_if_30_min=compute_n_seen(ips, 30.0, settings.safety, settings.n_seen_multiple),
        projected_train_minutes=n_seen / ips / 60.0,
        steps=n_seen // base_cfg.effective_batch,
        fallback_required=n_seen < settings.min_n_seen,
        probe_wall_minutes=(time.time() - t_start) / 60.0,
    )
    if result["fallback_required"]:
        log.error("N_seen=%d < %d: apply the fallback ladder (prompt section 11) before training", n_seen, settings.min_n_seen)
    _write_json(result, out / "probe.json")
    if n_seen < base_cfg.effective_batch:
        raise RuntimeError(f"N_seen={n_seen} is smaller than one effective batch; see {out / 'probe.json'}")

    config_out = Path(config_out)
    config_out.parent.mkdir(parents=True, exist_ok=True)
    # Shape read by dinomac.config.apply_generated (train.* nulls filled from this file).
    with open(config_out, "w", encoding="utf-8", newline="\n") as f:
        json_yaml = {
            "train": {
                "microbatch": int(mb),
                "samples_seen": int(n_seen),
                "precision": precision,
                "num_workers": int(workers),
            }
        }
        import yaml
        yaml.safe_dump(json_yaml, f, sort_keys=False)
    result["config_out"] = config_out.as_posix()
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dinomac.probe", description=__doc__.split("\n")[0])
    ap.add_argument("--base-config", help="yaml with TrainConfig fields (defaults otherwise)")
    ap.add_argument("--target-minutes", type=float, default=45.0)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--config-out", default=str(CONFIG_OUT))
    ap.add_argument("--quick", action="store_true", help="short timings for a smoke test (NOT for the real budget)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = TrainConfig.from_yaml(args.base_config) if args.base_config else TrainConfig(name="fast", output_dir="runs/fast")
    settings = ProbeSettings(target_minutes=args.target_minutes)
    if args.quick:
        settings = dataclasses.replace(settings, throughput_seconds=2.0, sustained_seconds=20.0,
                                       sustained_warmup_s=3.0, sustained_tail_s=10.0, cpu_seconds=5.0)
    res = run_probe(cfg, settings, out_dir=args.out_dir, config_out=args.config_out)
    print(json.dumps({k: res[k] for k in ("precision", "microbatch", "sustained_ips", "best_cpu_ips", "workers",
                                          "N_seen", "fallback_required")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
