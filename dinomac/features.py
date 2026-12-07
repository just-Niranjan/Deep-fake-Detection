"""Tier 0: cached frozen features, head-only ablations H1-H6, M0 / E1 and the leakage check.

Cache layout (``<cache>/features/<backbone tag>/``)
---------------------------------------------------
Every set is a float16 ``.npy`` memmap ``[N, 4, (R+2)*d]`` (R registers, d hidden size):
the MAC-fused vector (``CLS | reg_0..reg_{R-1} | mean(patches)`` = 6d, 2304 for ViT-S) of the
**last four blocks, shallow -> deep, after the backbone's final LayerNorm** (the same
tensors the heads consume in :class:`dinomac.model.DinoMacModel`). Final-layer CLS is
therefore ``cache[:, -1, :d]``. ``pool_cls`` stores only that CLS, ``[N, d]``.

==================  =======================================================
set name            content
==================  =======================================================
``feature_v0``      feature subset (20k), clean, center crop
``feature_v1/v2``   same images, two *training-style* corruptions + random crop
``val_s_clean``     Val-S clean (6k)
``val_s__<cond>``   Val-S corrupted subset (3k), 4 families at severity 2
``pool_cls``        Pool (40k) clean final-layer CLS (leakage check only)
``test_clean``      full Test split, clean (final evaluation only)
``test_s__<cond>``  Test-S, 19 conditions (final evaluation only)
==================  =======================================================

Each ``<name>.json`` records manifest/order hashes, backbone id, precision and shape; a
set is reused only if all of them match. ``<name>__labels.npy`` holds the labels.

Head ablations (frozen features, batch 512, AdamW 1e-3, seeds 42/43/44)
-----------------------------------------------------------------------
H1 CLS-final BCE | H2 MAC-final | H3 H2 + 4-layer supervision | H4 H3 + SupCon |
H5 H4 with dropout 0 | H6 H4 on clean views only. All use the same step budget (so H6,
which has a third of the data, sees each sample more often), and keep the best of
``n_evals`` validation points by mean ROC-AUC over clean + 4 corrupted Val-S conditions.
M0 = head with the best seed-mean validation criterion; the M0 *weights* are its best seed
on validation. E1 repeats that head on the Base backbone cache.

Entry points that decode images in worker processes must run under
``if __name__ == "__main__":`` (Windows ``spawn``).
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import corruptions as C
from . import data as D
from .engine import (
    AmpPrecision,
    _json_write,
    check_materialized_order,
    collate_uint8,
    create_scheduler,
    iter_array_batches,
    iter_record_batches,
    load_frozen,
    prepare_images,
    require_cuda,
    set_seed,
    summarize_predictions,
    write_frozen,
)
from .losses import compute_loss
from .metrics import find_threshold_fpr, fpr_at_threshold, roc_auc, sigmoid
from .config import experiment_dir, resolve_path
from .model import DinoMacModel, build_head, load_backbone, mac_fuse

log = logging.getLogger("dinomac.features")

__all__ = [
    "N_LAYERS",
    "HeadSpec",
    "HEAD_SPECS",
    "FeatureCache",
    "CachedHeads",
    "HeadData",
    "build_extraction_model",
    "extract_and_cache",
    "load_head_data",
    "train_head",
    "run_head_ablations",
    "select_best_head",
    "finalize_head_run",
    "evaluate_head_run",
    "leakage_check",
    "leakage_from_cache",
    "extract_features",
    "run_tier0",
]

N_LAYERS = 4  # supervised / cached blocks (last four)
DEFAULT_SETS = ("feature", "val_s", "val_s_corrupted")
ALL_SETS = (*DEFAULT_SETS, "pool_cls", "test_clean", "test_s")
FEATURE_VIEW_SEED_OFFSET = 10_000


def tag_for(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", repo_id.split("/")[-1])


def _order_hash(records: Sequence[D.ImageRecord]) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(f"{r.rel_path}\t{r.label}\t{r.hash}\n".encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #

class FeatureCache:
    """Directory of cached feature sets for one backbone."""

    def __init__(self, tag: str, cache_dir: str | os.PathLike | None = None) -> None:
        self.tag = tag
        self.root = D.get_cache_dir() if cache_dir is None else Path(cache_dir)
        self.dir = self.root / "features" / tag
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / f"{name}.npy"

    def meta_path(self, name: str) -> Path:
        return self.dir / f"{name}.json"

    def has(self, name: str) -> bool:
        return self.meta_path(name).is_file() and self.path(name).is_file()

    def meta(self, name: str) -> dict:
        with open(self.meta_path(name), "r", encoding="utf-8") as f:
            return json.load(f)

    def load(self, name: str, mmap: bool = True) -> np.ndarray:
        if not self.has(name):
            raise FileNotFoundError(f"feature set {name!r} is not cached in {self.dir}")
        return np.load(self.path(name), mmap_mode="r" if mmap else None)

    def labels(self, name: str) -> np.ndarray:
        return np.load(self.dir / f"{name}__labels.npy")

    def valid(self, name: str, expected: dict[str, Any]) -> bool:
        if not self.has(name):
            return False
        meta = self.meta(name)
        if not meta.get("complete") or any(meta.get(k) != v for k, v in expected.items()):
            return False
        arr = self.load(name)
        ok = list(arr.shape) == meta["shape"] and arr.dtype == np.float16
        del arr
        return ok


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #

def build_extraction_model(
    repo_id: str, device: str | torch.device | None = None, allow_fallback: bool = False
) -> DinoMacModel:
    """Frozen backbone wrapped in a :class:`DinoMacModel` (LoRA ``B = 0`` => identical to the base net).

    ``allow_fallback`` is off by default so a missing Base repo fails loudly instead of
    silently substituting another model; pass an explicit fallback ``repo_id`` instead.
    """
    device = device or require_cuda()
    backbone = load_backbone(repo_id, "cpu", drop_path_rate=0.0, allow_fallback=allow_fallback).float()
    model = DinoMacModel(backbone, head_type="mac", n_aux_heads=N_LAYERS - 1, lora_start_block=6)
    model.repo_id = backbone.dinomac_repo_id
    return model.to(device).eval()


class _ViewDataset:
    """Training-style corrupted view ``view`` of an :class:`ImageDataset` (picklable, paths only)."""

    def __init__(self, base: D.ImageDataset, view: int) -> None:
        self.base, self.view = base, int(view)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        return self.base[(int(i), self.view)]


@torch.inference_mode()
def _fill(
    model: DinoMacModel, batches: Iterable[tuple[torch.Tensor, torch.Tensor]], out: np.ndarray,
    amp: AmpPrecision, cls_only: bool,
) -> None:
    pos = 0
    d = model.hidden_size
    model.eval()
    for x, _ in batches:
        with amp.autocast():
            toks = model.get_intermediate_tokens(prepare_images(x), n_last=N_LAYERS, apply_norm=True)
            fused = torch.stack([mac_fuse(t, model.num_registers) for t in toks], dim=1)  # [B,4,(R+2)d]
        feats = fused[:, -1, :d] if cls_only else fused
        f16 = feats.float().to(torch.float16)
        if not bool(torch.isfinite(f16).all()):
            raise FloatingPointError("non-finite (or fp16-overflowing) features")
        n = f16.shape[0]
        out[pos : pos + n] = f16.cpu().numpy()
        pos += n
    if pos != out.shape[0]:
        raise RuntimeError(f"extracted {pos} of {out.shape[0]} rows")


def _write_set(
    cache: FeatureCache, name: str, n: int, shape_tail: tuple[int, ...], labels: np.ndarray,
    meta: dict[str, Any], filler,
) -> None:
    final = cache.path(name)
    partial = final.with_name(final.name + ".partial")
    mm = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=(n, *shape_tail))
    try:
        filler(mm)
        mm.flush()
    finally:
        del mm  # release the handle before renaming (Windows)
    os.replace(partial, final)
    np.save(cache.dir / f"{name}__labels.npy", labels.astype(np.int64))
    _json_write({**meta, "name": name, "n": n, "shape": [n, *shape_tail], "complete": True}, cache.meta_path(name))


def extract_and_cache(
    model: DinoMacModel,
    subsets: dict[str, Sequence[D.ImageRecord]],
    *,
    manifest_sha: str,
    test_records: Sequence[D.ImageRecord] | None = None,
    sets: Sequence[str] = DEFAULT_SETS,
    cache_dir: str | os.PathLike | None = None,
    eval_cache_dir: str | os.PathLike | None = None,
    tag: str | None = None,
    precision: str = "bf16",
    batch_size: int = 64,
    num_workers: int = 4,
    seed: int = 42,
    overwrite: bool = False,
) -> FeatureCache:
    """Extract and cache frozen features (see module docstring for the set names).

    ``sets`` picks groups from ``feature, val_s, val_s_corrupted, pool_cls, test_clean,
    test_s``. Test groups are for final evaluation only and ``test_clean`` needs
    ``test_records``. Valid existing sets are reused. Corrupted-array groups read the
    materialized memmaps (``eval_cache_dir`` = the same ``cache_dir`` given to
    :func:`dinomac.data.materialize_eval_sets`).
    """
    require_cuda()
    unknown = set(sets) - set(ALL_SETS)
    if unknown:
        raise ValueError(f"unknown sets {sorted(unknown)}; valid: {ALL_SETS}")
    repo_id = getattr(model, "repo_id", "unknown")
    cache = FeatureCache(tag or tag_for(repo_id), cache_dir)
    amp = AmpPrecision(precision)
    d, fused = model.hidden_size, model.fused_dim
    base_meta = {
        "repo_id": repo_id, "precision": precision, "hidden_size": d, "num_registers": model.num_registers,
        "fused_dim": fused, "n_layers": N_LAYERS, "manifest_hash": manifest_sha, "layer_order": "shallow->deep",
    }

    def run_files(name: str, records: Sequence[D.ImageRecord], *, cls_only: bool = False, view: int = 0) -> None:
        order = _order_hash(records)
        expected = {**base_meta, "order_hash": order, "view": view, "seed": seed, "cls_only": cls_only}
        if not overwrite and cache.valid(name, expected):
            log.info("reusing %s", name)
            return
        if view == 0:
            batches = lambda: iter_record_batches(records, batch_size, num_workers)  # noqa: E731
        else:
            base = D.ImageDataset.from_records(
                records, train=True, corruption=C.training_corruption_sampler, hflip=False,
                seed=seed + FEATURE_VIEW_SEED_OFFSET,
            )
            loader = DataLoader(
                _ViewDataset(base, view), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                collate_fn=collate_uint8, pin_memory=True, persistent_workers=False,
                prefetch_factor=4 if num_workers > 0 else None,
            )
            batches = lambda: iter(loader)  # noqa: E731
        tail = (d,) if cls_only else (N_LAYERS, fused)
        extra = {"rel_paths": [r.rel_path for r in records]} if name.startswith("test_") else {}
        log.info("extracting %s (%d images)", name, len(records))
        _write_set(
            cache, name, len(records), tail, np.array([r.label for r in records]),
            {**expected, **extra}, lambda mm: _fill(model, batches(), mm, amp, cls_only),
        )

    def run_arrays(group: str, set_name: str, records: Sequence[D.ImageRecord], conds: Iterable[str]) -> None:
        labels = check_materialized_order(set_name, records, eval_cache_dir)
        order = _order_hash(records)
        for cond in conds:
            name = f"{group}__{cond}"
            expected = {**base_meta, "order_hash": order, "view": 0, "seed": seed, "cls_only": False,
                        "condition": cond}
            if not overwrite and cache.valid(name, expected):
                log.info("reusing %s", name)
                continue
            arr = D.load_eval_array(set_name, cond, eval_cache_dir)
            extra = {"rel_paths": [r.rel_path for r in records]} if name.startswith("test_") else {}
            log.info("extracting %s (%d images)", name, len(arr))
            _write_set(
                cache, name, len(arr), (N_LAYERS, fused), labels, {**expected, **extra},
                lambda mm, arr=arr, labels=labels: _fill(
                    model, iter_array_batches(arr, labels, batch_size), mm, amp, False),
            )
            del arr

    if "feature" in sets:
        recs = subsets["feature"]
        for v in range(3):  # view 0 clean, views 1-2 training-style corruptions
            run_files(f"feature_v{v}", recs, view=v)
    if "val_s" in sets:
        run_files("val_s_clean", subsets["val_s"])
    if "val_s_corrupted" in sets:
        run_arrays("val_s", "val_s_corrupted", subsets["val_s_corrupted"], C.VAL_CORRUPTED_CONDITIONS)
    if "pool_cls" in sets:
        run_files("pool_cls", subsets["pool"], cls_only=True)
    if "test_clean" in sets:
        if test_records is None:
            raise ValueError("test_records is required for the 'test_clean' set")
        run_files("test_clean", D.canonical_order(test_records))
    if "test_s" in sets:
        run_arrays("test_s", "test_s", subsets["test_s"], C.ALL_EVAL_CONDITIONS)
    return cache


# --------------------------------------------------------------------------- #
# Head ablations
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class HeadSpec:
    name: str
    mac: bool  # MAC fused vector (True) or final-layer CLS (False)
    aux: bool  # 4-layer supervision
    supcon: bool
    dropout: float = 0.2
    clean_only: bool = False  # train on view 0 only


HEAD_SPECS: dict[str, HeadSpec] = {
    "H1": HeadSpec("H1", mac=False, aux=False, supcon=False),
    "H2": HeadSpec("H2", mac=True, aux=False, supcon=False),
    "H3": HeadSpec("H3", mac=True, aux=True, supcon=False),
    "H4": HeadSpec("H4", mac=True, aux=True, supcon=True),
    "H5": HeadSpec("H5", mac=True, aux=True, supcon=True, dropout=0.0),
    "H6": HeadSpec("H6", mac=True, aux=True, supcon=True, clean_only=True),
}


class CachedHeads(nn.Module):
    """Heads on cached ``[B, 4, (R+2)d]`` features; mirrors :class:`DinoMacModel`'s head layout."""

    def __init__(self, hidden: int, fused_dim: int, spec: HeadSpec, n_aux: int = N_LAYERS - 1) -> None:
        super().__init__()
        self.hidden, self.spec = hidden, spec
        in_dim = fused_dim if spec.mac else hidden
        self.n_aux = n_aux if spec.aux else 0
        self.final_head = build_head(in_dim, hidden, spec.dropout)
        self.aux_heads = nn.ModuleList([build_head(in_dim, hidden, spec.dropout) for _ in range(self.n_aux)])

    def _feat(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.spec.mac else x[:, : self.hidden]

    def forward(self, x: torch.Tensor, return_aux: bool | None = None) -> dict[str, Any]:
        x = x.float()
        use_aux = (self.training if return_aux is None else return_aux) and self.n_aux > 0
        n_layers = x.shape[1]
        feats_aux = [self._feat(x[:, n_layers - 1 - self.n_aux + i]) for i in range(self.n_aux)] if use_aux else []
        feat_final = self._feat(x[:, -1])
        return {
            "logits_final": self.final_head(feat_final).squeeze(-1),
            "logits_aux": [h(f).squeeze(-1) for h, f in zip(self.aux_heads, feats_aux)],
            "features_fused": [*feats_aux, feat_final],
            "head_type": "mac" if self.spec.mac else "cls",
        }


@dataclass
class HeadData:
    x_train: torch.Tensor  # [3N, 4, D] fp16, views v0|v1|v2 concatenated
    y_train: torch.Tensor
    n_clean: int  # N: rows of view 0
    val: dict[str, tuple[torch.Tensor, torch.Tensor]]  # clean + 4 corrupted -> (X, y)
    hidden: int
    fused_dim: int
    manifest_hash: str


def _to_tensor(arrs: Sequence[np.ndarray], device: torch.device, max_gpu_bytes: int, chunk: int = 4096) -> torch.Tensor:
    total = sum(a.shape[0] for a in arrs)
    shape = (total, *arrs[0].shape[1:])
    nbytes = int(np.prod(shape)) * 2
    dev = device if nbytes <= max_gpu_bytes else torch.device("cpu")
    out = torch.empty(shape, dtype=torch.float16, device=dev)
    pos = 0
    for a in arrs:
        for s in range(0, a.shape[0], chunk):
            blk = torch.from_numpy(np.ascontiguousarray(a[s : s + chunk]))
            out[pos : pos + blk.shape[0]] = blk.to(dev)
            pos += blk.shape[0]
    return out


def load_head_data(cache: FeatureCache, device: str | torch.device | None = None,
                   max_gpu_bytes: int = 3 * 2**30) -> HeadData:
    """Load the train views and Val-S sets (GPU resident when they fit in ``max_gpu_bytes``)."""
    device = torch.device(device or require_cuda())
    views = [cache.load(f"feature_v{v}") for v in range(3)]
    n = views[0].shape[0]
    if any(v.shape[0] != n for v in views):
        raise RuntimeError("feature views differ in length")
    meta = cache.meta("feature_v0")
    x = _to_tensor(views, device, max_gpu_bytes)
    y = torch.from_numpy(np.tile(cache.labels("feature_v0"), 3)).to(x.device)
    val = {"clean": (_to_tensor([cache.load("val_s_clean")], device, max_gpu_bytes),
                     torch.from_numpy(cache.labels("val_s_clean")).to(device))}
    for cond in C.VAL_CORRUPTED_CONDITIONS:
        name = f"val_s__{cond}"
        val[cond] = (_to_tensor([cache.load(name)], device, max_gpu_bytes),
                     torch.from_numpy(cache.labels(name)).to(device))
    return HeadData(x, y, n, val, meta["hidden_size"], meta["fused_dim"], meta["manifest_hash"])


@torch.no_grad()
def _predict(heads: CachedHeads, x: torch.Tensor, device: torch.device, chunk: int = 4096) -> np.ndarray:
    heads.eval()
    out = [heads(x[s : s + chunk].to(device, non_blocking=True), return_aux=False)["logits_final"].float().cpu()
           for s in range(0, x.shape[0], chunk)]
    return torch.cat(out).numpy()


def _val_scores(heads: CachedHeads, data: HeadData, device: torch.device) -> dict[str, float]:
    res = {k: roc_auc(y.cpu().numpy(), _predict(heads, x, device)) for k, (x, y) in data.val.items()}
    res["mean_auc"] = float(np.mean(list(res.values())))
    res["macro_corrupted_auc"] = float(np.mean([res[c] for c in C.VAL_CORRUPTED_CONDITIONS]))
    return res


def train_head(
    spec: HeadSpec,
    data: HeadData,
    *,
    seed: int,
    steps: int,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_frac: float = 0.05,
    grad_clip: float = 1.0,
    temperature: float = 0.1,
    n_evals: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one head spec for ``steps`` AdamW steps; returns ``(result_row, best_state)``.

    ``best_state`` is the final head's ``state_dict`` at the best validation point (aux
    heads are training-only and not kept).
    """
    device = require_cuda()
    set_seed(seed)
    heads = CachedHeads(data.hidden, data.fused_dim, spec).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=weight_decay)
    sched = create_scheduler(opt, steps, warmup_frac)
    n = data.n_clean if spec.clean_only else data.x_train.shape[0]
    if n < batch_size:
        raise ValueError(f"{n} training rows < batch size {batch_size}")
    gen = torch.Generator().manual_seed(seed)
    eval_steps = sorted({max(1, round(steps * k / n_evals)) for k in range(1, n_evals + 1)})

    def index_batches():
        while True:
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n - batch_size + 1, batch_size):
                yield perm[i : i + batch_size]

    best: dict[str, Any] = {"mean_auc": -float("inf")}
    best_state: dict[str, Any] = {}
    last_loss = float("nan")
    batches = index_batches()
    for step in range(1, steps + 1):
        heads.train()
        idx = next(batches).to(data.x_train.device)
        xb = data.x_train.index_select(0, idx).to(device, non_blocking=True)
        yb = data.y_train.index_select(0, idx).to(device)
        losses = compute_loss(
            heads(xb), yb, use_supcon=spec.supcon and spec.mac, use_aux=spec.aux, temperature=temperature
        )
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), grad_clip)
        opt.step()
        sched.step()
        if step in eval_steps:
            last_loss = float(losses["total"].detach())
            if not np.isfinite(last_loss):
                raise FloatingPointError(f"{spec.name} seed {seed}: non-finite loss at step {step}")
            val = _val_scores(heads, data, device)
            if val["mean_auc"] > best["mean_auc"]:
                best = {**val, "step": step}
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in heads.final_head.state_dict().items()})
    row = {
        "head": spec.name, "seed": seed, "steps": steps, "batch_size": batch_size, "n_train_rows": n,
        "best_step": best["step"], "train_loss_at_last_eval": last_loss,
        "val_mean_auc": best["mean_auc"], "val_macro_corrupted_auc": best["macro_corrupted_auc"],
        "val_auc_clean": best["clean"], **{f"val_auc_{c}": best[c] for c in C.VAL_CORRUPTED_CONDITIONS},
    }
    return row, best_state


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def run_head_ablations(
    cache: FeatureCache,
    out_dir: str | os.PathLike,
    *,
    specs: Sequence[str | HeadSpec] = tuple(HEAD_SPECS),
    seeds: Sequence[int] = (42, 43, 44),
    epochs: float = 10.0,
    batch_size: int = 512,
    lr: float = 1e-3,
    data: HeadData | None = None,
) -> dict[str, Any]:
    """Train every ``spec`` x ``seed`` on the cache; write ``results.csv`` and ``summary.csv``.

    The step budget is ``epochs`` passes over all three views (identical for every head).
    Final-head weights go to ``out_dir/heads/<head>_seed<seed>.pt``. Summary std is the
    sample standard deviation (ddof=1) over seeds.
    """
    out = Path(out_dir)
    (out / "heads").mkdir(parents=True, exist_ok=True)
    data = data or load_head_data(cache)
    steps = max(1, int(round(epochs * data.x_train.shape[0] / batch_size)))
    resolved = [s if isinstance(s, HeadSpec) else HEAD_SPECS[s] for s in specs]
    rows: list[dict[str, Any]] = []
    for spec in resolved:
        for seed in seeds:
            row, state = train_head(spec, data, seed=seed, steps=steps, batch_size=batch_size, lr=lr)
            path = out / "heads" / f"{spec.name}_seed{seed}.pt"
            torch.save({"spec": dataclasses.asdict(spec), "seed": seed, "hidden": data.hidden,
                        "fused_dim": data.fused_dim, "final_head": state, "val": row, "tag": cache.tag}, path)
            row["head_file"] = path.as_posix()
            rows.append(row)
            log.info("%s seed %d: val mean AUC %.4f (macro corrupted %.4f)", spec.name, seed,
                     row["val_mean_auc"], row["val_macro_corrupted_auc"])
    summary = []
    for spec in resolved:
        rs = [r for r in rows if r["head"] == spec.name]
        entry: dict[str, Any] = {"head": spec.name, "n_seeds": len(rs)}
        for key in ("val_mean_auc", "val_macro_corrupted_auc", "val_auc_clean"):
            v = np.array([r[key] for r in rs], dtype=np.float64)
            entry[f"{key}_mean"] = float(v.mean())
            entry[f"{key}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        summary.append(entry)
    _write_csv(out / "results.csv", rows)
    _write_csv(out / "summary.csv", summary)
    return {"rows": rows, "summary": summary, "steps": steps}


def select_best_head(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """M0 selection on validation only: best seed-mean ``val_mean_auc``, then its best seed."""
    by_head: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_head.setdefault(r["head"], []).append(r)
    if not by_head:
        raise ValueError("no ablation results")
    head = max(by_head, key=lambda h: (np.mean([r["val_mean_auc"] for r in by_head[h]]), h))
    best = max(by_head[head], key=lambda r: (r["val_mean_auc"], -r["seed"]))
    return {"head": head, "seed": best["seed"], "head_file": best["head_file"],
            "mean_val_auc": float(np.mean([r["val_mean_auc"] for r in by_head[head]])),
            "seed_val_auc": best["val_mean_auc"]}


# --------------------------------------------------------------------------- #
# Freeze + evaluate a cached-feature head (M0 / E1)
# --------------------------------------------------------------------------- #

def _load_head(path: Path) -> tuple[CachedHeads, dict[str, Any]]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    spec = HeadSpec(**blob["spec"])
    heads = CachedHeads(blob["hidden"], blob["fused_dim"], dataclasses.replace(spec, aux=False))
    heads.final_head.load_state_dict(blob["final_head"])
    return heads.to(require_cuda()).eval(), blob


def finalize_head_run(
    run_dir: str | os.PathLike, head_file: str | os.PathLike, cache: FeatureCache, *, fpr_target: float = 0.01,
) -> dict[str, Any]:
    """Create ``run_dir`` for a chosen head: export (final head only), threshold on clean Val-S reals, ``frozen.json``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "frozen.json").exists():
        raise RuntimeError(f"{run_dir} is already frozen; runs are immutable")
    heads, blob = _load_head(Path(head_file))
    ckpt = run_dir / "head.pt"
    torch.save({**blob, "spec": {**blob["spec"], "aux": False}}, ckpt)
    cfg = {"kind": "frozen_head", "head": blob["spec"], "seed": blob["seed"], "tag": cache.tag,
           "repo_id": cache.meta("val_s_clean")["repo_id"], "fpr_target": fpr_target}
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    _json_write({**cfg, "config_hash": cfg_hash}, run_dir / "config.json")

    x = torch.from_numpy(np.ascontiguousarray(cache.load("val_s_clean")))
    y = cache.labels("val_s_clean")
    prob = sigmoid(_predict(heads, x, torch.device("cuda")))
    thr = find_threshold_fpr(y, prob, fpr_target)
    return write_frozen(
        run_dir, checkpoint_path=ckpt, threshold=thr, manifest_hash=cache.meta("val_s_clean")["manifest_hash"],
        seed=blob["seed"], config_hash=cfg_hash,
        extra={"val_fpr_at_threshold": fpr_at_threshold(y, prob, thr), "val_n_real": int((y == 0).sum()),
               "fpr_target": fpr_target, "head": blob["spec"]["name"], "tag": cache.tag,
               "val_auc_clean": roc_auc(y, prob)},
    )


def evaluate_head_run(
    run_dir: str | os.PathLike,
    cache: FeatureCache,
    *,
    conditions: Sequence[str] | None = None,
    out_dir: str | os.PathLike | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Test evaluation of a frozen head from cached test features (``test_clean`` + ``test_s__*``).

    Raises ``RuntimeError`` if ``frozen.json`` is missing or hashes do not match.
    """
    run_dir = Path(run_dir)
    frozen = load_frozen(run_dir)
    ckpt = run_dir / frozen.get("checkpoint", "head.pt")
    if D.file_sha256(ckpt) != frozen["checkpoint_hash"]:
        raise RuntimeError(f"{ckpt} does not match the frozen checkpoint hash")
    if cache.meta("test_clean")["manifest_hash"] != frozen["manifest_hash"]:
        raise RuntimeError("feature cache was built from a different manifest than the frozen run")
    out = Path(out_dir) if out_dir is not None else run_dir.parent / "eval" / run_dir.name
    if (out / "metrics.json").exists() and not overwrite:
        raise RuntimeError(f"{out / 'metrics.json'} exists; test data is evaluated once per model")
    out.mkdir(parents=True, exist_ok=True)

    device = require_cuda()
    heads, _ = _load_head(ckpt)
    conds = list(conditions) if conditions is not None else list(C.ALL_EVAL_CONDITIONS)

    def run(name: str) -> tuple[np.ndarray, np.ndarray]:
        x = cache.load(name)
        return cache.labels(name), _predict(heads, torch.from_numpy(np.ascontiguousarray(x)), device)

    preds = {"clean": run("test_clean")}
    np.savez_compressed(out / "preds_clean.npz", logits=preds["clean"][1], labels=preds["clean"][0].astype(np.int8))
    for cond in conds:
        preds[cond] = run(f"test_s__{cond}")
        np.savez_compressed(out / f"preds_{cond}.npz", logits=preds[cond][1], labels=preds[cond][0].astype(np.int8))
    result = summarize_predictions(preds, frozen["threshold"])
    if conds:
        from .metrics import compute_binary_metrics

        clean_rel = cache.meta("test_clean")["rel_paths"]
        pos = {p: i for i, p in enumerate(clean_rel)}
        idx = np.array([pos[p] for p in cache.meta(f"test_s__{conds[0]}")["rel_paths"]], dtype=np.int64)
        y, lg = preds["clean"]
        result["conditions"]["clean_test_s"] = compute_binary_metrics(y[idx], sigmoid(lg[idx]), frozen["threshold"])
    result["frozen"] = frozen
    _json_write(result, out / "metrics.json")
    return result


# --------------------------------------------------------------------------- #
# Leakage check
# --------------------------------------------------------------------------- #

@torch.no_grad()
def leakage_check(
    pool_emb: np.ndarray,
    test_emb: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    *,
    chunk: int = 2048,
) -> dict[str, Any]:
    """Nearest-Pool-neighbour similarity per test image and AUC by similarity half.

    Embeddings are frozen final-layer CLS vectors (``[N, d]``, any float dtype). For every
    test image the cosine similarity to its nearest Pool image is computed (exact, chunked on
    the GPU). Test images are split at the median similarity: the ``n // 2`` most similar vs
    the rest; ``test_scores`` (any monotone model score for the same images, e.g. M0 logits)
    give the AUC on each half. Near-duplicate leakage would show as a markedly higher AUC on
    the similar half. Returns arrays ``nn_sim`` / ``nn_index`` plus the summary numbers.
    """
    device = require_cuda()
    y = np.asarray(y_test).reshape(-1)
    s = np.asarray(test_scores, dtype=np.float64).reshape(-1)
    if not (len(y) == len(s) == len(test_emb)):
        raise ValueError("test embeddings, labels and scores must have the same length")
    pool = torch.nn.functional.normalize(torch.from_numpy(np.ascontiguousarray(pool_emb)).to(device).float(), dim=1)
    sims = np.empty(len(test_emb), dtype=np.float32)
    nn_idx = np.empty(len(test_emb), dtype=np.int64)
    for i in range(0, len(test_emb), chunk):
        t = torch.nn.functional.normalize(
            torch.from_numpy(np.ascontiguousarray(test_emb[i : i + chunk])).to(device).float(), dim=1)
        best, arg = (t @ pool.T).max(dim=1)
        sims[i : i + chunk] = best.cpu().numpy()
        nn_idx[i : i + chunk] = arg.cpu().numpy()
    order = np.argsort(-sims, kind="stable")  # most similar first
    half = len(order) // 2
    similar, rest = order[:half], order[half:]
    return {
        "nn_sim": sims,
        "nn_index": nn_idx,
        "n_test": int(len(y)),
        "n_pool": int(pool.shape[0]),
        "median_sim": float(np.median(sims)),
        "mean_sim": float(sims.mean()),
        "max_sim": float(sims.max()),
        "n_most_similar": int(len(similar)),
        "auc_most_similar_half": roc_auc(y[similar], s[similar]),
        "auc_rest": roc_auc(y[rest], s[rest]),
        "auc_all": roc_auc(y, s),
    }


def leakage_from_cache(cache: FeatureCache, test_scores: np.ndarray) -> dict[str, Any]:
    """:func:`leakage_check` with Pool = ``pool_cls`` and test = final-layer CLS of ``test_clean``.

    ``test_scores`` must follow the ``test_clean`` row order (the order
    :func:`extract_and_cache` and :func:`evaluate_head_run` use).
    """
    d = cache.meta("test_clean")["hidden_size"]
    return leakage_check(cache.load("pool_cls"), cache.load("test_clean")[:, -1, :d],
                         cache.labels("test_clean"), test_scores)


# --------------------------------------------------------------------------- #
# CLI wrappers
# --------------------------------------------------------------------------- #

_EXTRACT_SETS = ("feature", "val_s", "val_s_corrupted", "pool_cls")
_HEAD_CACHE_SETS = (
    "feature_v0", "feature_v1", "feature_v2", "val_s_clean",
    *(f"val_s__{c}" for c in C.VAL_CORRUPTED_CONDITIONS),
)
_HEAD_ALIASES = {
    "h1": "H1", "h1_cls_final": "H1",
    "h2": "H2", "h2_mac_final": "H2",
    "h3": "H3", "h3_mac_4layer": "H3",
    "h4": "H4", "h4_mac_supcon": "H4",
    "h5": "H5", "h5_dropout0": "H5",
    "h6": "H6", "h6_clean_only": "H6",
}


def _feature_precision(cfg: dict) -> str:
    prec = (cfg.get("train") or {}).get("precision")
    if prec in AmpPrecision.MODES:
        return str(prec)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "bf16"
    return "fp16"


def _parse_only(only) -> list[str]:
    """``None`` means H1-H6. Accepts ``H2``, ``h2_mac_final``, a list, or a comma string."""
    if only is None:
        return list(HEAD_SPECS)
    items = only.split(",") if isinstance(only, str) else list(only)
    names: list[str] = []
    for item in items:
        key = str(item).strip().lower()
        if not key:
            continue
        if key not in _HEAD_ALIASES:
            raise ValueError(f"unknown head {item!r}; expected one of {sorted(_HEAD_ALIASES)}")
        if _HEAD_ALIASES[key] not in names:
            names.append(_HEAD_ALIASES[key])
    if not names:
        raise ValueError("only did not name any head")
    return names


def _parse_seeds(seeds) -> list[int]:
    """Default 42, 43, 44. Accepts a comma string, an int, or a list."""
    if seeds is None:
        return [42, 43, 44]
    if isinstance(seeds, str):
        parts = [p.strip() for p in seeds.split(",") if p.strip()]
        return [int(p) for p in parts]
    if isinstance(seeds, int) and not isinstance(seeds, bool):
        return [int(seeds)]
    return [int(s) for s in seeds]


def _cache_missing(cache: FeatureCache) -> list[str]:
    return [n for n in _HEAD_CACHE_SETS if not cache.has(n)]


def extract_features(cfg: dict, which: str) -> dict:
    """Cache frozen features for ``which`` in ``{"small", "base", "all"}``.

    Reads ``manifest_dedup.csv`` and ``subsets.json``. Extracts ``feature``, ``val_s``,
    ``val_s_corrupted`` and ``pool_cls`` only — test sets stay untouched until final
    evaluation. ``all`` runs small, then base. Returns ``{"tags", "cache_dirs"}``.
    """
    which = str(which).lower().strip()
    if which not in {"small", "base", "all"}:
        raise ValueError(f"which must be 'small', 'base' or 'all', got {which!r}")
    from .config import ConfigError, apply_generated

    try:
        cfg = apply_generated(cfg)  # probe fills precision and num_workers
    except ConfigError:
        pass
    data_dir = resolve_path(cfg, "data_dir")
    records = D.load_manifest(data_dir / "manifest_dedup.csv")
    subsets = D.load_subsets(data_dir / "subsets.json", records)
    sha = D.manifest_hash(records)
    train = cfg.get("train") or {}
    workers = train.get("num_workers")
    workers = 4 if workers is None else int(workers)
    batch_size = int((cfg.get("tier0") or {}).get("feature_batch_size", 64))
    precision = _feature_precision(cfg)
    seed = int(cfg.get("seed", 42))
    order = ["small", "base"] if which == "all" else [which]
    tags: list[str] = []
    dirs: list[str] = []
    for kind in order:
        repo = cfg["backbone"] if kind == "small" else cfg["base_backbone"]
        model = build_extraction_model(repo)
        cache = extract_and_cache(
            model, subsets, manifest_sha=sha,
            sets=_EXTRACT_SETS, cache_dir=cfg.get("cache_dir"), eval_cache_dir=cfg.get("cache_dir"),
            precision=precision, batch_size=batch_size, num_workers=workers, seed=seed,
        )
        tags.append(cache.tag)
        dirs.append(str(cache.dir))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"tags": tags, "cache_dirs": dirs}


def _leakage_summary(run_dir: Path, cache: FeatureCache) -> dict[str, Any]:
    """Leakage numbers for a frozen head. Large neighbour arrays are not written to JSON."""
    heads, _ = _load_head(run_dir / "head.pt")
    scores = _predict(
        heads, torch.from_numpy(np.ascontiguousarray(cache.load("test_clean"))), torch.device("cuda"),
    )
    report = leakage_from_cache(cache, scores)
    out: dict[str, Any] = {"status": "ok"}
    for key, val in report.items():
        if isinstance(val, np.ndarray):
            continue
        if isinstance(val, (np.floating, float)):
            out[key] = float(val)
        elif isinstance(val, (np.integer, int)):
            out[key] = int(val)
        else:
            out[key] = val
    return out


def run_tier0(cfg: dict, only, seeds) -> dict:
    """H1-H6 (or ``only``) on the small cache, freeze M0, and E1 when the base cache exists.

    Ablation CSVs go under ``runs/tier0/``. M0 is frozen at ``runs/tier0/m0`` and E1 at
    ``runs/tier0/e1`` (the experiment dirs the evaluate command checks). When ``test_clean``
    features are not cached, ``runs/tier0/leakage.json`` records a deferred status and test
    labels are not read.
    """
    specs = _parse_only(only)
    if seeds is None:
        seeds = (cfg.get("tier0") or {}).get("seeds")
    seed_list = _parse_seeds(seeds)
    if not seed_list:
        raise ValueError("seeds is empty")
    tier0_cfg = cfg.get("tier0") or {}
    epochs = float(tier0_cfg.get("epochs", 10.0))
    batch_size = int(tier0_cfg.get("batch_size", 512))
    lr = float(tier0_cfg.get("lr", 1e-3))
    fpr = float((cfg.get("eval") or {}).get("max_val_fpr", 0.01))
    cache_dir = cfg.get("cache_dir")

    small = FeatureCache(tag_for(cfg["backbone"]), cache_dir)
    missing = _cache_missing(small)
    if missing:
        raise FileNotFoundError(
            f"small feature cache is incomplete in {small.dir}; missing {missing}. "
            "Run extract before tier0."
        )
    m0_dir = experiment_dir(cfg, "m0")
    if (m0_dir / "frozen.json").is_file():
        raise RuntimeError(f"{m0_dir} is already frozen; tier-0 runs are immutable")

    tier0_dir = resolve_path(cfg, "runs_dir") / "tier0"
    ablation = run_head_ablations(
        small, tier0_dir, specs=specs, seeds=seed_list, epochs=epochs, batch_size=batch_size, lr=lr,
    )
    chosen = select_best_head(ablation["rows"])
    frozen_m0 = finalize_head_run(m0_dir, chosen["head_file"], small, fpr_target=fpr)

    base = FeatureCache(tag_for(cfg["base_backbone"]), cache_dir)
    base_missing = _cache_missing(base)
    e1_dir = experiment_dir(cfg, "e1")
    if not base_missing:
        if (e1_dir / "frozen.json").is_file():
            raise RuntimeError(f"{e1_dir} is already frozen; tier-0 runs are immutable")
        e1_ablation = run_head_ablations(
            base, tier0_dir / "e1_train", specs=[chosen["head"]], seeds=[42],
            epochs=epochs, batch_size=batch_size, lr=lr,
        )
        frozen_e1 = finalize_head_run(e1_dir, e1_ablation["rows"][0]["head_file"], base, fpr_target=fpr)
        e1_info: dict[str, Any] = {
            "status": "ok", "dir": str(e1_dir), "head": chosen["head"], "seed": 42, "frozen": frozen_e1,
        }
    else:
        e1_info = {
            "status": "missing",
            "reason": f"base feature cache incomplete in {base.dir}; missing {base_missing}",
        }
        log.info("E1 skipped: %s", e1_info["reason"])

    leak_path = tier0_dir / "leakage.json"
    if not small.has("test_clean"):
        # Do not read test labels. The check runs at final evaluation once features exist.
        leakage = {
            "status": "deferred",
            "reason": "test_clean features not cached; leakage runs at final evaluation",
        }
    elif not small.has("pool_cls"):
        raise FileNotFoundError(
            f"test_clean is cached in {small.dir} but pool_cls is missing; "
            "cannot run the leakage check"
        )
    else:
        leakage = _leakage_summary(m0_dir, small)
    _json_write(leakage, leak_path)

    return {
        "specs": specs,
        "seeds": seed_list,
        "steps": ablation["steps"],
        "summary": ablation["summary"],
        "m0": {**chosen, "dir": str(m0_dir), "frozen": frozen_m0},
        "e1": e1_info,
        "leakage": leakage,
        "tier0_dir": str(tier0_dir),
    }
