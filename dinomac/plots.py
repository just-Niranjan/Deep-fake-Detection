"""Figures for DINO-MAC Lite.

``make_figures`` and ``make_all_figures`` read result files and write
``<figures_dir>/<stem>.png`` (200 dpi) plus a CSV with the plotted values.
A figure whose source file is missing is skipped. Metrics are never invented.

``STAGE_PLAN_MIN`` is copied from ``dinomac.cli`` so this module does not import
the CLI (that import would cycle through ``plots``).
"""

from __future__ import annotations

import csv
import json
import logging
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import cycler  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import corruptions as C  # noqa: E402
from . import data as D  # noqa: E402
from .config import PROJECT_ROOT  # noqa: E402
from .metrics import ece_score, roc_auc, sigmoid, summarize_robustness  # noqa: E402
from .stats import paired_bootstrap_diff  # noqa: E402

log = logging.getLogger("dinomac.plots")

__all__ = [
    "make_figures",
    "make_all_figures",
    "f2_minus_f1_bootstrap",
    "latest_stage_records",
    "discover_eval",
    "robustness_from_metrics",
    "load_benchmark_records",
    "find_leakage_path",
    "find_doctor_path",
]

# Planned minutes per stage. Must stay identical to dinomac.cli.STAGE_PLAN_MIN.
STAGE_PLAN_MIN: dict[str, float] = {
    "probe": 7.5,
    "materialize": 12.5,
    "extract": 15.0,
    "tier0": 15.0,
    "train:f2_mac": 50.0,
    "train:f1_cls": 50.0,
    "evaluate": 17.5,
    "benchmark": 5.0,
    "report": 10.0,
}

# Okabe–Ito, colour-blind safe. Yellow is omitted for thin lines on white.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000"]
HEATMAP = LinearSegmentedColormap.from_list(
    "okabe_blue", ["#F7F7F7", "#56B4E9", "#0072B2", "#000000"]
)

DPI = 200
MIN_SIZE = (7.2, 4.6)
GROUPS = ("audit", "corruptions", "probe", "tier0", "leakage", "training", "evaluation", "cost")

SEEN_NAMES: tuple[str, ...] = tuple(C.SEEN_CONDITIONS)
UNSEEN_NAMES: tuple[str, ...] = tuple(C.UNSEEN_CONDITIONS)
EVAL_CONDITIONS: tuple[str, ...] = ("clean", *SEEN_NAMES, *UNSEEN_NAMES)

DISPLAY = {"m0": "M0", "e1": "E1", "f1_cls": "F1", "f2_mac": "F2", "f1": "F1", "f2": "F2"}
MODEL_ORDER = {"m0": 0, "e1": 1, "f1_cls": 2, "f1": 2, "f2_mac": 3, "f2": 3}
F2_NAMES = ("f2_mac", "f2")
F1_NAMES = ("f1_cls", "f1")
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42

_LAT_S_KEYS = (
    "median_batch1_latency_s",
    "median_latency_s",
    "batch1_median_latency_s",
    "batch1_median_s",
    "latency_median_s",
    "median_forward_latency_s",
    "median_forward_s",
)
_LAT_MS_KEYS = (
    "median_batch1_latency_ms",
    "median_latency_ms",
    "batch1_median_latency_ms",
    "latency_median_ms",
    "median_forward_latency_ms",
    "median_ms",
)
_VRAM_KEYS = (
    "peak_allocated_gib",
    "peak_vram_gib",
    "peak_memory_gib",
    "peak_reserved_gib",
    "max_memory_allocated_gib",
    "peak_allocated_gb",
    "peak_vram_gb",
)
_AUC_KEYS = ("macro_corrupted_auc", "seen_mean_auc", "macro_auc")
_NA_TOKENS = {"nan", "none", "null", "na", "n/a", "<na>", "-nan"}

_DEST = PROJECT_ROOT / "figures"
_BOOT_CACHE: dict[tuple, dict] = {}

plt.rcParams.update(
    {
        "axes.prop_cycle": cycler(color=PALETTE),
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# --------------------------------------------------------------------------- #
# Paths and small parsers
# --------------------------------------------------------------------------- #

def _path(cfg: Mapping[str, Any], key: str, default: str) -> Path:
    raw = cfg.get(key, default) if isinstance(cfg, Mapping) else default
    p = Path(str(raw))
    return p if p.is_absolute() else PROJECT_ROOT / p


def _set_dest(cfg: Mapping[str, Any]) -> None:
    global _DEST
    _DEST = _path(cfg, "figures_dir", "figures")


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        x = float(value)
        return x if math.isfinite(x) else None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in _NA_TOKENS:
            return None
        try:
            x = float(text)
        except ValueError:
            return None
        return x if math.isfinite(x) else None
    return None


def _csv_cell(value: Any) -> str | None:
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        x = float(value)
        if not math.isfinite(x):
            return None
        return format(x, ".10g")
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in _NA_TOKENS:
        return None
    return text


def _clean_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    if not rows:
        return []
    keys = list(rows[0].keys())
    cleaned: list[dict[str, str]] = []
    for row in rows:
        cells: dict[str, str] = {}
        ok = True
        for key in keys:
            if key not in row:
                ok = False
                break
            cell = _csv_cell(row[key])
            if cell is None:
                ok = False
                break
            cells[key] = cell
        if ok:
            cleaned.append(cells)
    return cleaned


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                item = json.loads(text)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _subplots(nrows: int = 1, ncols: int = 1, figsize: tuple[float, float] = MIN_SIZE):
    width = max(float(figsize[0]), MIN_SIZE[0])
    height = max(float(figsize[1]), MIN_SIZE[1])
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width, height), constrained_layout=True, squeeze=False
    )
    return fig, axes


def _legend(ax, count: int) -> None:
    if count > 1:
        ax.legend(fontsize=8, ncol=2 if count > 4 else 1)


def _save(fig, stem: str, rows: Sequence[Mapping[str, Any]]) -> Path | None:
    """Write ``figures/<stem>.png`` and ``.csv``. Returns the PNG path, or None if there is nothing to save."""
    try:
        cleaned = _clean_rows(rows)
        if not cleaned:
            log.info("skip %s: no complete rows (missing values are omitted, not filled)", stem)
            return None
        _DEST.mkdir(parents=True, exist_ok=True)
        png = _DEST / f"{stem}.png"
        csv_path = _DEST / f"{stem}.csv"
        fig.savefig(png, dpi=DPI, format="png")
        with open(csv_path, "w", encoding="utf-8", newline="\n") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cleaned[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(cleaned)
        log.info("wrote %s and %s (%d rows)", png.name, csv_path.name, len(cleaned))
        return png
    finally:
        if plt.fignum_exists(fig.number):
            plt.close(fig)


def _safe(stem: str, fn, cfg: Mapping[str, Any]) -> list[Path]:
    try:
        path = fn(cfg)
    except Exception as exc:  # one bad file must not abort the remaining figures
        log.info("skip %s: %s: %s", stem, type(exc).__name__, exc)
        plt.close("all")
        return []
    return [path] if path is not None else []


def _series_style(index: int) -> dict[str, Any]:
    return {
        "color": PALETTE[index % len(PALETTE)],
        "linestyle": ("-", "--", ":", "-.")[(index // len(PALETTE)) % 4],
    }


# --------------------------------------------------------------------------- #
# Result discovery (also used by dinomac.report)
# --------------------------------------------------------------------------- #

def latest_stage_records(cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Last ``logs/stage_times.jsonl`` object per stage. Empty if the file is absent."""
    path = _path(cfg, "logs_dir", "logs") / "stage_times.jsonl"
    if not path.is_file():
        return {}
    try:
        rows = _read_jsonl(path)
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        log.info("skip stage times: %s", exc)
        return {}
    last: dict[str, dict[str, Any]] = {}
    for row in rows:
        stage = row.get("stage")
        if isinstance(stage, str) and stage:
            last[stage] = row
    return last


def discover_eval(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``runs/**/metrics.json`` bundles. ``runs/eval/<model>/`` wins when a name is duplicated."""
    runs = _path(cfg, "runs_dir", "runs")
    if not runs.is_dir():
        return []
    found: dict[str, Path] = {}

    def _rank(path: Path) -> tuple[int, int]:
        return (0 if path.parent.parent.name == "eval" else 1, len(path.parts))

    for path in sorted(runs.rglob("metrics.json")):
        name = path.parent.name
        prev = found.get(name)
        if prev is None or _rank(path) < _rank(prev):
            found[name] = path
    bundles: list[dict[str, Any]] = []
    for name, path in found.items():
        try:
            metrics = _read_json(path)
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            log.info("skip metrics %s: %s", path, exc)
            continue
        if not isinstance(metrics, dict):
            log.info("skip metrics %s: not a JSON object", path)
            continue
        bundles.append(
            {
                "model": name,
                "display": DISPLAY.get(name, name),
                "metrics_path": path,
                "pred_dir": path.parent,
                "metrics": metrics,
            }
        )
    bundles.sort(key=lambda b: (MODEL_ORDER.get(b["model"], 50), b["model"]))
    return bundles


def _pick_model(bundles: Sequence[Mapping[str, Any]], names: Sequence[str]) -> Mapping[str, Any] | None:
    by_name = {b["model"]: b for b in bundles}
    for name in names:
        if name in by_name:
            return by_name[name]
    return None


def _condition_aucs(metrics: Mapping[str, Any]) -> dict[str, float]:
    conds = metrics.get("conditions")
    aucs: dict[str, float] = {}
    if not isinstance(conds, dict):
        return aucs
    for name, blob in conds.items():
        if isinstance(blob, dict):
            value = _finite(blob.get("roc_auc"))
            if value is not None:
                aucs[str(name)] = value
    return aucs


def robustness_from_metrics(metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    """Summary numbers stored in ``metrics.json``, filled from per-condition AUCs when a key is absent."""
    if not isinstance(metrics, Mapping):
        return None
    summary = metrics.get("summary") if isinstance(metrics.get("summary"), dict) else {}
    out: dict[str, Any] = {}
    for key in (
        "clean_auc",
        "seen_mean_auc",
        "seen_worst_auc",
        "seen_gap",
        "unseen_mean_auc",
        "unseen_worst_auc",
        "unseen_gap",
        "clean_fpr_at_frozen_threshold",
        "clean_recall_at_frozen_threshold",
    ):
        value = _finite(summary.get(key))
        if value is not None:
            out[key] = value
    for key in ("seen_worst_condition", "unseen_worst_condition"):
        text = summary.get(key)
        if isinstance(text, str) and text.strip() and text.strip().lower() not in _NA_TOKENS:
            out[key] = text.strip()
    aucs = _condition_aucs(metrics)
    if "clean" in aucs and all(name in aucs for name in SEEN_NAMES):
        if all(name in aucs for name in UNSEEN_NAMES):
            computed = summarize_robustness(aucs, list(SEEN_NAMES), list(UNSEEN_NAMES))
        else:
            computed = summarize_robustness(aucs, list(SEEN_NAMES), [])
        for key, value in computed.items():
            out.setdefault(key, value)
    if "clean_fpr_at_frozen_threshold" not in out:
        clean = (metrics.get("conditions") or {}).get("clean") if isinstance(metrics.get("conditions"), dict) else None
        if isinstance(clean, dict):
            fpr = _finite(clean.get("fpr"))
            if fpr is not None:
                out["clean_fpr_at_frozen_threshold"] = fpr
    return out or None


def load_preds(directory: Path, condition: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Labels and final-head logits from ``preds_<condition>.npz``."""
    path = directory / f"preds_{condition}.npz"
    if not path.is_file():
        return None
    with np.load(path) as blob:
        if "labels" not in blob.files or "logits" not in blob.files:
            return None
        labels = np.asarray(blob["labels"]).reshape(-1).copy()
        logits = np.asarray(blob["logits"], dtype=np.float64).reshape(-1).copy()
    if labels.shape[0] != logits.shape[0] or labels.shape[0] == 0 or not np.isfinite(logits).all():
        return None
    return labels, logits


def _pred_signature(bundles: Sequence[Mapping[str, Any]], conditions: Sequence[str]) -> tuple | None:
    stats = []
    for bundle in bundles:
        for condition in conditions:
            path = Path(bundle["pred_dir"]) / f"preds_{condition}.npz"
            if not path.is_file():
                return None
            st = path.stat()
            stats.append((str(path), st.st_mtime_ns, st.st_size))
    return tuple(stats)


def f2_minus_f1_bootstrap(cfg: Mapping[str, Any]) -> dict | None:
    """Paired bootstrap of F2 minus F1 macro corrupted AUC on the 15 seen conditions.

    Uses :func:`dinomac.stats.paired_bootstrap_diff` with 1000 resamples and seed 42.
    Returns None when either model's predictions are missing or the labels do not pair.
    The returned dict includes ``samples`` (the resample distribution).
    """
    bundles = discover_eval(cfg)
    f2 = _pick_model(bundles, F2_NAMES)
    f1 = _pick_model(bundles, F1_NAMES)
    if f2 is None or f1 is None:
        log.info("skip F2-F1 bootstrap: f2_mac and f1_cls predictions are not both present")
        return None
    signature = _pred_signature((f2, f1), SEEN_NAMES)
    if signature is None:
        log.info("skip F2-F1 bootstrap: a seen-condition preds_*.npz file is missing")
        return None
    cached = _BOOT_CACHE.get(signature)
    if cached is not None:
        return cached
    scores_a: dict[str, np.ndarray] = {}
    scores_b: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    for condition in SEEN_NAMES:
        left = load_preds(Path(f2["pred_dir"]), condition)
        right = load_preds(Path(f1["pred_dir"]), condition)
        if left is None or right is None:
            log.info("skip F2-F1 bootstrap: unreadable predictions for %s", condition)
            return None
        y_a, s_a = left
        y_b, s_b = right
        if y_a.shape != y_b.shape or s_a.shape != s_b.shape or not np.array_equal(y_a, y_b):
            log.info("skip F2-F1 bootstrap: F1 and F2 labels do not match on %s", condition)
            return None
        scores_a[condition] = s_a
        scores_b[condition] = s_b
        labels[condition] = y_a
    result = paired_bootstrap_diff(
        scores_a,
        scores_b,
        labels,
        metric_fn=roc_auc,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=0.95,
        return_samples=True,
    )
    _BOOT_CACHE[signature] = result
    return result


def bootstrap_auc_band(labels: np.ndarray, scores: np.ndarray, seed: int = BOOTSTRAP_SEED) -> dict[str, float] | None:
    """Percentile interval of ROC-AUC. Same rank statistic as :func:`dinomac.metrics.roc_auc`."""
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape[0] != s.shape[0] or y.shape[0] == 0:
        return None
    point = roc_auc(y, s)
    if not math.isfinite(point):
        return None
    rng = np.random.default_rng(seed)
    n = int(y.shape[0])
    chunks: list[np.ndarray] = []
    left = BOOTSTRAP_RESAMPLES
    while left:
        width = min(100, left)
        idx = rng.integers(0, n, size=(width, n))
        yy = y[idx]
        ss = s[idx]
        try:
            ranks = rankdata(ss, axis=1)
        except TypeError:
            ranks = np.vstack([rankdata(row) for row in ss])
        positive = yy == 1
        n_pos = positive.sum(axis=1).astype(np.float64)
        n_neg = float(n) - n_pos
        rank_sum = (ranks * positive).sum(axis=1)
        ok = (n_pos > 0) & (n_neg > 0)
        auc = np.full(width, np.nan, dtype=np.float64)
        auc[ok] = (rank_sum[ok] - n_pos[ok] * (n_pos[ok] + 1.0) / 2.0) / (n_pos[ok] * n_neg[ok])
        chunks.append(auc)
        left -= width
    samples = np.concatenate(chunks)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return None
    alpha = (1.0 - 0.95) / 2.0 * 100.0
    return {
        "auc": float(point),
        "ci_low": float(np.percentile(samples, alpha)),
        "ci_high": float(np.percentile(samples, 100.0 - alpha)),
        "n_resamples": float(samples.size),
    }


def _latency_seconds(blob: Mapping[str, Any]) -> float | None:
    for key in _LAT_S_KEYS:
        value = _finite(blob.get(key))
        if value is not None:
            return value
    for key in _LAT_MS_KEYS:
        value = _finite(blob.get(key))
        if value is not None:
            return value / 1000.0
    for key, raw in blob.items():
        name = str(key).lower()
        if "median" in name and ("latenc" in name or "batch" in name):
            value = _finite(raw)
            if value is None:
                continue
            if name.endswith("ms") or "_ms" in name:
                return value / 1000.0
            return value
    return None


def _first_key(blob: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        value = _finite(blob.get(key))
        if value is not None:
            return value
    return None


def _backbone_class(model: str, blob: Mapping[str, Any]) -> str:
    text = " ".join(str(blob.get(key, "")) for key in ("backbone", "size", "model_size", "variant", "repo_id")).lower()
    name = model.lower()
    if any(token in text for token in ("vitb", "vit-b")) or (
        "base" in text and "small" not in text and "vits" not in text
    ):
        return "base"
    if any(token in text for token in ("vits", "vit-s", "small")):
        return "small"
    if name in {"e1", "base"} or "base" in name:
        return "base"
    if name in {"m0", "f1", "f2", "f1_cls", "f2_mac", "small"} or name.startswith("h"):
        return "small"
    return "unknown"


def _consider_latency(records: list[dict[str, Any]], model: str, blob: Mapping[str, Any], precision: str) -> None:
    # engine.benchmark writes latency_ms[precision].median_ms and peak_memory_allocated_bytes.
    nested = blob.get("latency_ms")
    if isinstance(nested, dict):
        peak_bytes = blob.get("peak_memory_allocated_bytes")
        peak = float(peak_bytes) / (1024 ** 3) if isinstance(peak_bytes, (int, float)) else None
        added = False
        for prec, block in nested.items():
            if not isinstance(block, dict):
                continue
            median = _finite(block.get("median_ms"))
            if median is None:
                continue
            records.append(
                {
                    "model": model,
                    "precision": str(prec),
                    "latency_s": median / 1000.0,
                    "peak_vram_gib": peak,
                    "macro_auc": _first_key(blob, _AUC_KEYS),
                    "backbone": _backbone_class(model, blob),
                }
            )
            added = True
        if added:
            return
    latency = _latency_seconds(blob)
    if latency is None:
        for key, value in blob.items():
            if isinstance(value, dict) and _latency_seconds(value) is not None:
                _consider_latency(records, model, value, str(key))
        return
    own_precision = blob.get("precision")
    precision_text = precision.strip() or (str(own_precision).strip() if own_precision not in (None, "") else "")
    if not precision_text or precision_text.lower() in _NA_TOKENS:
        precision_text = "unspecified"
    records.append(
        {
            "model": model,
            "precision": precision_text,
            "latency_s": latency,
            "peak_vram_gib": _first_key(blob, _VRAM_KEYS),
            "macro_auc": _first_key(blob, _AUC_KEYS),
            "backbone": _backbone_class(model, blob),
        }
    )


def _latency_records_from(obj: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(obj, list):
        for index, item in enumerate(obj):
            if isinstance(item, dict):
                model = str(item.get("model") or item.get("name") or item.get("id") or f"item{index}")
                _consider_latency(records, model, item, str(item.get("precision") or ""))
        return records
    if not isinstance(obj, dict):
        return records
    inner = None
    for key in ("models", "results", "benchmarks"):
        if isinstance(obj.get(key), (dict, list)):
            inner = obj[key]
            break
    if isinstance(inner, list):
        return _latency_records_from(inner)
    if isinstance(inner, dict):
        for model, blob in inner.items():
            if isinstance(blob, dict):
                _consider_latency(records, str(model), blob, str(blob.get("precision") or ""))
        return records
    if _latency_seconds(obj) is not None:
        _consider_latency(records, str(obj.get("model") or "model"), obj, str(obj.get("precision") or ""))
        return records
    for model, blob in obj.items():
        if isinstance(blob, dict) and model not in {"environment", "settings", "frozen", "summary"}:
            _consider_latency(records, str(model), blob, str(blob.get("precision") or ""))
    return records


def find_benchmark_path(cfg: Mapping[str, Any]) -> Path | None:
    runs = _path(cfg, "runs_dir", "runs")
    for relative in (Path("eval") / "benchmark.json", Path("benchmark.json")):
        path = runs / relative
        if path.is_file():
            return path
    if not runs.is_dir():
        return None
    found = sorted(runs.rglob("benchmark.json"))
    return found[0] if found else None


def load_benchmark_records(cfg: Mapping[str, Any]) -> tuple[Path | None, list[dict[str, Any]]]:
    path = find_benchmark_path(cfg)
    if path is None:
        return None, []
    try:
        payload = _read_json(path)
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        log.info("skip benchmark %s: %s", path, exc)
        return path, []
    return path, _latency_records_from(payload)


def find_leakage_path(cfg: Mapping[str, Any]) -> Path | None:
    runs = _path(cfg, "runs_dir", "runs")
    for relative in (Path("tier0") / "leakage.json", Path("leakage.json")):
        path = runs / relative
        if path.is_file():
            return path
    if not runs.is_dir():
        return None
    found = sorted(runs.rglob("*leakage*.json"))
    return found[0] if found else None


def find_doctor_path(cfg: Mapping[str, Any]) -> Path | None:
    candidates = [
        _path(cfg, "logs_dir", "logs") / "doctor.json",
        _path(cfg, "runs_dir", "runs") / "doctor.json",
        PROJECT_ROOT / "logs" / "doctor.json",
        PROJECT_ROOT / "runs" / "doctor.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _family_grid() -> list[tuple[str, list[tuple[int, str]]]]:
    families: dict[str, list[tuple[int, str]]] = {}
    for name, cond in C.SEEN_CONDITIONS.items():
        if cond.severity is None:
            continue
        families.setdefault(cond.family, []).append((int(cond.severity), name))
    return [(family, sorted(pairs)) for family, pairs in families.items()]


def _manifest(cfg: Mapping[str, Any]) -> tuple[list[D.ImageRecord], Path] | None:
    data_dir = _path(cfg, "data_dir", "data")
    for name in ("manifest_dedup.csv", "manifest.csv"):
        path = data_dir / name
        if not path.is_file():
            continue
        try:
            return D.load_manifest(path), path
        except (OSError, ValueError, UnicodeError) as exc:
            log.info("skip manifest %s: %s", path, exc)
    return None


def _load_audit(cfg: Mapping[str, Any]) -> tuple[dict, Path] | None:
    path = _path(cfg, "data_dir", "data") / "audit.json"
    if not path.is_file():
        return None
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a JSON object")
    return payload, path


def _tier0_tables(cfg: Mapping[str, Any]) -> tuple[Path | None, Path | None]:
    runs = _path(cfg, "runs_dir", "runs")
    summary = results = None
    direct_summary = runs / "tier0" / "summary.csv"
    direct_results = runs / "tier0" / "results.csv"
    if direct_summary.is_file():
        summary = direct_summary
    if direct_results.is_file():
        results = direct_results
    if summary is None and runs.is_dir():
        for path in sorted(runs.rglob("summary.csv")):
            try:
                header = _read_csv(path)
            except (OSError, UnicodeError, csv.Error):
                continue
            if header and "head" in header[0] and any("macro_corrupted" in key for key in header[0]):
                summary = path
                break
    if results is None and runs.is_dir():
        for path in sorted(runs.rglob("results.csv")):
            try:
                header = _read_csv(path)
            except (OSError, UnicodeError, csv.Error):
                continue
            if header and "head" in header[0] and "val_macro_corrupted_auc" in header[0]:
                results = path
                break
    return summary, results


def _head_sort(name: str) -> tuple[int, str]:
    digits = "".join(ch for ch in name if ch.isdigit())
    return (int(digits) if digits else 99, name)


# --------------------------------------------------------------------------- #
# Figure 1–2: audit
# --------------------------------------------------------------------------- #

def _fig01(cfg: Mapping[str, Any]) -> Path | None:
    loaded = _load_audit(cfg)
    if loaded is None:
        log.info("skip fig01_data_audit: data/audit.json is missing")
        return None
    audit, _path_audit = loaded
    fig, axes = _subplots(1, 3, figsize=(12.6, 5.2))
    rows: list[dict[str, Any]] = []
    raw = audit.get("raw_counts") if isinstance(audit.get("raw_counts"), dict) else {}
    dedup = audit.get("dedup") if isinstance(audit.get("dedup"), dict) else {}
    kept = dedup.get("kept_counts") if isinstance(dedup.get("kept_counts"), dict) else {}
    categories: list[str] = []
    raw_vals: list[float | None] = []
    kept_vals: list[float | None] = []
    for split in ("train", "val", "test"):
        for label in ("real", "fake"):
            raw_n = _finite((raw.get(split) or {}).get(label)) if isinstance(raw.get(split), dict) else None
            kept_n = _finite((kept.get(split) or {}).get(label)) if isinstance(kept.get(split), dict) else None
            if raw_n is None and kept_n is None:
                continue
            categories.append(f"{split}/{label}")
            raw_vals.append(raw_n)
            kept_vals.append(kept_n)
            if raw_n is not None:
                rows.append({"panel": "counts", "series": "raw", "category": f"{split}/{label}", "value": raw_n})
            if kept_n is not None:
                rows.append({"panel": "counts", "series": "kept", "category": f"{split}/{label}", "value": kept_n})
    ax = axes[0, 0]
    if categories:
        x = np.arange(len(categories))
        width = 0.38
        raw_idx = [i for i, v in enumerate(raw_vals) if v is not None]
        kept_idx = [i for i, v in enumerate(kept_vals) if v is not None]
        both = bool(raw_idx) and bool(kept_idx)
        series = 0
        if raw_idx:
            ax.bar(x[raw_idx] - (width / 2 if both else 0.0), [raw_vals[i] for i in raw_idx], width if both else 0.6,
                   label="raw manifest", color=PALETTE[0])
            series += 1
        if kept_idx:
            ax.bar(x[kept_idx] + (width / 2 if both else 0.0), [kept_vals[i] for i in kept_idx], width if both else 0.6,
                   label="kept after dedup", color=PALETTE[1])
            series += 1
        ax.set_xticks(x, categories, rotation=40, ha="right")
        _legend(ax, series)
    ax.set_title("Images per split and class")
    ax.set_xlabel("split / class")
    ax.set_ylabel("images")

    ax = axes[0, 1]
    reasons = dedup.get("exclusions_by_reason") if isinstance(dedup.get("exclusions_by_reason"), dict) else {}
    reason_items = [(str(k), _finite(v)) for k, v in reasons.items()]
    reason_items = [(k, v) for k, v in reason_items if v is not None]
    if not reason_items and _finite(dedup.get("n_excluded")) is not None:
        reason_items = [("n_excluded", float(dedup["n_excluded"]))]
    if reason_items:
        ax.bar([k for k, _ in reason_items], [v for _, v in reason_items], color=PALETTE[2])
        for key, value in reason_items:
            rows.append({"panel": "exclusions", "series": "excluded", "category": key, "value": value})
    ax.set_title("Duplicates removed")
    ax.set_xlabel("exclusion reason")
    ax.set_ylabel("images")
    ax.tick_params(axis="x", rotation=30)

    ax = axes[0, 2]
    dist = audit.get("native_size_distribution") if isinstance(audit.get("native_size_distribution"), dict) else {}
    widths: list[float] = []
    weights: list[float] = []
    for sizes in dist.values():
        if not isinstance(sizes, dict):
            continue
        for key, count in sizes.items():
            text = str(key).lower().replace(" ", "")
            if "x" not in text:
                continue
            width_px = _finite(text.split("x", 1)[0])
            n = _finite(count)
            if width_px is None or n is None:
                continue
            widths.append(width_px)
            weights.append(n)
    if widths:
        arr = np.asarray(widths, dtype=np.float64)
        wts = np.asarray(weights, dtype=np.float64)
        if np.unique(arr).size == 1:
            center = float(arr[0])
            edges = np.array([center - 0.5, center + 0.5])
            counts = np.array([wts.sum()])
        else:
            counts, edges = np.histogram(arr, bins=min(20, int(np.unique(arr).size)), weights=wts)
        centers = (edges[:-1] + edges[1:]) / 2.0
        ax.bar(centers, counts, width=np.diff(edges) * 0.9, color=PALETTE[0], align="center")
        for left, right, count in zip(edges[:-1], edges[1:], counts):
            rows.append(
                {
                    "panel": "native_width",
                    "series": "histogram",
                    "category": f"{float(left):.4g}:{float(right):.4g}",
                    "value": float(count),
                }
            )
    ax.set_title("Native image width")
    ax.set_xlabel("width (pixels)")
    ax.set_ylabel("images")
    fig.suptitle("Data audit: class counts, duplicates removed, native widths")
    if not rows:
        plt.close(fig)
        log.info("skip fig01_data_audit: audit.json has no counts or sizes")
        return None
    return _save(fig, "fig01_data_audit", rows)


def _open_rgb(path: str) -> np.ndarray | None:
    try:
        return D.center_crop(D.load_rgb(path))
    except (OSError, ValueError) as exc:
        log.info("skip image %s: %s", path, exc)
        return None


def _fig02(cfg: Mapping[str, Any]) -> Path | None:
    loaded = _manifest(cfg)
    if loaded is None:
        log.info("skip fig02_sample_grid: no manifest csv")
        return None
    records, _manifest_path = loaded
    seed = int(cfg.get("seed", 42) or 42)
    rng = np.random.default_rng(seed)
    chosen: dict[int, list[D.ImageRecord]] = {0: [], 1: []}
    by_label = {0: [r for r in records if r.split == "train" and r.label == 0],
                1: [r for r in records if r.split == "train" and r.label == 1]}
    for label, pool in by_label.items():
        if not pool:
            continue
        order = rng.permutation(len(pool))
        for index in order[:40]:
            rec = pool[int(index)]
            if _open_rgb(rec.path) is not None:
                chosen[label].append(rec)
            if len(chosen[label]) == 6:
                break
    if not chosen[0] and not chosen[1]:
        log.info("skip fig02_sample_grid: no readable train images")
        return None
    n_cols = max(len(chosen[0]), len(chosen[1]), 1)
    fig, axes = _subplots(2, n_cols, figsize=(2.15 * n_cols + 1.2, 6.2))
    rows: list[dict[str, Any]] = []
    for row, label in enumerate((0, 1)):
        name = "real" if label == 0 else "fake"
        for col in range(n_cols):
            ax = axes[row, col]
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            if col >= len(chosen[label]):
                ax.axis("off")
                continue
            rec = chosen[label][col]
            image = _open_rgb(rec.path)
            if image is None:
                ax.axis("off")
                continue
            ax.imshow(image, interpolation="nearest")
            ax.set_title(f"{name} {col + 1}", fontsize=9)
            if col == 0:
                ax.set_ylabel("pixel row")
            if row == 1:
                ax.set_xlabel("pixel column")
            rows.append(
                {
                    "seed": seed,
                    "split": rec.split,
                    "label": name,
                    "label_code": rec.label,
                    "rel_path": rec.rel_path,
                    "width_px": rec.width,
                    "height_px": rec.height,
                    "sha256": rec.hash,
                }
            )
    fig.suptitle("Train-split samples after the eval center crop (224 px)")
    fig.supxlabel("pixel column")
    fig.supylabel("pixel row")
    return _save(fig, "fig02_sample_grid", rows)


# --------------------------------------------------------------------------- #
# Figure 3: corruptions
# --------------------------------------------------------------------------- #

def _param_text(ops: tuple) -> str:
    parts = []
    for op, param in ops:
        if isinstance(param, tuple):
            parts.append(op + "=" + ",".join(str(x) for x in param))
        else:
            parts.append(f"{op}={param}")
    return ";".join(parts) if parts else "identity"


def _fig03(cfg: Mapping[str, Any]) -> Path | None:
    loaded = _manifest(cfg)
    if loaded is None:
        log.info("skip fig03_corruption_gallery: no manifest csv")
        return None
    records, _manifest_path = loaded
    source = None
    image = None
    for rec in records:
        if rec.split != "train":
            continue
        try:
            image = D.load_rgb(rec.path)
        except (OSError, ValueError) as exc:
            log.info("skip image %s: %s", rec.path, exc)
            continue
        source = rec
        break
    if source is None or image is None:
        log.info("skip fig03_corruption_gallery: no readable train image")
        return None
    panels: list[tuple[str, str, str, str, np.ndarray]] = []
    clean = D.center_crop(C.apply_condition("clean", image, C.condition_seed(source.hash, "clean")))
    panels.append(("clean", "clean", "clean", "0", clean))
    for name, cond in C.SEEN_CONDITIONS.items():
        rendered = D.render_eval_image(source.path, source.hash, name)
        severity = "unseen" if cond.severity is None else str(int(cond.severity))
        panels.append((name, "seen", cond.family, severity, rendered))
    for name, cond in C.UNSEEN_CONDITIONS.items():
        rendered = D.render_eval_image(source.path, source.hash, name)
        panels.append((name, "unseen", cond.family, "unseen", rendered))
    ncols = 5
    nrows = int(math.ceil(len(panels) / ncols))
    fig, axes = _subplots(nrows, ncols, figsize=(13.2, 2.35 * nrows + 0.8))
    rows = []
    for index, (name, group, family, severity, rendered) in enumerate(panels):
        ax = axes[index // ncols, index % ncols]
        ax.grid(False)
        ax.imshow(rendered, interpolation="nearest")
        ax.set_title(name, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        if index % ncols == 0:
            ax.set_ylabel("pixel row")
        if index // ncols == nrows - 1:
            ax.set_xlabel("pixel column")
        if group == "clean":
            params = "identity"
        elif group == "seen":
            params = _param_text(C.SEEN_CONDITIONS[name].ops)
        else:
            params = _param_text(C.UNSEEN_CONDITIONS[name].ops)
        rows.append(
            {
                "condition": name,
                "group": group,
                "family": family,
                "severity": severity,
                "parameters": params,
                "source_rel_path": source.rel_path,
                "sha256": source.hash,
            }
        )
    for index in range(len(panels), nrows * ncols):
        axes[index // ncols, index % ncols].axis("off")
    fig.suptitle("One train image under clean, 15 seen conditions, and 4 unseen conditions")
    return _save(fig, "fig03_corruption_gallery", rows)


# --------------------------------------------------------------------------- #
# Figure 4–5: probe
# --------------------------------------------------------------------------- #

def _throughput_rows(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    probe_dir = _path(cfg, "runs_dir", "runs") / "probe"
    path = probe_dir / "probe.json"
    if path.is_file():
        payload = _read_json(path)
        rows = payload.get("throughput") if isinstance(payload, dict) else None
        if isinstance(rows, list) and rows:
            return [r for r in rows if isinstance(r, dict)]
    csv_path = probe_dir / "throughput.csv"
    if csv_path.is_file():
        return list(_read_csv(csv_path))
    return []


def _fig04(cfg: Mapping[str, Any]) -> Path | None:
    raw = _throughput_rows(cfg)
    if not raw:
        log.info("skip fig04_probe_throughput: runs/probe throughput rows are missing")
        return None
    points: list[dict[str, float]] = []
    for row in raw:
        mb = _finite(row.get("microbatch"))
        if mb is None:
            continue
        item = {"microbatch": mb}
        for key in ("fwd_ips", "fwdbwd_ips", "peak_reserved_gib", "peak_allocated_gib"):
            value = _finite(row.get(key))
            if value is not None:
                item[key] = value
        if len(item) > 1:
            points.append(item)
    if not points:
        log.info("skip fig04_probe_throughput: no finite throughput values")
        return None
    points.sort(key=lambda r: r["microbatch"])
    fig, axes = _subplots(1, 2, figsize=(11.2, 5.0))
    rows: list[dict[str, Any]] = []
    ax = axes[0, 0]
    series = 0
    for key, label in (("fwd_ips", "forward"), ("fwdbwd_ips", "forward + backward")):
        xs = [p["microbatch"] for p in points if key in p]
        ys = [p[key] for p in points if key in p]
        if not xs:
            continue
        ax.plot(xs, ys, marker="o", label=label, **_series_style(series))
        series += 1
        for x, y in zip(xs, ys):
            rows.append({"microbatch": x, "series": f"{key}_images_per_s", "value": y})
    _legend(ax, series)
    ax.set_title("Throughput versus microbatch")
    ax.set_xlabel("microbatch (images)")
    ax.set_ylabel("throughput (images/s)")

    ax = axes[0, 1]
    series = 0
    for key, label in (("peak_reserved_gib", "peak reserved"), ("peak_allocated_gib", "peak allocated")):
        xs = [p["microbatch"] for p in points if key in p]
        ys = [p[key] for p in points if key in p]
        if not xs:
            continue
        ax.plot(xs, ys, marker="o", label=label, **_series_style(series))
        series += 1
        for x, y in zip(xs, ys):
            rows.append({"microbatch": x, "series": key, "value": y})
    _legend(ax, series)
    ax.set_title("Peak VRAM versus microbatch")
    ax.set_xlabel("microbatch (images)")
    ax.set_ylabel("peak VRAM (GiB)")
    fig.suptitle("Probe: images/s and peak VRAM versus microbatch")
    return _save(fig, "fig04_probe_throughput", rows)


def _sustained_rows(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    probe_dir = _path(cfg, "runs_dir", "runs") / "probe"
    csv_path = probe_dir / "sustained.csv"
    if csv_path.is_file():
        return list(_read_csv(csv_path))
    path = probe_dir / "probe.json"
    if path.is_file():
        payload = _read_json(path)
        sustained = payload.get("sustained") if isinstance(payload, dict) else None
        series = sustained.get("series") if isinstance(sustained, dict) else None
        if isinstance(series, list):
            return [r for r in series if isinstance(r, dict)]
    return []


def _fig05(cfg: Mapping[str, Any]) -> Path | None:
    raw = _sustained_rows(cfg)
    if not raw:
        log.info("skip fig05_sustained_run: runs/probe/sustained.csv is missing")
        return None
    parsed: list[dict[str, Any]] = []
    for row in raw:
        item: dict[str, Any] = {}
        for key in ("t_s", "window_ips", "images_cum", "clocks_sm", "temperature_gpu", "power_draw"):
            value = _finite(row.get(key))
            if value is not None:
                item[key] = value
        if "t_s" in item:
            parsed.append(item)
    parsed.sort(key=lambda r: r["t_s"])
    if len(parsed) >= 2 and not any("window_ips" in r for r in parsed) and all("images_cum" in r for r in parsed):
        for prev, cur in zip(parsed, parsed[1:]):
            dt = cur["t_s"] - prev["t_s"]
            if dt > 0:
                cur["window_ips"] = (cur["images_cum"] - prev["images_cum"]) / dt
    metrics = [
        ("window_ips", "throughput (images/s)", "Throughput"),
        ("clocks_sm", "SM clock (MHz)", "GPU SM clock"),
        ("temperature_gpu", "GPU temperature (°C)", "GPU temperature"),
        ("power_draw", "power draw (W)", "GPU power"),
    ]
    available = [spec for spec in metrics if any(spec[0] in r for r in parsed)]
    if not available:
        log.info("skip fig05_sustained_run: telemetry columns are empty")
        return None
    fig, axes = _subplots(len(available), 1, figsize=(9.2, 2.15 * len(available) + 0.8))
    rows: list[dict[str, Any]] = []
    for ax, (key, ylabel, title) in zip(axes[:, 0], available):
        xs = [r["t_s"] for r in parsed if key in r]
        ys = [r[key] for r in parsed if key in r]
        ax.plot(xs, ys, color=PALETTE[0])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("time since sustained-run start (s)")
        for x, y in zip(xs, ys):
            rows.append({"t_s": x, "metric": key, "value": y})
    fig.suptitle("Sustained probe run over time")
    return _save(fig, "fig05_sustained_run", rows)


# --------------------------------------------------------------------------- #
# Figure 6: training
# --------------------------------------------------------------------------- #

def _history_frames(cfg: Mapping[str, Any]) -> list[tuple[str, list[dict[str, str]]]]:
    runs = _path(cfg, "runs_dir", "runs")
    frames = []
    for name in ("f1_cls", "f2_mac"):
        path = runs / name / "history.csv"
        if not path.is_file():
            log.info("skip training history %s: file missing", path)
            continue
        try:
            frames.append((name, _read_csv(path)))
        except (OSError, UnicodeError, csv.Error) as exc:
            log.info("skip training history %s: %s", path, exc)
    return frames


def _fig06(cfg: Mapping[str, Any]) -> Path | None:
    frames = _history_frames(cfg)
    if not frames:
        log.info("skip fig06_training_curves: no F1/F2 history.csv")
        return None
    loss_names = ["loss", "loss_final", "bce_final", "supcon_final"]
    aux = sorted({key for _, rows in frames for key in (rows[0].keys() if rows else []) if key.startswith("loss_aux_")})
    panels = [
        ("Loss", loss_names + aux, "step", "loss"),
        ("Learning rate", ["lr_lora", "lr_heads"], "step", "learning rate"),
        ("Gradient norm", ["grad_norm"], "step", "gradient L2 norm"),
        ("Validation AUC", [], "step", "validation ROC-AUC"),
    ]
    fig, axes = _subplots(2, 2, figsize=(12.4, 8.4))
    csv_rows: list[dict[str, Any]] = []
    series_index = 0
    for ax, (title, metrics, xlabel, ylabel) in zip(axes.ravel(), panels):
        count = 0
        for model, rows in frames:
            keys = list(metrics)
            if title == "Validation AUC" and rows:
                keys = [k for k in rows[0].keys() if k.startswith("val_")]
            for key in keys:
                xs: list[float] = []
                ys: list[float] = []
                for row in rows:
                    step = _finite(row.get("step"))
                    value = _finite(row.get(key))
                    if step is None or value is None:
                        continue
                    xs.append(step)
                    ys.append(value)
                if not xs:
                    continue
                order = np.argsort(xs)
                xs_a = [xs[i] for i in order]
                ys_a = [ys[i] for i in order]
                ax.plot(xs_a, ys_a, label=f"{model} {key}", **_series_style(series_index))
                series_index += 1
                count += 1
                for x, y in zip(xs_a, ys_a):
                    csv_rows.append({"model": model, "step": x, "metric": key, "value": y})
        _legend(ax, count)
        ax.set_title(title if count else f"{title}: no finite values in history.csv")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.suptitle("Tier 1 training history for the runs that have history.csv")
    return _save(fig, "fig06_training_curves", csv_rows)


# --------------------------------------------------------------------------- #
# Figure 7: tier 0
# --------------------------------------------------------------------------- #

def _fig07(cfg: Mapping[str, Any]) -> Path | None:
    summary_path, results_path = _tier0_tables(cfg)
    heads: list[tuple[str, int, float, float]] = []
    if summary_path is not None:
        for row in _read_csv(summary_path):
            mean = _finite(row.get("val_macro_corrupted_auc_mean"))
            std = _finite(row.get("val_macro_corrupted_auc_std"))
            n_seeds = _finite(row.get("n_seeds"))
            if row.get("head") and mean is not None and std is not None and n_seeds is not None:
                heads.append((str(row["head"]), int(n_seeds), mean, std))
    if not heads and results_path is not None:
        grouped: dict[str, list[float]] = {}
        for row in _read_csv(results_path):
            value = _finite(row.get("val_macro_corrupted_auc"))
            if row.get("head") and value is not None:
                grouped.setdefault(str(row["head"]), []).append(value)
        for head, values in grouped.items():
            arr = np.asarray(values, dtype=np.float64)
            std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            heads.append((head, int(arr.size), float(arr.mean()), std))
    if not heads:
        if summary_path is None and results_path is None:
            log.info("skip fig07_head_ablation: runs/tier0 summary.csv and results.csv are missing")
        else:
            log.info("skip fig07_head_ablation: no finite val_macro_corrupted_auc values")
        return None
    heads.sort(key=lambda item: _head_sort(item[0]))
    fig, axes = _subplots(1, 1, figsize=(8.4, 5.0))
    ax = axes[0, 0]
    x = np.arange(len(heads))
    means = [item[2] for item in heads]
    stds = [item[3] for item in heads]
    ax.bar(x, means, yerr=stds, color=[PALETTE[i % len(PALETTE)] for i in range(len(heads))], capsize=4, ecolor="#000000")
    ax.set_xticks(x, [item[0] for item in heads])
    ax.set_title("Validation macro corrupted AUC by head (mean and sample std over seeds)")
    ax.set_xlabel("head")
    ax.set_ylabel("validation macro corrupted ROC-AUC")
    rows = [
        {
            "head": head,
            "n_seeds": n_seeds,
            "mean_val_macro_corrupted_auc": mean,
            "std_val_macro_corrupted_auc": std,
        }
        for head, n_seeds, mean, std in heads
    ]
    return _save(fig, "fig07_head_ablation", rows)


# --------------------------------------------------------------------------- #
# Figure 8–15: evaluation
# --------------------------------------------------------------------------- #

def _metric_auc(bundle: Mapping[str, Any], condition: str) -> float | None:
    conds = bundle["metrics"].get("conditions")
    if not isinstance(conds, dict) or not isinstance(conds.get(condition), dict):
        return None
    return _finite(conds[condition].get("roc_auc"))


def _fig08(cfg: Mapping[str, Any]) -> Path | None:
    bundles = discover_eval(cfg)
    if not bundles:
        log.info("skip fig08_auc_vs_severity: no metrics.json under runs/")
        return None
    families = _family_grid()
    if not families:
        log.info("skip fig08_auc_vs_severity: seen-condition grid is empty")
        return None
    fig, axes = _subplots(1, len(families), figsize=(2.7 * len(families) + 1.4, 5.0))
    rows: list[dict[str, Any]] = []
    band_cache: dict[tuple[str, str], dict[str, float] | None] = {}
    for ax, (family, pairs) in zip(axes[0], families):
        for index, bundle in enumerate(bundles):
            xs: list[float] = []
            ys: list[float] = []
            lo: list[float] = []
            hi: list[float] = []
            band = True
            sequence = [(0, "clean")] + [(sev, name) for sev, name in pairs]
            for severity, condition in sequence:
                auc = _metric_auc(bundle, condition)
                if auc is None:
                    band = False
                    continue
                xs.append(float(severity))
                ys.append(auc)
                cache_key = (bundle["model"], condition)
                if cache_key not in band_cache:
                    preds = load_preds(Path(bundle["pred_dir"]), condition)
                    if preds is None:
                        band_cache[cache_key] = None
                    else:
                        band_cache[cache_key] = bootstrap_auc_band(preds[0], preds[1], seed=BOOTSTRAP_SEED + index)
                interval = band_cache[cache_key]
                if interval is None or abs(interval["auc"] - auc) > 1e-4:
                    band = False
                    continue
                lo.append(interval["ci_low"])
                hi.append(interval["ci_high"])
            if not xs:
                continue
            style = _series_style(index)
            ax.plot(xs, ys, marker="o", label=bundle["display"], **style)
            for x, y in zip(xs, ys):
                rows.append(
                    {
                        "model": bundle["model"],
                        "family": family,
                        "severity": x,
                        "statistic": "roc_auc",
                        "value": y,
                    }
                )
            if band and len(lo) == len(xs):
                ax.fill_between(xs, lo, hi, color=style["color"], alpha=0.18)
                for x, y in zip(xs, lo):
                    rows.append(
                        {"model": bundle["model"], "family": family, "severity": x, "statistic": "ci_low", "value": y}
                    )
                for x, y in zip(xs, hi):
                    rows.append(
                        {"model": bundle["model"], "family": family, "severity": x, "statistic": "ci_high", "value": y}
                    )
        ax.set_title(family)
        ax.set_xlabel("severity (0 = clean)")
        ax.set_ylabel("ROC-AUC")
    handles, labels = [], []
    for ax in axes.ravel():
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            break
    if len(labels) > 1:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 6), fontsize=8, frameon=False)
    fig.suptitle("ROC-AUC versus corruption severity (bootstrap band only where predictions exist)")
    return _save(fig, "fig08_auc_vs_severity", rows)


def _fig09(cfg: Mapping[str, Any]) -> Path | None:
    bundles = discover_eval(cfg)
    matrix = []
    keep_models = []
    for bundle in bundles:
        values = [_metric_auc(bundle, cond) for cond in EVAL_CONDITIONS]
        if any(v is not None for v in values):
            matrix.append(values)
            keep_models.append(bundle)
    if not keep_models:
        log.info("skip fig09_auc_heatmap: no condition AUCs in metrics.json")
        return None
    data = np.array([[np.nan if v is None else v for v in row] for row in matrix], dtype=np.float64)
    fig, axes = _subplots(1, 1, figsize=(14.2, max(4.8, 0.55 * len(keep_models) + 2.4)))
    ax = axes[0, 0]
    ax.grid(False)
    masked = np.ma.masked_invalid(data)
    image = ax.imshow(masked, aspect="auto", cmap=HEATMAP, vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks(np.arange(len(EVAL_CONDITIONS)), list(EVAL_CONDITIONS), rotation=75, ha="right", fontsize=7)
    ax.set_yticks(np.arange(len(keep_models)), [b["display"] for b in keep_models])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isfinite(data[i, j]):
                continue
            # The sequential map is light at 0 and black at 1, so high AUC needs light text.
            color = "white" if data[i, j] >= 0.55 else "black"
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=6, color=color)
    fig.colorbar(image, ax=ax, label="ROC-AUC")
    ax.set_title("ROC-AUC by model and condition (blank cells are absent from metrics.json)")
    ax.set_xlabel("condition")
    ax.set_ylabel("model")
    rows = []
    for bundle, values in zip(keep_models, matrix):
        for condition, value in zip(EVAL_CONDITIONS, values):
            if value is None:
                continue
            rows.append({"model": bundle["model"], "condition": condition, "roc_auc": value})
    return _save(fig, "fig09_auc_heatmap", rows)


def _fig10(cfg: Mapping[str, Any]) -> Path | None:
    bundles = discover_eval(cfg)
    prepared = []
    for bundle in bundles:
        summary = robustness_from_metrics(bundle["metrics"])
        if summary and _finite(summary.get("seen_gap")) is not None:
            prepared.append((bundle, summary))
    if not prepared:
        log.info("skip fig10_gap_summary: no model has a seen-condition AUC summary")
        return None
    metrics = [
        ("seen", "gap", "seen_gap", None),
        ("unseen", "gap", "unseen_gap", None),
        ("seen", "mean_auc", "seen_mean_auc", None),
        ("unseen", "mean_auc", "unseen_mean_auc", None),
        ("seen", "worst_auc", "seen_worst_auc", "seen_worst_condition"),
        ("unseen", "worst_auc", "unseen_worst_auc", "unseen_worst_condition"),
    ]
    present = []
    for subset, metric, key, cond_key in metrics:
        if any(_finite(summary.get(key)) is not None for _, summary in prepared):
            present.append((subset, metric, key, cond_key))
    fig, axes = _subplots(1, 2, figsize=(12.0, 5.2))
    rows: list[dict[str, Any]] = []
    gap_keys = [item for item in present if item[1] == "gap"]
    auc_keys = [item for item in present if item[1] != "gap"]
    for ax, subset_items, title, ylabel in (
        (axes[0, 0], gap_keys, "Clean-to-corrupted gap", "clean AUC minus mean corrupted AUC"),
        (axes[0, 1], auc_keys, "Mean and worst AUC", "ROC-AUC"),
    ):
        labels = [f"{subset} {metric}" for subset, metric, _, _ in subset_items]
        x = np.arange(len(labels))
        width = 0.8 / max(len(prepared), 1)
        count = 0
        for index, (bundle, summary) in enumerate(prepared):
            vals = []
            for pos, (subset, metric, key, cond_key) in enumerate(subset_items):
                value = _finite(summary.get(key))
                if value is None:
                    continue
                condition = "macro"
                if cond_key and isinstance(summary.get(cond_key), str):
                    condition = summary[cond_key]
                vals.append((pos, value))
                rows.append(
                    {
                        "model": bundle["model"],
                        "subset": subset,
                        "metric": metric,
                        "condition": condition,
                        "value": value,
                    }
                )
            if not vals:
                continue
            ax.bar(
                x[[p for p, _ in vals]] + (index - (len(prepared) - 1) / 2) * width,
                [v for _, v in vals],
                width,
                label=bundle["display"],
                color=PALETTE[index % len(PALETTE)],
            )
            count += 1
        if labels:
            ax.set_xticks(x, labels, rotation=25, ha="right")
        _legend(ax, count)
        ax.set_title(title)
        ax.set_xlabel("summary")
        ax.set_ylabel(ylabel)
    fig.suptitle("Clean-to-corrupted gap, mean AUC, and worst-condition AUC")
    return _save(fig, "fig10_gap_summary", rows)


def _curve_bundles(cfg: Mapping[str, Any], conditions: Sequence[str]) -> list[tuple[Mapping[str, Any], str, np.ndarray, np.ndarray]]:
    found = []
    for bundle in discover_eval(cfg):
        for condition in conditions:
            preds = load_preds(Path(bundle["pred_dir"]), condition)
            if preds is None:
                continue
            labels, logits = preds
            if np.unique(labels).size < 2:
                log.info("skip curve %s %s: one class in labels", bundle["model"], condition)
                continue
            found.append((bundle, condition, labels, sigmoid(logits)))
    return found


def _fig11(cfg: Mapping[str, Any]) -> Path | None:
    wanted = [c for c in ("clean", "mixed_severe") if c]
    found = _curve_bundles(cfg, wanted)
    if not found:
        log.info("skip fig11_roc_pr: clean and mixed_severe predictions are missing")
        return None
    conditions = []
    for condition in ("clean", "mixed_severe"):
        if any(item[1] == condition for item in found):
            conditions.append(condition)
    fig, axes = _subplots(2, len(conditions), figsize=(6.2 * len(conditions), 8.6))
    rows: list[dict[str, Any]] = []
    for col, condition in enumerate(conditions):
        roc_ax = axes[0, col]
        pr_ax = axes[1, col]
        count = 0
        for index, (bundle, cond, labels, probs) in enumerate(item for item in found if item[1] == condition):
            fpr, tpr, _ = roc_curve(labels, probs)
            precision, recall, _ = precision_recall_curve(labels, probs)
            style = _series_style(index)
            roc_ax.plot(fpr, tpr, label=bundle["display"], **style)
            pr_ax.plot(recall, precision, label=bundle["display"], **style)
            count += 1
            for x, y in zip(fpr, tpr):
                rows.append(
                    {
                        "curve": "roc",
                        "model": bundle["model"],
                        "condition": cond,
                        "x_name": "false_positive_rate",
                        "y_name": "true_positive_rate",
                        "x": float(x),
                        "y": float(y),
                    }
                )
            for x, y in zip(recall, precision):
                rows.append(
                    {
                        "curve": "pr",
                        "model": bundle["model"],
                        "condition": cond,
                        "x_name": "recall",
                        "y_name": "precision",
                        "x": float(x),
                        "y": float(y),
                    }
                )
        _legend(roc_ax, count)
        _legend(pr_ax, count)
        roc_ax.set_title(f"ROC, {condition}")
        roc_ax.set_xlabel("false positive rate")
        roc_ax.set_ylabel("true positive rate")
        pr_ax.set_title(f"Precision-recall, {condition}")
        pr_ax.set_xlabel("recall")
        pr_ax.set_ylabel("precision")
    fig.suptitle("ROC and precision-recall on the conditions whose predictions are saved")
    return _save(fig, "fig11_roc_pr", rows)


def _reliability(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0 + 1e-8, n_bins + 1)
    ids = np.searchsorted(edges[1:-1], probs)
    rows = []
    for bin_id in range(n_bins):
        mask = ids == bin_id
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin_index": bin_id,
                "bin_low": bin_id / n_bins,
                "bin_high": (bin_id + 1) / n_bins,
                "mean_predicted_probability": float(probs[mask].mean()),
                "fraction_fake": float(labels[mask].mean()),
                "count": count,
            }
        )
    return rows


def _stored_ece(bundle: Mapping[str, Any], condition: str) -> float | None:
    conds = bundle["metrics"].get("conditions")
    if isinstance(conds, dict) and isinstance(conds.get(condition), dict):
        return _finite(conds[condition].get("ece"))
    return None


def _fig12(cfg: Mapping[str, Any]) -> Path | None:
    found = _curve_bundles(cfg, ("clean", "mixed_severe"))
    if not found:
        log.info("skip fig12_reliability: predictions for clean or mixed_severe are missing")
        return None
    conditions = [c for c in ("clean", "mixed_severe") if any(item[1] == c for item in found)]
    fig, axes = _subplots(1, len(conditions), figsize=(6.2 * len(conditions), 5.2))
    rows: list[dict[str, Any]] = []
    for ax, condition in zip(axes[0], conditions):
        count = 0
        ax.plot([0, 1], [0, 1], color="#000000", linestyle="--", label="perfect calibration")
        drawn = 1
        for index, (bundle, cond, labels, probs) in enumerate(item for item in found if item[1] == condition):
            bins = _reliability(labels, probs)
            if not bins:
                continue
            ece = _stored_ece(bundle, cond)
            if ece is None:
                ece = ece_score(labels, probs, 10)
            style = _series_style(index)
            ax.plot(
                [b["mean_predicted_probability"] for b in bins],
                [b["fraction_fake"] for b in bins],
                marker="o",
                label=f"{bundle['display']} ECE {ece:.3f}",
                **style,
            )
            count += 1
            drawn += 1
            for b in bins:
                rows.append(
                    {
                        "model": bundle["model"],
                        "condition": cond,
                        "bin_index": b["bin_index"],
                        "bin_low": b["bin_low"],
                        "bin_high": b["bin_high"],
                        "mean_predicted_probability": b["mean_predicted_probability"],
                        "fraction_fake": b["fraction_fake"],
                        "count_images": b["count"],
                        "ece": ece,
                    }
                )
        _legend(ax, drawn if count else 0)
        ax.set_title(f"Reliability, {condition}")
        ax.set_xlabel("mean predicted probability of fake")
        ax.set_ylabel("fraction of fake images in the bin")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    fig.suptitle("Reliability diagrams (10 uniform bins) with ECE")
    return _save(fig, "fig12_reliability", rows)


def _fig13(cfg: Mapping[str, Any]) -> Path | None:
    prepared = []
    for bundle in discover_eval(cfg):
        conds = bundle["metrics"].get("conditions")
        clean = conds.get("clean") if isinstance(conds, dict) else None
        cm = clean.get("confusion_matrix") if isinstance(clean, dict) else None
        if not isinstance(cm, dict):
            continue
        counts = {key: _finite(cm.get(key)) for key in ("tn", "fp", "fn", "tp")}
        if any(v is None for v in counts.values()):
            continue
        threshold = _finite(bundle["metrics"].get("threshold"))
        if threshold is None and isinstance(clean, dict):
            threshold = _finite(clean.get("threshold"))
        if threshold is None:
            continue
        prepared.append((bundle, counts, threshold, _finite(clean.get("fpr")) if isinstance(clean, dict) else None))
    if not prepared:
        log.info("skip fig13_confusion: no clean confusion matrix in metrics.json")
        return None
    n = len(prepared)
    ncols = 2 if n >= 4 else n
    nrows = int(math.ceil(n / ncols))
    fig, axes = _subplots(nrows, ncols, figsize=(4.6 * ncols + 0.8, 4.2 * nrows + 0.6))
    rows = []
    for index, (bundle, counts, threshold, fpr) in enumerate(prepared):
        ax = axes[index // ncols, index % ncols]
        ax.grid(False)
        mat = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]], dtype=np.float64)
        image = ax.imshow(mat, cmap=HEATMAP, vmin=0.0, interpolation="nearest")
        ax.set_xticks([0, 1], ["pred real", "pred fake"])
        ax.set_yticks([0, 1], ["true real", "true fake"])
        peak = float(mat.max()) if mat.max() > 0 else 1.0
        for (i, j), value in np.ndenumerate(mat):
            color = "white" if value >= 0.55 * peak else "black"
            ax.text(j, i, str(int(value)), ha="center", va="center", color=color)
        ax.set_title(f"{bundle['display']} clean, threshold {threshold:.4g}")
        ax.set_xlabel("prediction at the frozen threshold")
        ax.set_ylabel("true label")
        fig.colorbar(image, ax=ax, fraction=0.046, label="images")
        row = {"model": bundle["model"], "threshold": threshold, "tn": counts["tn"], "fp": counts["fp"],
               "fn": counts["fn"], "tp": counts["tp"]}
        if fpr is None:
            denom = counts["fp"] + counts["tn"]
            if denom <= 0:
                continue
            fpr = counts["fp"] / denom
        row["fpr"] = fpr
        rows.append(row)
    for index in range(n, nrows * ncols):
        axes[index // ncols, index % ncols].axis("off")
    fig.suptitle("Clean-test confusion counts at the frozen threshold")
    return _save(fig, "fig13_confusion", rows)


def _fig14(cfg: Mapping[str, Any]) -> Path | None:
    found = _curve_bundles(cfg, ("clean", "mixed_severe"))
    if not found:
        log.info("skip fig14_score_hist: predictions are missing")
        return None
    ncols = min(4, len(found))
    nrows = int(math.ceil(len(found) / ncols))
    fig, axes = _subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows + 1.0))
    rows: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, 31)
    for index, (bundle, condition, labels, probs) in enumerate(found):
        ax = axes[index // ncols, index % ncols]
        threshold = _finite(bundle["metrics"].get("threshold"))
        if threshold is None:
            clean = (bundle["metrics"].get("conditions") or {}).get("clean")
            threshold = _finite(clean.get("threshold")) if isinstance(clean, dict) else None
        if threshold is None:
            log.info("skip histogram %s %s: threshold missing", bundle["model"], condition)
            ax.axis("off")
            continue
        for label, name, color in ((0, "real", PALETTE[0]), (1, "fake", PALETTE[1])):
            sample = probs[labels == label]
            hist, _ = np.histogram(sample, bins=edges)
            ax.hist(sample, bins=edges, histtype="step", linewidth=1.8, label=name, color=color)
            for left, right, n in zip(edges[:-1], edges[1:], hist):
                rows.append(
                    {
                        "model": bundle["model"],
                        "condition": condition,
                        "label": name,
                        "bin_left": float(left),
                        "bin_right": float(right),
                        "count_images": int(n),
                        "threshold": threshold,
                    }
                )
        ax.axvline(threshold, color="#000000", linestyle="--", label="frozen threshold")
        ax.set_title(f"{bundle['display']}, {condition}")
        ax.set_xlabel("predicted probability of fake")
        ax.set_ylabel("images")
    for index in range(len(found), nrows * ncols):
        axes[index // ncols, index % ncols].axis("off")
    handles, labels_ = [], []
    for ax in axes.ravel():
        handles, labels_ = ax.get_legend_handles_labels()
        if labels_:
            break
    if len(labels_) > 1:
        fig.legend(handles, labels_, loc="outside lower center", ncol=min(len(labels_), 4), fontsize=8, frameon=False)
    fig.suptitle("Score histograms with the frozen threshold")
    return _save(fig, "fig14_score_hist", rows)


def _fig15(cfg: Mapping[str, Any]) -> Path | None:
    try:
        result = f2_minus_f1_bootstrap(cfg)
    except ValueError as exc:
        log.info("skip fig15_bootstrap_f2_minus_f1: %s", exc)
        return None
    if result is None:
        log.info("skip fig15_bootstrap_f2_minus_f1: paired predictions are missing")
        return None
    samples = np.asarray(result.get("samples"), dtype=np.float64).reshape(-1)
    samples = samples[np.isfinite(samples)]
    ci_low = _finite(result.get("ci_low"))
    ci_high = _finite(result.get("ci_high"))
    point = _finite(result.get("point_diff"))
    if samples.size == 0 or ci_low is None or ci_high is None or point is None:
        log.info("skip fig15_bootstrap_f2_minus_f1: bootstrap result has no finite interval")
        return None
    fig, axes = _subplots(1, 1, figsize=(8.4, 5.2))
    ax = axes[0, 0]
    ax.hist(samples, bins=40, color=PALETTE[0], alpha=0.85, label="bootstrap resamples")
    ax.axvline(ci_low, color=PALETTE[1], linestyle="--", label="95% interval")
    ax.axvline(ci_high, color=PALETTE[1], linestyle="--")
    ax.axvline(0.0, color="#000000", linestyle=":", label="zero")
    ax.axvline(point, color=PALETTE[3], linestyle="-", label="full-sample difference")
    _legend(ax, 4)
    ax.set_title(
        f"Paired bootstrap of F2 minus F1 macro corrupted AUC "
        f"(15 seen conditions, {int(result.get('n_resamples', samples.size))} resamples, seed {BOOTSTRAP_SEED})"
    )
    ax.set_xlabel("F2 minus F1 macro corrupted ROC-AUC")
    ax.set_ylabel("bootstrap resamples (count)")
    rows = [
        {
            "resample": i,
            "f2_minus_f1_macro_auc": float(value),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "point_diff": point,
        }
        for i, value in enumerate(samples)
    ]
    return _save(fig, "fig15_bootstrap_f2_minus_f1", rows)


# --------------------------------------------------------------------------- #
# Figure 16–18: cost, leakage, wall clock
# --------------------------------------------------------------------------- #

def _macro_from_bundle(bundle: Mapping[str, Any]) -> float | None:
    summary = robustness_from_metrics(bundle["metrics"])
    if summary is None:
        return None
    return _finite(summary.get("seen_mean_auc"))


def _fig16(cfg: Mapping[str, Any]) -> Path | None:
    path, records = load_benchmark_records(cfg)
    if path is None:
        log.info("skip fig16_cost_frontier: no benchmark.json under runs/")
        return None
    if not records:
        log.info("skip fig16_cost_frontier: %s has no median batch-1 latency", path)
        return None
    by_model = {b["model"]: b for b in discover_eval(cfg)}
    points = []
    for rec in records:
        auc = rec["macro_auc"]
        if auc is None and rec["model"] in by_model:
            auc = _macro_from_bundle(by_model[rec["model"]])
        points.append({**rec, "macro_auc": auc})
    usable = [p for p in points if p["macro_auc"] is not None]
    if not usable:
        log.info("skip fig16_cost_frontier: latency is present but macro corrupted AUC is not")
        return None
    fig, axes = _subplots(1, 2, figsize=(11.6, 5.2))
    rows: list[dict[str, Any]] = []
    latency_pts = usable
    vram_pts = [p for p in usable if p["peak_vram_gib"] is not None]
    for ax, subset, key, ylabel, title in (
        (axes[0, 0], latency_pts, "latency_s", "median batch-1 latency (s)", "Latency versus macro corrupted AUC"),
        (axes[0, 1], vram_pts, "peak_vram_gib", "peak VRAM (GiB)", "Peak VRAM versus macro corrupted AUC"),
    ):
        for index, point in enumerate(subset):
            label = point["model"] if point["precision"] == "unspecified" else f"{point['model']} {point['precision']}"
            ax.scatter(
                point["macro_auc"],
                point[key],
                s=60,
                color=PALETTE[index % len(PALETTE)],
                label=label,
            )
            ax.annotate(label, (point["macro_auc"], point[key]), textcoords="offset points", xytext=(4, 4), fontsize=8)
        _legend(ax, len(subset))
        ax.set_title(title if subset else f"{title}: not in the benchmark file")
        ax.set_xlabel("macro corrupted ROC-AUC (15 seen conditions)")
        ax.set_ylabel(ylabel)
    for point in usable:
        base = {"model": point["model"], "precision": point["precision"]}
        rows.append({**base, "metric": "median_batch1_latency_s", "value": point["latency_s"]})
        if point["peak_vram_gib"] is not None:
            rows.append({**base, "metric": "peak_vram_gib", "value": point["peak_vram_gib"]})
        rows.append({**base, "metric": "macro_corrupted_auc", "value": point["macro_auc"]})
    fig.suptitle("Cost against macro corrupted AUC, from the benchmark file and saved AUCs")
    return _save(fig, "fig16_cost_frontier", rows)


def _nn_similarities(payload: Mapping[str, Any], path: Path) -> np.ndarray | None:
    raw = payload.get("nn_sim")
    if isinstance(raw, list):
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            return arr
    for key in ("nn_sim_path", "nn_sim_npy"):
        text = payload.get(key)
        if isinstance(text, str):
            npy = Path(text)
            if not npy.is_absolute():
                npy = path.parent / npy
            if npy.is_file():
                arr = np.asarray(np.load(npy), dtype=np.float64).reshape(-1)
                arr = arr[np.isfinite(arr)]
                if arr.size:
                    return arr
    for sibling in (path.with_name("nn_sim.npy"), path.with_suffix(".npy"), path.with_name("leakage_nn_sim.npy")):
        if sibling.is_file():
            arr = np.asarray(np.load(sibling), dtype=np.float64).reshape(-1)
            arr = arr[np.isfinite(arr)]
            if arr.size:
                return arr
    npz = path.with_suffix(".npz")
    if npz.is_file():
        with np.load(npz) as blob:
            if "nn_sim" in blob.files:
                arr = np.asarray(blob["nn_sim"], dtype=np.float64).reshape(-1)
                arr = arr[np.isfinite(arr)]
                if arr.size:
                    return arr
    return None


def _fig17(cfg: Mapping[str, Any]) -> Path | None:
    path = find_leakage_path(cfg)
    if path is None:
        log.info("skip fig17_leakage: no leakage json under runs/")
        return None
    payload = _read_json(path)
    if not isinstance(payload, dict):
        log.info("skip fig17_leakage: %s is not a JSON object", path)
        return None
    sims = _nn_similarities(payload, path)
    auc_keys = (
        ("auc_most_similar_half", "most similar half"),
        ("auc_rest", "rest"),
        ("auc_all", "all test images"),
    )
    aucs = [(key, label, _finite(payload.get(key))) for key, label in auc_keys]
    aucs = [(k, label, v) for k, label, v in aucs if v is not None]
    if sims is None and not aucs:
        log.info("skip fig17_leakage: %s has no similarities and no AUC fields", path)
        return None
    ncols = 2 if sims is not None and aucs else 1
    fig, axes = _subplots(1, ncols, figsize=(6.0 * ncols + 0.8, 5.0))
    rows: list[dict[str, Any]] = []
    col = 0
    if sims is not None:
        ax = axes[0, col]
        counts, edges = np.histogram(sims, bins=30)
        ax.hist(sims, bins=edges, color=PALETTE[0])
        ax.set_title("Nearest pool-image cosine similarity")
        ax.set_xlabel("cosine similarity")
        ax.set_ylabel("test images")
        for left, right, count in zip(edges[:-1], edges[1:], counts):
            rows.append({"kind": "histogram", "key": f"{float(left):.6g}:{float(right):.6g}", "value": float(count)})
        col += 1
    if aucs:
        ax = axes[0, col] if col < axes.shape[1] else axes[0, 0]
        ax.bar([label for _, label, _ in aucs], [v for _, _, v in aucs], color=PALETTE[: len(aucs)])
        ax.set_title("AUC by nearest-neighbour similarity half")
        ax.set_xlabel("test-image subset")
        ax.set_ylabel("ROC-AUC")
        ax.tick_params(axis="x", rotation=15)
        for key, _label, value in aucs:
            rows.append({"kind": "auc", "key": key, "value": value})
    for key in ("median_sim", "mean_sim", "max_sim", "n_test", "n_pool"):
        value = _finite(payload.get(key))
        if value is not None:
            rows.append({"kind": "summary", "key": key, "value": value})
    fig.suptitle("Leakage check: nearest-neighbour similarity and AUC on each half")
    return _save(fig, "fig17_leakage", rows)


def _planned_minutes(stage: str, record: Mapping[str, Any]) -> float | None:
    recorded = _finite(record.get("planned_minutes"))
    if recorded is not None:
        return recorded
    if stage in STAGE_PLAN_MIN:
        return float(STAGE_PLAN_MIN[stage])
    return None


def _fig18(cfg: Mapping[str, Any]) -> Path | None:
    records = latest_stage_records(cfg)
    if not records:
        log.info("skip fig18_wallclock: logs/stage_times.jsonl is missing or empty")
        return None
    order = [stage for stage in STAGE_PLAN_MIN if stage in records]
    order += [stage for stage in records if stage not in order]
    actual: list[float] = []
    planned: list[float | None] = []
    keep: list[str] = []
    for stage in order:
        seconds = _finite(records[stage].get("seconds"))
        if seconds is None:
            continue
        keep.append(stage)
        actual.append(seconds / 60.0)
        planned.append(_planned_minutes(stage, records[stage]))
    if not keep:
        log.info("skip fig18_wallclock: stage records have no seconds field")
        return None
    fig, axes = _subplots(1, 1, figsize=(11.0, 5.4))
    ax = axes[0, 0]
    x = np.arange(len(keep))
    rows: list[dict[str, Any]] = []
    has_plan = any(p is not None for p in planned)
    if has_plan:
        ax.bar(x - 0.18, actual, 0.36, label="actual", color=PALETTE[0])
        xs = [i + 0.18 for i, p in enumerate(planned) if p is not None]
        ys = [float(p) for p in planned if p is not None]
        ax.bar(xs, ys, 0.36, label="planned", color=PALETTE[1])
        _legend(ax, 2)
    else:
        ax.bar(x, actual, 0.6, color=PALETTE[0])
    ax.set_xticks(x, keep, rotation=30, ha="right")
    ax.set_title("Wall-clock per stage, last logged timing versus the planned minutes")
    ax.set_xlabel("stage")
    ax.set_ylabel("minutes")
    for stage, minutes, plan in zip(keep, actual, planned):
        rows.append({"stage": stage, "series": "actual", "minutes": minutes})
        if plan is not None:
            rows.append({"stage": stage, "series": "planned", "minutes": plan})
    return _save(fig, "fig18_wallclock", rows)


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #

def _group_audit(cfg: Mapping[str, Any]) -> list[Path]:
    return _safe("fig01_data_audit", _fig01, cfg) + _safe("fig02_sample_grid", _fig02, cfg)


def _group_corruptions(cfg: Mapping[str, Any]) -> list[Path]:
    return _safe("fig03_corruption_gallery", _fig03, cfg)


def _group_probe(cfg: Mapping[str, Any]) -> list[Path]:
    return _safe("fig04_probe_throughput", _fig04, cfg) + _safe("fig05_sustained_run", _fig05, cfg)


def _group_tier0(cfg: Mapping[str, Any]) -> list[Path]:
    return _safe("fig07_head_ablation", _fig07, cfg)


def _group_leakage(cfg: Mapping[str, Any]) -> list[Path]:
    return _safe("fig17_leakage", _fig17, cfg)


def _group_training(cfg: Mapping[str, Any]) -> list[Path]:
    return _safe("fig06_training_curves", _fig06, cfg)


def _group_evaluation(cfg: Mapping[str, Any]) -> list[Path]:
    return (
        _safe("fig08_auc_vs_severity", _fig08, cfg)
        + _safe("fig09_auc_heatmap", _fig09, cfg)
        + _safe("fig10_gap_summary", _fig10, cfg)
        + _safe("fig11_roc_pr", _fig11, cfg)
        + _safe("fig12_reliability", _fig12, cfg)
        + _safe("fig13_confusion", _fig13, cfg)
        + _safe("fig14_score_hist", _fig14, cfg)
        + _safe("fig15_bootstrap_f2_minus_f1", _fig15, cfg)
    )


def _group_cost(cfg: Mapping[str, Any]) -> list[Path]:
    return _safe("fig16_cost_frontier", _fig16, cfg) + _safe("fig18_wallclock", _fig18, cfg)


_GROUP_FN = {
    "audit": _group_audit,
    "corruptions": _group_corruptions,
    "probe": _group_probe,
    "tier0": _group_tier0,
    "leakage": _group_leakage,
    "training": _group_training,
    "evaluation": _group_evaluation,
    "cost": _group_cost,
}


def make_figures(cfg: dict, groups: list[str]) -> list[Path]:
    """Write the figures for ``groups`` that have source data. Missing sources are skipped."""
    _set_dest(cfg)
    paths: list[Path] = []
    for group in groups:
        fn = _GROUP_FN.get(group)
        if fn is None:
            log.info("skip unknown figure group %s", group)
            continue
        paths.extend(fn(cfg))
    return paths


def make_all_figures(cfg: dict) -> list[Path]:
    """Write every figure group that has source data, and figure 18 when stage timings exist."""
    paths = make_figures(cfg, list(GROUPS))
    for path in _safe("fig18_wallclock", _fig18, cfg):
        if all(existing.name != path.name for existing in paths):
            paths.append(path)
    return paths
