"""Dashboard payload read from result files. Missing files become 'not available'."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dinomac.config import load_config
from dinomac.report import _c0, _c1, _c2, _c3, _c4, _c5, _FIGURES

ROOT = Path(__file__).resolve().parents[1]

_CRITERIA = (
    ("C0", "Probe through evaluation finish within 4 hours", _c0),
    ("C1", "F2 minus F1 on the 15 seen corruptions: lower end of the 95% interval above 0", _c1),
    ("C2", "F2's clean-to-seen drop is no larger than F1's", _c2),
    ("C3", "F2's unseen mean is no more than 0.01 below F1", _c3),
    ("C4", "F2 clean AUC within 0.005 of F1, and the test-real false-alarm rate is reported", _c4),
    ("C5", "Small batch-1 median latency at most half of Base, when both were measured here", _c5),
)

_SERIES = (
    ("jpeg", "JPEG", ["jpeg_70", "jpeg_40", "jpeg_15"]),
    ("blur", "Blur", ["blur_0.5", "blur_1", "blur_2"]),
    ("noise", "Noise", ["noise_3", "noise_8", "noise_15"]),
    ("downsample", "Downsample", ["down_0.75", "down_0.5", "down_0.25"]),
    ("mixed", "Mixed", ["mixed_mild", "mixed_medium", "mixed_severe"]),
)

_SERVED = (("f1", "f1_cls", "F1 CLS"), ("f2", "f2_mac", "F2 MAC"))


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else None


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if number == number and number not in (float("inf"), float("-inf")):
            return number
    return None


def _or_na(value: Any) -> float | str:
    number = _num(value)
    return number if number is not None else "not available"


def _kpi(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if not metrics:
        return {
            "accuracy": "not available",
            "roc_auc": "not available",
            "recall": "not available",
            "fpr": "not available",
            "n": "not available",
            "seen_mean_auc": "not available",
            "unseen_mean_auc": "not available",
            "seen_worst_auc": "not available",
            "seen_worst_condition": "not available",
        }
    clean = (metrics.get("conditions") or {}).get("clean") or {}
    summary = metrics.get("summary") or {}
    worst = summary.get("seen_worst_condition")
    return {
        "accuracy": _or_na(clean.get("accuracy")),
        "roc_auc": _or_na(clean.get("roc_auc")),
        "recall": _or_na(clean.get("recall")),
        "fpr": _or_na(clean.get("fpr")),
        "n": clean.get("n") if clean.get("n") is not None else "not available",
        "seen_mean_auc": _or_na(summary.get("seen_mean_auc")),
        "unseen_mean_auc": _or_na(summary.get("unseen_mean_auc")),
        "seen_worst_auc": _or_na(summary.get("seen_worst_auc")),
        "seen_worst_condition": worst if isinstance(worst, str) and worst else "not available",
    }


def _series(metrics: dict[str, Any] | None) -> list[dict[str, Any]]:
    conditions = (metrics or {}).get("conditions") or {}
    out = []
    for key, label, names in _SERIES:
        points = []
        for name in names:
            row = conditions.get(name) or {}
            points.append({"condition": name, "roc_auc": _or_na(row.get("roc_auc"))})
        out.append({"family": key, "label": label, "points": points})
    return out


def _facts(root: Path) -> dict[str, Any]:
    facts: dict[str, Any] = {}
    for key, run_name, _label in _SERVED:
        cfg = _load_json(root / "runs" / run_name / "config.json") or {}
        frozen = _load_json(root / "runs" / run_name / "frozen.json") or {}
        manifest = frozen.get("manifest_hash")
        facts[key] = {
            "backbone": cfg.get("repo_id") or frozen.get("repo_id"),
            "lora_start_block": cfg.get("lora_start_block"),
            "lora_rank": cfg.get("lora_rank"),
            "lora_alpha": cfg.get("lora_alpha"),
            "samples_seen": cfg.get("n_seen"),
            "precision": frozen.get("precision") or cfg.get("precision"),
            "head_type": cfg.get("head_type"),
            "manifest_hash": manifest,
            "manifest_hash_short": manifest[:12] if isinstance(manifest, str) else None,
            "threshold": _num(frozen.get("threshold")),
        }
    return facts


def _findings(kpis: dict[str, dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    f1 = _num((kpis.get("f1") or {}).get("roc_auc"))
    f2 = _num((kpis.get("f2") or {}).get("roc_auc"))
    if f1 is None or f2 is None:
        lines.append("Clean AUC comparison is not available.")
    elif abs(f1 - f2) < 0.001:
        lines.append("F1 and F2 clean AUC differ by less than 0.001.")
    else:
        lines.append(f"F1 and F2 clean AUC differ by {abs(f1 - f2):.6f}.")
    s1 = _num((kpis.get("f1") or {}).get("seen_mean_auc"))
    s2 = _num((kpis.get("f2") or {}).get("seen_mean_auc"))
    if s1 is not None and s2 is not None and abs(s1 - s2) < 0.001:
        lines.append("F1 and F2 mean AUC on the 15 seen corruptions differ by less than 0.001.")
    return lines


def _acceptance(root: Path) -> list[dict[str, str]]:
    try:
        cfg = load_config(root / "configs" / "base.yaml")
    except (OSError, ValueError, KeyError) as exc:
        return [{"id": cid, "criterion": text, "result": "not available", "evidence": str(exc)} for cid, text, _fn in _CRITERIA]
    rows = []
    for cid, text, fn in _CRITERIA:
        try:
            result, evidence = fn(cfg)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            result, evidence = "not available", str(exc)
        rows.append({"id": cid, "criterion": text, "result": str(result), "evidence": str(evidence)})
    return rows


def _figures(root: Path) -> list[dict[str, Any]]:
    folder = root / "figures"
    rows = []
    for stem, caption in _FIGURES:
        png = folder / f"{stem}.png"
        csv = folder / f"{stem}.csv"
        rows.append({
            "name": stem,
            "caption": caption,
            "png": png.is_file(),
            "csv": csv.is_file(),
        })
    return rows


def build_results(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else ROOT
    kpis = {}
    series = {}
    sources = {}
    for key, run_name, label in _SERVED:
        path = root / "runs" / "eval" / run_name / "metrics.json"
        metrics = _load_json(path)
        kpis[key] = _kpi(metrics)
        kpis[key]["label"] = label
        series[key] = _series(metrics)
        sources[key] = str(path.relative_to(root)).replace("\\", "/") if path.is_file() else "not available"
    bench_path = root / "runs" / "eval" / "benchmark.json"
    return {
        "kpis": kpis,
        "series": series,
        "acceptance": _acceptance(root),
        "figures": _figures(root),
        "facts": _facts(root),
        "findings": _findings(kpis),
        "benchmark_present": bench_path.is_file(),
        "sources": sources,
    }
