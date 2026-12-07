"""Build ``reports/REPORT.md`` and ``reports/REPORT.html`` from result files.

Numbers are copied from files under ``data/``, ``runs/``, ``logs/``, and ``configs/``.
A quantity that is not in a file is written as ``not measured``. Missing figure
sources are logged and skipped; an empty ``runs/`` still produces both reports.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import data as D
from . import plots
from .config import PROJECT_ROOT, config_hash, load_config

log = logging.getLogger("dinomac.report")

__all__ = ["build_report"]

C0_STAGES = ("probe", "materialize", "extract", "tier0", "train:f2_mac", "train:f1_cls", "evaluate")
C0_LIMIT_S = 4 * 60 * 60

Block = tuple

_FIGURES: tuple[tuple[str, str], ...] = (
    ("fig01_data_audit",
     "This figure shows the split and class counts, the duplicate-removal counts, and the native-width histogram read from data/audit.json."),
    ("fig02_sample_grid",
     "This figure shows train-split real and fake images after the 224 px eval center crop, using paths listed in the manifest."),
    ("fig03_corruption_gallery",
     "This figure shows one train image under the clean view, the 15 seen corruptions, and the 4 unseen corruptions."),
    ("fig04_probe_throughput",
     "This figure shows probe throughput in images/s and peak VRAM in GiB against microbatch."),
    ("fig05_sustained_run",
     "This figure shows sustained-run images/s and the GPU clock, temperature, and power samples present in the probe telemetry."),
    ("fig06_training_curves",
     "This figure shows the logged training loss, learning rate, gradient norm, and validation AUC for each history.csv that exists."),
    ("fig07_head_ablation",
     "This figure shows the Tier 0 validation macro corrupted AUC mean and sample standard deviation for each head in the ablation table."),
    ("fig08_auc_vs_severity",
     "This figure shows ROC-AUC against corruption severity for each saved model, with a bootstrap band only where prediction files were read."),
    ("fig09_auc_heatmap",
     "This figure shows the ROC-AUC stored for each saved model and condition, and leaves a cell blank when that AUC is absent."),
    ("fig10_gap_summary",
     "This figure shows the clean-to-corrupted gap, the mean corrupted AUC, and the worst-condition AUC, with seen and unseen conditions separate."),
    ("fig11_roc_pr",
     "This figure shows ROC and precision-recall curves computed from the saved logits on clean and severe Mixed for models whose prediction files exist."),
    ("fig12_reliability",
     "This figure shows reliability diagrams and ECE on clean and severe Mixed, using the saved metrics when ECE is stored and the saved probabilities otherwise."),
    ("fig13_confusion",
     "This figure shows clean-test confusion counts at the frozen threshold stored in metrics.json."),
    ("fig14_score_hist",
     "This figure shows histograms of the predicted probability of fake for real and fake images, with the frozen threshold marked."),
    ("fig15_bootstrap_f2_minus_f1",
     "This figure shows the paired bootstrap distribution of F2 minus F1 macro corrupted AUC over the 15 seen conditions, with the 95% interval and a zero line."),
    ("fig16_cost_frontier",
     "This figure shows median batch-1 latency and peak VRAM against the macro corrupted AUC recorded for each benchmarked model."),
    ("fig17_leakage",
     "This figure shows the nearest-neighbour cosine similarities and the AUCs on the most-similar half and the rest, using fields present in the leakage file."),
    ("fig18_wallclock",
     "This figure shows the last logged wall-clock minutes of each stage beside the planned minutes when a plan is recorded."),
)

_METRIC_COLS = ("roc_auc", "average_precision", "f1", "fpr", "ece", "brier", "n", "tn", "fp", "fn", "tp")


def _show(value: Any) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return "not measured"
        if isinstance(value, float):
            return format(value, ".6g")
        return str(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(_show(v) for v in value) if value else "not measured"
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, default=str)
    text = str(value).strip()
    return text if text else "not measured"


def _md_cell(value: Any) -> str:
    return _show(value).replace("\r", " ").replace("\n", " ").replace("|", "/")


def _finite(value: Any) -> float | None:
    return plots._finite(value)


def _pick(bundles: Sequence[Mapping[str, Any]], names: Sequence[str]) -> Mapping[str, Any] | None:
    by_name = {b["model"]: b for b in bundles}
    for name in names:
        if name in by_name:
            return by_name[name]
    return None


def _guard(name: str, fn, cfg: Mapping[str, Any]) -> list[Block]:
    try:
        return fn(cfg)
    except Exception as exc:
        log.info("skip report section %s: %s: %s", name, type(exc).__name__, exc)
        return [("h2", name), ("p", f"{name}: not measured ({type(exc).__name__}: {exc}).")]


def _section_objective(_cfg: Mapping[str, Any]) -> list[Block]:
    return [
        ("h1", "DINO-MAC Lite report"),
        ("p", "Every number below is copied from a file written by this project. Where that file is absent, the text says not measured."),
        ("h2", "Objective and scope"),
        ("p",
         "The question is whether DINOv3-Small with LoRA and a MAC head keeps robustness to image degradations at low compute, compared with a CLS-head baseline trained under the same budget."),
        ("p",
         "The dataset is Hemg/deepfake-and-real-images. This is not a paper reproduction, it makes no cross-dataset claim, and it makes no claim against a challenge result."),
    ]


def _section_environment(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Environment")]
    path = plots.find_doctor_path(cfg)
    if path is None:
        blocks.append(("p", "Environment from doctor: not measured (logs/doctor.json and runs/doctor.json were not found)."))
    else:
        payload = plots._read_json(path)
        if not isinstance(payload, dict):
            blocks.append(("p", f"Environment: not measured ({path.name} is not a JSON object)."))
        else:
            blocks.append(("p", f"Source: `{path.as_posix()}`."))
            blocks.append(("table", ["field", "value"], [
                ["time", _md_cell(payload.get("time"))],
                ["passed", _md_cell(payload.get("passed"))],
                ["fallback", _md_cell(payload.get("fallback"))],
            ]))
            checks = payload.get("checks")
            if isinstance(checks, list) and checks:
                rows = []
                for check in checks:
                    if not isinstance(check, dict):
                        continue
                    rows.append([
                        _md_cell(check.get("name")),
                        _md_cell(check.get("ok")),
                        _md_cell(check.get("required")),
                        _md_cell(check.get("detail")),
                    ])
                blocks.append(("p", "Doctor checks:"))
                blocks.append(("table", ["check", "ok", "required", "detail"], rows or [["not measured", "not measured", "not measured", "not measured"]]))
            else:
                blocks.append(("p", "Doctor checks: not measured."))
    probe = plots._path(cfg, "runs_dir", "runs") / "probe" / "probe.json"
    if probe.is_file():
        payload = plots._read_json(probe)
        env = payload.get("environment") if isinstance(payload, dict) else None
        if isinstance(env, dict) and env:
            rows = [[_md_cell(k), _md_cell(v)] for k, v in env.items() if not isinstance(v, (dict, list))]
            blocks.append(("p", f"Probe environment recorded in `{probe.as_posix()}`:"))
            blocks.append(("table", ["field", "value"], rows or [["not measured", "not measured"]]))
        else:
            blocks.append(("p", "Probe environment: not measured (probe.json has no environment object)."))
    else:
        blocks.append(("p", "Probe environment: not measured (runs/probe/probe.json was not found)."))
    return blocks


def _count_table(title: str, counts: Any) -> list[Block]:
    if not isinstance(counts, dict):
        return [("p", f"{title}: not measured.")]
    rows = []
    for split, blob in counts.items():
        if not isinstance(blob, dict):
            continue
        rows.append([_md_cell(split), _md_cell(blob.get("real")), _md_cell(blob.get("fake"))])
    if not rows:
        return [("p", f"{title}: not measured.")]
    return [("p", title + ":"), ("table", ["split", "real", "fake"], rows)]


def _section_audit(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Data audit")]
    path = plots._path(cfg, "data_dir", "data") / "audit.json"
    if not path.is_file():
        blocks.append(("p", "Data audit: not measured (data/audit.json was not found)."))
        return blocks
    audit = plots._read_json(path)
    if not isinstance(audit, dict):
        blocks.append(("p", "Data audit: not measured (data/audit.json is not a JSON object)."))
        return blocks
    blocks.append(("p", f"Source: `{path.as_posix()}`."))
    for key in ("status", "path_decision", "split_names"):
        blocks.append(("p", f"{key}: {_show(audit.get(key))}."))
    layout = audit.get("layout")
    if isinstance(layout, dict):
        blocks.append(("p", "Recorded layout:"))
        blocks.append(("table", ["field", "value"], [[_md_cell(k), _md_cell(v)] for k, v in layout.items()]))
    else:
        blocks.append(("p", "Recorded layout: not measured."))
    blocks.extend(_count_table("Raw counts", audit.get("raw_counts")))
    dedup = audit.get("dedup") if isinstance(audit.get("dedup"), dict) else {}
    blocks.extend(_count_table("Kept counts after dedup", dedup.get("kept_counts")))
    summary_keys = ("n_input", "n_kept", "n_excluded", "n_conflicting_hashes", "cross_split_hash_overlap")
    if dedup:
        blocks.append(("table", ["field", "value"], [[key, _md_cell(dedup.get(key))] for key in summary_keys]))
        reasons = dedup.get("exclusions_by_reason")
        if isinstance(reasons, dict) and reasons:
            blocks.append(("table", ["exclusion reason", "images"], [[_md_cell(k), _md_cell(v)] for k, v in reasons.items()]))
        else:
            blocks.append(("p", "Exclusions by reason: not measured."))
        n_paths = len(dedup["exclusions"]) if isinstance(dedup.get("exclusions"), list) else None
        if n_paths is None:
            blocks.append(("p", "Individual exclusion paths: not measured."))
        else:
            blocks.append(("p", f"Individual exclusion paths: {n_paths} stored in data/audit.json and not repeated here."))
    else:
        blocks.append(("p", "Dedup summary: not measured."))
    crop = audit.get("crop_policy")
    if isinstance(crop, dict):
        blocks.append(("p", "Crop policy recorded in the audit:"))
        blocks.append(("table", ["field", "value"], [[_md_cell(k), _md_cell(v)] for k, v in crop.items()]))
    else:
        blocks.append(("p", "Crop policy: not measured."))
    subsets = audit.get("subsets")
    if isinstance(subsets, dict):
        blocks.append(("p", f"Subset seed: {_show(subsets.get('seed'))}."))
        actual = subsets.get("actual")
        if isinstance(actual, dict):
            blocks.append(("table", ["subset", "images"], [[_md_cell(k), _md_cell(v)] for k, v in actual.items()]))
        else:
            blocks.append(("p", "Subset sizes: not measured."))
    else:
        blocks.append(("p", "Subsets: not measured."))
    return blocks


def _section_method(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Method")]
    blocks.append(("p",
                   "The notes in this section are settings read from the config files. They are not measured outcomes."))
    shared = [
        ["image_size (px)", _show(cfg.get("image_size"))],
        ["seed", _show(cfg.get("seed"))],
        ["backbone", _show(cfg.get("backbone"))],
        ["base_backbone", _show(cfg.get("base_backbone"))],
        ["dataset_root", _show(cfg.get("dataset_root"))],
    ]
    model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    lora = model.get("lora") if isinstance(model.get("lora"), dict) else {}
    shared.extend([
        ["lora.rank", _show(lora.get("rank"))],
        ["lora.alpha", _show(lora.get("alpha"))],
        ["lora.start_block", _show(lora.get("start_block"))],
        ["lora.dropout", _show(lora.get("dropout"))],
    ])
    train = cfg.get("train") if isinstance(cfg.get("train"), dict) else {}
    for key in ("effective_batch", "target_minutes", "samples_seen", "microbatch", "precision", "seed", "corruption_seed"):
        shared.append([f"train.{key}", _show(train.get(key))])
    loss = cfg.get("loss") if isinstance(cfg.get("loss"), dict) else {}
    for key in ("use_supcon", "use_aux", "supcon_weight", "supcon_temperature", "aux_weight", "pos_weight"):
        shared.append([f"loss.{key}", _show(loss.get(key))])
    ev = cfg.get("eval") if isinstance(cfg.get("eval"), dict) else {}
    shared.append(["eval.max_val_fpr", _show(ev.get("max_val_fpr"))])
    tier0 = cfg.get("tier0") if isinstance(cfg.get("tier0"), dict) else {}
    shared.append(["tier0.seeds", _show(tier0.get("seeds"))])
    shared.append(["tier0.epochs", _show(tier0.get("epochs"))])
    blocks.append(("table", ["setting", "configured value"], shared))
    blocks.append(("p",
                   "The operating point is the smallest threshold whose false-positive rate on clean validation reals is at most eval.max_val_fpr. That threshold is frozen before test evaluation."))
    for name, filename in (("F1", "f1_cls.yaml"), ("F2", "f2_mac.yaml")):
        path = PROJECT_ROOT / "configs" / "tier1" / filename
        loaded = None
        if path.is_file():
            try:
                loaded = load_config(path)
            except Exception as exc:
                log.info("skip config %s: %s", path, exc)
                blocks.append(("p", f"{name} config: not measured ({type(exc).__name__}: {exc})."))
                continue
        if not isinstance(loaded, dict):
            blocks.append(("p", f"{name} config: not measured ({path.as_posix()} was not found)."))
            continue
        m = loaded.get("model") if isinstance(loaded.get("model"), dict) else {}
        ls = loaded.get("loss") if isinstance(loaded.get("loss"), dict) else {}
        tr = loaded.get("train") if isinstance(loaded.get("train"), dict) else {}
        blocks.append(("p",
                       f"{name} ({filename}): head_type={_show(m.get('head_type'))}, "
                       f"n_aux_heads={_show(m.get('n_aux_heads'))}, use_supcon={_show(ls.get('use_supcon'))}, "
                       f"use_aux={_show(ls.get('use_aux'))}, samples_seen={_show(tr.get('samples_seen'))}, "
                       f"microbatch={_show(tr.get('microbatch'))}, precision={_show(tr.get('precision'))}, "
                       f"seed={_show(tr.get('seed'))}."))
    blocks.append(("p",
                   "Seen evaluation conditions in dinomac.corruptions: " + ", ".join(plots.SEEN_NAMES) + "."))
    blocks.append(("p",
                   "Unseen evaluation conditions in dinomac.corruptions: " + ", ".join(plots.UNSEEN_NAMES) + "."))
    blocks.append(("p",
                   "Tier 0 head ablations are frozen-feature runs. They are a separate measurement from the fine-tuned F1 and F2 runs."))
    return blocks


def _ordered_conditions(metrics: Mapping[str, Any]) -> list[str]:
    conds = metrics.get("conditions") if isinstance(metrics.get("conditions"), dict) else {}
    names = [c for c in plots.EVAL_CONDITIONS if c in conds]
    names += sorted(str(k) for k in conds if k not in names)
    return names


def _metric_row(name: str, blob: Any) -> list[str]:
    if not isinstance(blob, dict):
        return [_md_cell(name)] + ["not measured"] * len(_METRIC_COLS)
    cm = blob.get("confusion_matrix") if isinstance(blob.get("confusion_matrix"), dict) else {}
    values = []
    for key in _METRIC_COLS:
        if key in {"tn", "fp", "fn", "tp"}:
            values.append(_md_cell(cm.get(key) if cm else None))
        else:
            values.append(_md_cell(blob.get(key)))
    return [_md_cell(name), *values]


def _section_results(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Results")]
    runs = plots._path(cfg, "runs_dir", "runs")
    if not runs.is_dir():
        blocks.append(("p", f"Results: not measured ({runs.as_posix()} does not exist)."))
    bundles = plots.discover_eval(cfg)
    if not bundles:
        blocks.append(("p", "Per-model metrics.json: not measured (no metrics.json under runs/)."))
    for bundle in bundles:
        blocks.append(("h3", f"{bundle['display']} ({bundle['model']})"))
        blocks.append(("p", f"Source: `{Path(bundle['metrics_path']).as_posix()}`."))
        metrics = bundle["metrics"]
        names = _ordered_conditions(metrics)
        conds = metrics.get("conditions") if isinstance(metrics.get("conditions"), dict) else {}
        if not names:
            blocks.append(("p", "Condition metrics: not measured."))
        else:
            rows = [_metric_row(name, conds.get(name)) for name in names]
            blocks.append(("table", ["condition", *_METRIC_COLS], rows))
        summary = metrics.get("summary") if isinstance(metrics.get("summary"), dict) else None
        if summary:
            rows = [[_md_cell(k), _md_cell(v)] for k, v in summary.items() if not isinstance(v, (dict, list))]
            blocks.append(("p", "Summary object stored in the file:"))
            blocks.append(("table", ["field", "value"], rows or [["not measured", "not measured"]]))
        else:
            blocks.append(("p", "Summary object: not measured."))
        threshold = metrics.get("threshold")
        blocks.append(("p", f"Frozen threshold recorded in this file: {_show(threshold)}."))

    blocks.extend(_history_blocks(cfg))
    blocks.extend(_tier0_blocks(cfg))
    blocks.extend(_probe_blocks(cfg))
    blocks.extend(_leakage_blocks(cfg))
    blocks.extend(_benchmark_blocks(cfg))
    blocks.extend(_stage_blocks(cfg))
    return blocks


def _history_blocks(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h3", "Training history")]
    found = False
    runs = plots._path(cfg, "runs_dir", "runs")
    for name in ("f1_cls", "f2_mac"):
        path = runs / name / "history.csv"
        if not path.is_file():
            blocks.append(("p", f"{name} history: not measured ({path.as_posix()} was not found)."))
            continue
        found = True
        rows = plots._read_csv(path)
        blocks.append(("p", f"{name}: {len(rows)} logged rows in `{path.as_posix()}`."))
        if not rows:
            blocks.append(("p", f"{name} history values: not measured (header only)."))
            continue
        interesting = ["loss", "loss_final", "grad_norm", "val_mean_auc", "val_auc_clean"]
        interesting += [k for k in rows[0] if k.startswith("val_auc_")]
        table = []
        for key in interesting:
            if key not in rows[0]:
                continue
            vals = [v for v in (_finite(r.get(key)) for r in rows) if v is not None]
            if not vals:
                table.append([key, "not measured", "not measured", "not measured", "0"])
                continue
            table.append([key, _md_cell(vals[0]), _md_cell(vals[-1]), _md_cell(max(vals)), str(len(vals))])
        blocks.append(("p", "Finite values in the logged columns (first, last, and maximum over the logged rows):"))
        blocks.append(("table", ["column", "first finite", "last finite", "maximum", "finite rows"], table or [["not measured", "not measured", "not measured", "not measured", "not measured"]]))
    if not found:
        blocks.append(("p", "Training history: not measured."))
    return blocks


def _tier0_blocks(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h3", "Tier 0 head ablation")]
    summary, results = plots._tier0_tables(cfg)
    if summary is None and results is None:
        blocks.append(("p", "Tier 0 tables: not measured (runs/tier0/summary.csv and results.csv were not found)."))
        return blocks
    for label, path in (("summary", summary), ("results", results)):
        if path is None:
            blocks.append(("p", f"Tier 0 {label}.csv: not measured."))
            continue
        rows = plots._read_csv(path)
        if not rows:
            blocks.append(("p", f"Tier 0 {label}.csv: not measured (no data rows in {path.as_posix()})."))
            continue
        header = list(rows[0].keys())
        blocks.append(("p", f"Tier 0 {label} from `{path.as_posix()}`:"))
        blocks.append(("table", header, [[_md_cell(r.get(col)) for col in header] for r in rows]))
    return blocks


def _probe_blocks(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h3", "Probe")]
    path = plots._path(cfg, "runs_dir", "runs") / "probe" / "probe.json"
    if not path.is_file():
        blocks.append(("p", "Probe: not measured (runs/probe/probe.json was not found)."))
        return blocks
    payload = plots._read_json(path)
    if not isinstance(payload, dict):
        blocks.append(("p", "Probe: not measured (probe.json is not a JSON object)."))
        return blocks
    scalar_keys = ("precision", "microbatch", "sustained_ips", "best_cpu_ips", "workers", "N_seen",
                   "limiting_factor", "fallback_required", "budget_ips", "target_minutes")
    blocks.append(("p", f"Source: `{path.as_posix()}`."))
    blocks.append(("table", ["field", "value"], [[key, _md_cell(payload.get(key))] for key in scalar_keys]))
    throughput = payload.get("throughput")
    if isinstance(throughput, list) and throughput:
        cols = ["microbatch", "fwd_ips", "fwdbwd_ips", "peak_reserved_gib", "peak_allocated_gib"]
        rows = []
        for item in throughput:
            if isinstance(item, dict):
                rows.append([_md_cell(item.get(col)) for col in cols])
        blocks.append(("p", "Throughput rows stored in probe.json:"))
        blocks.append(("table", cols, rows or [["not measured"] * len(cols)]))
    else:
        blocks.append(("p", "Throughput rows: not measured."))
    return blocks


def _leakage_blocks(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h3", "Leakage check")]
    path = plots.find_leakage_path(cfg)
    if path is None:
        blocks.append(("p", "Leakage check: not measured (no leakage json under runs/)."))
        return blocks
    payload = plots._read_json(path)
    if not isinstance(payload, dict):
        blocks.append(("p", "Leakage check: not measured (the json file is not an object)."))
        return blocks
    blocks.append(("p", f"Source: `{path.as_posix()}`."))
    rows = []
    for key, value in payload.items():
        if isinstance(value, list):
            rows.append([_md_cell(key), f"{len(value)} values stored in the file"])
        elif isinstance(value, dict):
            rows.append([_md_cell(key), "nested object stored in the file"])
        else:
            rows.append([_md_cell(key), _md_cell(value)])
    blocks.append(("table", ["field", "value"], rows or [["not measured", "not measured"]]))
    return blocks


def _benchmark_blocks(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h3", "Latency and VRAM")]
    path, records = plots.load_benchmark_records(cfg)
    if path is None:
        blocks.append(("p", "Latency: not measured (runs/eval/benchmark.json and runs/benchmark.json were not found)."))
        return blocks
    blocks.append(("p", f"Source: `{path.as_posix()}`."))
    if not records:
        blocks.append(("p", "Median batch-1 latency: not measured (no latency field was found in the benchmark file)."))
        return blocks
    rows = []
    for rec in records:
        rows.append([
            _md_cell(rec["model"]),
            _md_cell(rec["precision"]),
            _md_cell(rec["backbone"]),
            _md_cell(rec["latency_s"]),
            _md_cell(rec["peak_vram_gib"]),
            _md_cell(rec["macro_auc"]),
        ])
    blocks.append(("table",
                   ["model", "precision", "backbone class", "median batch-1 latency (s)", "peak VRAM (GiB)", "macro AUC in file"],
                   rows))
    return blocks


def _stage_blocks(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h3", "Stage wall-clock")]
    records = plots.latest_stage_records(cfg)
    path = plots._path(cfg, "logs_dir", "logs") / "stage_times.jsonl"
    if not records:
        blocks.append(("p", f"Stage timings: not measured ({path.as_posix()} was not found or has no stage records)."))
        return blocks
    blocks.append(("p", f"Last logged row per stage in `{path.as_posix()}`:"))
    rows = []
    for stage, rec in records.items():
        seconds = _finite(rec.get("seconds"))
        rows.append([
            _md_cell(stage),
            _md_cell(seconds),
            _md_cell(None if seconds is None else seconds / 60.0),
            _md_cell(rec.get("planned_minutes")),
            _md_cell(rec.get("status")),
            _md_cell(rec.get("start")),
        ])
    blocks.append(("table", ["stage", "seconds", "minutes", "planned minutes", "status", "start"], rows))
    return blocks


def _fmt_pair(summary: Mapping[str, Any] | None, key: str) -> str:
    if not summary or key not in summary:
        return "not measured"
    return _show(summary.get(key))


def _section_acceptance(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [
        ("h2", "Acceptance"),
        ("p", "PASS or FAIL is decided from the files named in the evidence column. A missing file is a FAIL, except C5 when a latency file reports an absolute latency without both a Small and a Base measurement."),
    ]
    rows = [
        ["C0", "Probe, materialize, extract, tier 0, both Tier 1 runs, and evaluate finish within 4 hours", *_c0(cfg)],
        ["C1", "Lower end of the paired 95% interval of F2 minus F1 macro corrupted AUC on the 15 seen conditions is above 0", *_c1(cfg)],
        ["C2", "F2 clean-to-macro-corrupted gap is no larger than F1's; worst-condition AUC is reported for both", *_c2(cfg)],
        ["C3", "F2 mean unseen AUC is no worse than F1's by more than 0.01", *_c3(cfg)],
        ["C4", "F2 clean AUC is within 0.005 of F1; FPR on test reals at the frozen threshold is reported", *_c4(cfg)],
        ["C5", "Small median batch-1 latency is at most half of Base, only when both were measured on this machine", *_c5(cfg)],
    ]
    blocks.append(("table", ["id", "criterion", "result", "evidence"], rows))
    return blocks


def _c0(cfg: Mapping[str, Any]) -> tuple[str, str]:
    records = plots.latest_stage_records(cfg)
    if not records:
        return "FAIL", "logs/stage_times.jsonl is missing or empty, so the stage timings are not measured."
    missing = []
    parts = []
    total = 0.0
    for stage in C0_STAGES:
        rec = records.get(stage)
        seconds = _finite(rec.get("seconds")) if isinstance(rec, dict) else None
        if seconds is None:
            missing.append(stage)
            continue
        total += seconds
        status = rec.get("status") if isinstance(rec, dict) else None
        parts.append(f"{stage}={seconds / 60.0:.3f} min (status {_show(status)})")
    detail = "; ".join(parts) if parts else "no stage seconds were logged"
    if missing:
        return "FAIL", f"timings missing for {', '.join(missing)}. Logged: {detail}. Sum uses the last row of each stage."
    hours = total / 3600.0
    result = "PASS" if total <= C0_LIMIT_S else "FAIL"
    return result, f"sum of last logged seconds is {total:.1f} s ({hours:.3f} h); limit is 4 h. {detail}."


def _c1(cfg: Mapping[str, Any]) -> tuple[str, str]:
    try:
        result = plots.f2_minus_f1_bootstrap(cfg)
    except ValueError as exc:
        return "FAIL", f"paired bootstrap could not be computed ({exc})."
    if result is None:
        return "FAIL", "missing predictions: runs/eval needs preds_<condition>.npz for f2_mac and f1_cls on all 15 seen conditions."
    lo = _finite(result.get("ci_low"))
    hi = _finite(result.get("ci_high"))
    point = _finite(result.get("point_diff"))
    mean = _finite(result.get("mean_diff"))
    n_cond = result.get("n_conditions")
    if lo is None or hi is None or point is None or mean is None:
        return "FAIL", "bootstrap file result has a non-finite interval."
    if n_cond != len(plots.SEEN_NAMES):
        return "FAIL", f"bootstrap used {n_cond} conditions; the criterion uses the 15 seen conditions."
    evidence = (
        f"point difference {_show(point)}, bootstrap mean {_show(mean)}, "
        f"95% interval [{_show(lo)}, {_show(hi)}], resamples {_show(result.get('n_resamples'))}, "
        f"seed {_show(result.get('seed'))}. The interval resamples test images only."
    )
    return ("PASS" if lo > 0.0 else "FAIL"), evidence


def _model_summaries(cfg: Mapping[str, Any]) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, str]:
    bundles = plots.discover_eval(cfg)
    f2 = _pick(bundles, plots.F2_NAMES)
    f1 = _pick(bundles, plots.F1_NAMES)
    if f2 is None or f1 is None:
        missing = []
        if f2 is None:
            missing.append("f2_mac")
        if f1 is None:
            missing.append("f1_cls")
        return None, None, "missing metrics.json for " + " and ".join(missing)
    return plots.robustness_from_metrics(f2["metrics"]), plots.robustness_from_metrics(f1["metrics"]), ""


def _c2(cfg: Mapping[str, Any]) -> tuple[str, str]:
    f2, f1, err = _model_summaries(cfg)
    if err:
        return "FAIL", err + "."
    if f2 is None or f1 is None:
        return "FAIL", "clean and seen-condition AUCs are not measured for F1 and F2."
    needed = ("seen_gap", "seen_worst_auc", "seen_worst_condition")
    missing = [f"{model}.{key}" for model, summary in (("F2", f2), ("F1", f1)) for key in needed if key not in summary]
    if missing:
        return "FAIL", "missing " + ", ".join(missing) + "."
    gap_ok = float(f2["seen_gap"]) <= float(f1["seen_gap"])
    evidence = (
        f"F2 seen gap {_show(f2['seen_gap'])} (worst {_show(f2['seen_worst_condition'])} AUC {_show(f2['seen_worst_auc'])}); "
        f"F1 seen gap {_show(f1['seen_gap'])} (worst {_show(f1['seen_worst_condition'])} AUC {_show(f1['seen_worst_auc'])})."
    )
    return ("PASS" if gap_ok else "FAIL"), evidence


def _c3(cfg: Mapping[str, Any]) -> tuple[str, str]:
    f2, f1, err = _model_summaries(cfg)
    if err:
        return "FAIL", err + "."
    if f2 is None or f1 is None or "unseen_mean_auc" not in f2 or "unseen_mean_auc" not in f1:
        return "FAIL", "mean unseen AUC is not measured for both F1 and F2."
    ok = float(f2["unseen_mean_auc"]) >= float(f1["unseen_mean_auc"]) - 0.01
    evidence = f"F2 unseen mean AUC {_show(f2['unseen_mean_auc'])}; F1 unseen mean AUC {_show(f1['unseen_mean_auc'])}."
    return ("PASS" if ok else "FAIL"), evidence


def _c4(cfg: Mapping[str, Any]) -> tuple[str, str]:
    f2, f1, err = _model_summaries(cfg)
    if err:
        return "FAIL", err + "."
    if f2 is None or f1 is None or "clean_auc" not in f2 or "clean_auc" not in f1:
        return "FAIL", "clean AUC is not measured for both F1 and F2."
    fpr2 = f2.get("clean_fpr_at_frozen_threshold")
    fpr1 = f1.get("clean_fpr_at_frozen_threshold")
    auc_ok = abs(float(f2["clean_auc"]) - float(f1["clean_auc"])) <= 0.005
    evidence = (
        f"F2 clean AUC {_show(f2['clean_auc'])}, FPR on test reals {_show(fpr2)}; "
        f"F1 clean AUC {_show(f1['clean_auc'])}, FPR on test reals {_show(fpr1)}."
    )
    if fpr2 is None or fpr1 is None:
        return "FAIL", evidence + " FPR is not measured for both models."
    return ("PASS" if auc_ok else "FAIL"), evidence


def _c5(cfg: Mapping[str, Any]) -> tuple[str, str]:
    path, records = plots.load_benchmark_records(cfg)
    if path is None:
        return "FAIL", "no latency file (looked for runs/eval/benchmark.json and runs/benchmark.json)."
    if not records:
        return "FAIL", f"{path.as_posix()} exists but contains no median batch-1 latency."
    listed = ", ".join(
        f"{r['model']}/{r['precision']} ({r['backbone']}) {r['latency_s']:.6g} s" for r in records
    )
    smalls = [r for r in records if r["backbone"] == "small"]
    bases = [r for r in records if r["backbone"] == "base"]
    if not smalls or not bases:
        return "not applicable / no comparative claim", f"Absolute median batch-1 latency: {listed}."
    small_pref = ("m0", "f2_mac", "f1_cls", "f2", "f1", "small")
    base_pref = ("e1", "base")

    def _prefer(cands: list[dict], names: Sequence[str]) -> list[dict]:
        for name in names:
            hits = [r for r in cands if r["model"] == name]
            if hits:
                return hits
        return cands

    s_cands = _prefer(smalls, small_pref)
    b_cands = _prefer(bases, base_pref)
    pair = None
    for small in s_cands:
        for base in b_cands:
            if small["precision"] == base["precision"]:
                pair = (small, base)
                break
        if pair:
            break
    if pair is None:
        pair = (s_cands[0], b_cands[0])
    small, base = pair
    ok = float(small["latency_s"]) <= 0.5 * float(base["latency_s"])
    evidence = (
        f"Compared {small['model']}/{small['precision']} {small['latency_s']:.6g} s with "
        f"{base['model']}/{base['precision']} {base['latency_s']:.6g} s. All measured latencies: {listed}."
    )
    return ("PASS" if ok else "FAIL"), evidence


def _section_figures(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Figures")]
    fig_dir = plots._path(cfg, "figures_dir", "figures")
    reports = plots._path(cfg, "reports_dir", "reports")
    n_found = 0
    for stem, sentence in _FIGURES:
        png = fig_dir / f"{stem}.png"
        if not png.is_file():
            log.info("skip embed %s: %s is missing", stem, png)
            continue
        n_found += 1
        rel = Path(os.path.relpath(png, reports)).as_posix()
        blocks.append(("img", stem, rel, sentence))
    if n_found == 0:
        blocks.append(("p", f"No figure PNGs were found in {fig_dir.as_posix()}."))
    else:
        missing = [stem for stem, _ in _FIGURES if not (fig_dir / f"{stem}.png").is_file()]
        if missing:
            blocks.append(("p", "Figures not written because their source files were missing: " + ", ".join(missing) + "."))
    return blocks


def _section_deviations(_cfg: Mapping[str, Any]) -> list[Block]:
    path = PROJECT_ROOT / "DEVIATIONS.md"
    blocks: list[Block] = [("h2", "Deviations")]
    if not path.is_file():
        blocks.append(("p", "Deviations: not measured (DEVIATIONS.md was not found)."))
        return blocks
    text = path.read_text(encoding="utf-8")
    blocks.append(("p", f"Contents of `{path.as_posix()}`:"))
    blocks.append(("code", text.rstrip("\n")))
    return blocks


def _section_limitations(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [
        ("h2", "Limitations"),
        ("ul", [
            "The study uses one dataset, Hemg/deepfake-and-real-images. It does not support a cross-dataset claim.",
            "This report is not a paper reproduction and is not a comparison with a challenge leaderboard.",
            "A paired bootstrap interval, when one is reported, resamples test images only. It does not include training-seed variance.",
            "Tier 0 numbers are frozen-feature measurements. They are separate from the fine-tuned F1 and F2 runs.",
            "Any quantity whose file is absent is marked not measured.",
        ]),
    ]
    notes = []
    for bundle in plots.discover_eval(cfg):
        summary = plots.robustness_from_metrics(bundle["metrics"]) or {}
        clean = _finite(summary.get("clean_auc"))
        if clean is not None and clean > 0.995:
            notes.append(f"{bundle['display']} clean AUC is {_show(clean)} in the saved summary, which is above 0.995, so the corrupted and unseen rows carry the comparison.")
    if notes:
        blocks.append(("ul", notes))
    return blocks


def _section_reproduce(_cfg: Mapping[str, Any]) -> list[Block]:
    commands = "\n".join([
        "$env:PYTHONUTF8 = \"1\"",
        "$env:MPLBACKEND = \"Agg\"",
        "$env:DINOMAC_CACHE = \"C:/MSA2_cache\"",
        "python -m dinomac doctor",
        "python -m dinomac audit --figures",
        "python -m dinomac materialize --figures",
        "python -m dinomac probe --figures",
        "python -m dinomac extract",
        "python -m dinomac tier0 --figures",
        "python -m dinomac train --exp f2_mac --supervise --figures",
        "python -m dinomac train --exp f1_cls --supervise --figures",
        "python -m dinomac evaluate --figures",
        "python -m dinomac benchmark --figures",
        "python -m dinomac report",
    ])
    return [
        ("h2", "Reproduction commands"),
        ("p", "Commands from the project README. They describe how to run the pipeline; they are not a record of what has already finished."),
        ("code", commands),
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "not a git repo"
    sha = (proc.stdout or "").strip()
    if proc.returncode != 0 or not sha:
        return "not a git repo"
    return sha


def _section_provenance(cfg: Mapping[str, Any]) -> list[Block]:
    blocks: list[Block] = [("h2", "Provenance")]
    rows: list[list[str]] = []
    data_dir = plots._path(cfg, "data_dir", "data")
    audit_path = data_dir / "audit.json"
    if audit_path.is_file():
        audit = plots._read_json(audit_path)
        if isinstance(audit, dict):
            for key in ("manifest_hash", "dedup_manifest_hash"):
                rows.append([key, _md_cell(audit.get(key)) if isinstance(audit.get(key), str) and audit.get(key) else "not measured"])
        else:
            rows.append(["manifest_hash", "not measured"])
    else:
        manifest = None
        for name in ("manifest_dedup.csv", "manifest.csv"):
            path = data_dir / name
            if path.is_file():
                manifest = path
                break
        if manifest is None:
            rows.append(["manifest_hash", "not measured"])
            rows.append(["dedup_manifest_hash", "not measured"])
        else:
            records = D.load_manifest(manifest)
            rows.append([f"manifest_hash ({manifest.name})", D.manifest_hash(records)])
            rows.append(["dedup_manifest_hash", "not measured"])
    try:
        rows.append(["config_hash (loaded cfg)", config_hash(dict(cfg))])
    except (TypeError, ValueError) as exc:
        log.info("skip config hash: %s", exc)
        rows.append(["config_hash (loaded cfg)", "not measured"])
    for relative in (
        "configs/base.yaml",
        "configs/tier1/f1_cls.yaml",
        "configs/tier1/f2_mac.yaml",
        "configs/generated/fast.yaml",
    ):
        path = PROJECT_ROOT / relative
        rows.append([f"sha256 {relative}", _sha256(path) if path.is_file() else "not measured"])
    train = cfg.get("train") if isinstance(cfg.get("train"), dict) else {}
    tier0 = cfg.get("tier0") if isinstance(cfg.get("tier0"), dict) else {}
    ev = cfg.get("eval") if isinstance(cfg.get("eval"), dict) else {}
    rows.append(["configured seed", _show(cfg.get("seed"))])
    rows.append(["configured train.seed", _show(train.get("seed"))])
    rows.append(["configured train.corruption_seed", _show(train.get("corruption_seed"))])
    rows.append(["configured tier0.seeds", _show(tier0.get("seeds"))])
    rows.append(["configured eval.bootstrap_seed", _show(ev.get("bootstrap_seed"))])
    rows.append(["git commit", _git_commit()])
    runs = plots._path(cfg, "runs_dir", "runs")
    frozen = sorted(runs.rglob("frozen.json")) if runs.is_dir() else []
    if not frozen:
        rows.append(["recorded frozen.json", "not measured"])
    for path in frozen:
        try:
            payload = plots._read_json(path)
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            log.info("skip frozen %s: %s", path, exc)
            rows.append([path.as_posix(), "not measured"])
            continue
        if not isinstance(payload, dict):
            rows.append([path.as_posix(), "not measured"])
            continue
        bits = ", ".join(
            f"{key}={_show(payload.get(key))}"
            for key in ("seed", "config_hash", "manifest_hash", "checkpoint_hash", "threshold")
        )
        rows.append([path.as_posix(), bits])
    blocks.append(("table", ["item", "value"], rows))
    return blocks


def _render_md(blocks: Sequence[Block]) -> str:
    lines: list[str] = []
    for block in blocks:
        kind = block[0]
        if kind == "h1":
            lines.extend(["", f"# {block[1]}", ""])
        elif kind == "h2":
            lines.extend(["", f"## {block[1]}", ""])
        elif kind == "h3":
            lines.extend(["", f"### {block[1]}", ""])
        elif kind == "p":
            lines.extend([block[1], ""])
        elif kind == "ul":
            lines.extend(f"- {item}" for item in block[1])
            lines.append("")
        elif kind == "table":
            header, rows = block[1], block[2]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("| " + " | ".join("---" for _ in header) + " |")
            for row in rows:
                cells = list(row) + ["not measured"] * (len(header) - len(row))
                lines.append("| " + " | ".join(cells[: len(header)]) + " |")
            lines.append("")
        elif kind == "code":
            fence = "```"
            while fence in block[1]:
                fence += "`"
            lines.extend([fence, block[1], fence, ""])
        elif kind == "img":
            _alt, src, caption = block[1], block[2], block[3]
            lines.extend([f"![{_alt}]({src})", "", caption, ""])
    return "\n".join(lines).lstrip("\n") + "\n"


def _render_html(blocks: Sequence[Block]) -> str:
    parts = [
        "<!DOCTYPE html>",
        "<html lang=\"en\">",
        "<head>",
        "<meta charset=\"utf-8\">",
        "<title>DINO-MAC Lite report</title>",
        "<style>",
        "body{font-family:Segoe UI,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;line-height:1.45;color:#222}",
        "img{max-width:100%;height:auto;border:1px solid #ddd}",
        "table{border-collapse:collapse;margin:0.6rem 0 1rem;width:100%}",
        "td,th{border:1px solid #ccc;padding:0.3rem 0.5rem;text-align:left;vertical-align:top}",
        "th{background:#f4f4f4}",
        "code,pre{font-family:Consolas,monospace}",
        "pre{background:#f6f6f6;padding:0.8rem;overflow:auto}",
        "figcaption{margin:0.3rem 0 1.2rem}",
        "</style>",
        "</head>",
        "<body>",
    ]
    for block in blocks:
        kind = block[0]
        if kind in {"h1", "h2", "h3"}:
            parts.append(f"<{kind}>{html.escape(block[1])}</{kind}>")
        elif kind == "p":
            parts.append(f"<p>{html.escape(block[1])}</p>")
        elif kind == "ul":
            items = "".join(f"<li>{html.escape(item)}</li>" for item in block[1])
            parts.append(f"<ul>{items}</ul>")
        elif kind == "table":
            header, rows = block[1], block[2]
            head = "".join(f"<th>{html.escape(col)}</th>" for col in header)
            body = []
            for row in rows:
                cells = list(row) + ["not measured"] * (len(header) - len(row))
                body.append("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells[: len(header)]) + "</tr>")
            parts.append(f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>")
        elif kind == "code":
            parts.append(f"<pre>{html.escape(block[1])}</pre>")
        elif kind == "img":
            alt, src, caption = block[1], block[2], block[3]
            parts.append(
                "<figure>"
                f"<img src=\"{html.escape(src, quote=True)}\" alt=\"{html.escape(alt, quote=True)}\">"
                f"<figcaption>{html.escape(caption)}</figcaption>"
                "</figure>"
            )
    parts.extend(["</body>", "</html>", ""])
    return "\n".join(parts)


def build_report(cfg: dict) -> dict:
    """Write the markdown and HTML reports. Returns ``{"md": path, "html": path}`` as strings."""
    reports = plots._path(cfg, "reports_dir", "reports")
    reports.mkdir(parents=True, exist_ok=True)
    blocks: list[Block] = []
    blocks += _section_objective(cfg)
    blocks += _guard("Environment", _section_environment, cfg)
    blocks += _guard("Data audit", _section_audit, cfg)
    blocks += _guard("Method", _section_method, cfg)
    blocks += _guard("Results", _section_results, cfg)
    blocks += _guard("Figures", _section_figures, cfg)
    blocks += _guard("Acceptance", _section_acceptance, cfg)
    blocks += _guard("Deviations", _section_deviations, cfg)
    blocks += _guard("Limitations", _section_limitations, cfg)
    blocks += _guard("Reproduction commands", _section_reproduce, cfg)
    blocks += _guard("Provenance", _section_provenance, cfg)
    md_path = reports / "REPORT.md"
    html_path = reports / "REPORT.html"
    md_path.write_text(_render_md(blocks), encoding="utf-8", newline="\n")
    html_path.write_text(_render_html(blocks), encoding="utf-8", newline="\n")
    log.info("wrote %s and %s", md_path, html_path)
    return {"md": str(md_path), "html": str(html_path)}
