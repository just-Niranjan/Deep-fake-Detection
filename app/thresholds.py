"""Balanced (Youden) thresholds from validation scores only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from dinomac.metrics import sigmoid
from dinomac.serve import operating_rates, youden_threshold

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "thresholds.json"

MODELS = {
    "f1": "f1_cls",
    "f2": "f2_mac",
}

BALANCED_NOTE = "balanced was chosen on validation after the results were seen"
STRICT_NOTE = "Strict threshold was frozen on clean validation reals before test evaluation."


def _jsonable(value: float) -> float | None:
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):  # NaN
        return None
    return number


def build_thresholds(root: Path | None = None) -> dict[str, Any]:
    """Write ``app/thresholds.json``. The threshold value uses validation scores only."""
    root = Path(root) if root is not None else ROOT
    models: dict[str, Any] = {}
    for key, run_name in MODELS.items():
        run = root / "runs" / run_name
        with open(run / "frozen.json", "r", encoding="utf-8") as handle:
            frozen = json.load(handle)
        val = np.load(run / "val_clean_scores.npz")
        labels = np.asarray(val["labels"])
        probs = sigmoid(np.asarray(val["logits"], dtype=np.float64))
        balanced, j_stat = youden_threshold(labels, probs)
        strict = float(frozen["threshold"])
        val_rates_b = operating_rates(labels, probs, balanced)
        val_rates_s = operating_rates(labels, probs, strict)
        test_path = root / "runs" / "eval" / run_name / "preds_clean.npz"
        test_block: dict[str, Any]
        if test_path.is_file():
            test = np.load(test_path)
            t_labels = np.asarray(test["labels"])
            t_probs = sigmoid(np.asarray(test["logits"], dtype=np.float64))
            at_strict = operating_rates(t_labels, t_probs, strict)
            at_balanced = operating_rates(t_labels, t_probs, balanced)
            test_block = {
                "strict": {**{k: _jsonable(v) if k != "n" else int(v) for k, v in at_strict.items()}, "note": STRICT_NOTE},
                "balanced": {
                    **{k: _jsonable(v) if k != "n" else int(v) for k, v in at_balanced.items()},
                    "note": BALANCED_NOTE,
                },
            }
        else:
            test_block = {
                "strict": {"fpr": None, "recall": None, "n": None, "note": "not available"},
                "balanced": {"fpr": None, "recall": None, "n": None, "note": "not available"},
            }
        models[key] = {
            "strict": {
                "value": strict,
                "source": f"runs/{run_name}/frozen.json",
                "rule": "smallest threshold with false-positive rate at most 1% on clean validation reals",
                "validation_fpr": _jsonable(val_rates_s["fpr"]),
                "validation_recall": _jsonable(val_rates_s["recall"]),
            },
            "balanced": {
                "value": balanced,
                "j": j_stat,
                "source": f"runs/{run_name}/val_clean_scores.npz",
                "rule": "maximize TPR minus FPR on validation scores only; ties keep the lower threshold",
                "validation_fpr": _jsonable(val_rates_b["fpr"]),
                "validation_recall": _jsonable(val_rates_b["recall"]),
                "n_validation": int(labels.shape[0]),
            },
            "test_at_strict": test_block["strict"],
            "test_at_balanced": test_block["balanced"],
        }
    payload = {
        "models": models,
        "label": "Fake is class 1. Scores are sigmoid(final-head logit).",
        "test_labels_used_to_choose_threshold": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(OUT)
    return payload


def load_thresholds() -> dict[str, Any]:
    if not OUT.is_file():
        return build_thresholds()
    with open(OUT, "r", encoding="utf-8") as handle:
        return json.load(handle)
