"""Binary-classification metrics, operating-point selection and calibration helpers.

Conventions
-----------
* Fake = 1 (positive), Real = 0 (negative).
* ``y_score`` is a *probability of fake* in ``[0, 1]`` for everything that needs a
  probability (Brier, ECE, thresholding at the frozen operating point). Rank metrics
  (``roc_auc``) accept any monotone score (logits are fine).
* A sample is predicted positive when ``score >= threshold``.
* ``ece_score`` bins match :func:`sklearn.calibration.calibration_curve` with
  ``strategy="uniform"`` (``np.searchsorted`` against the interior edges, so a score
  equal to an edge belongs to the lower bin), weighted by bin population.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

# scipy / sklearn are only needed for a few training-eval helpers. Keep them lazy so
# Space inference (sigmoid / threshold helpers) can import this module without them.

__all__ = [
    "roc_auc",
    "average_precision",
    "brier_score",
    "ece_score",
    "sigmoid",
    "confusion_counts",
    "compute_binary_metrics",
    "find_threshold_fpr",
    "fpr_at_threshold",
    "tpr_at_fpr",
    "summarize_robustness",
]


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #

def _as_labels(y_true) -> np.ndarray:
    y = np.asarray(y_true).reshape(-1)
    if y.size == 0:
        raise ValueError("empty input")
    if y.dtype == bool:
        return y.astype(np.int64)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0 (real) and 1 (fake)")
    return y.astype(np.int64)


def _as_scores(y_score, n: int | None = None) -> np.ndarray:
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if n is not None and s.shape[0] != n:
        raise ValueError(f"y_score has {s.shape[0]} entries for {n} labels")
    if not np.isfinite(s).all():
        raise ValueError("y_score contains NaN or inf")
    return s


def _as_probs(y_score, n: int | None = None) -> np.ndarray:
    p = _as_scores(y_score, n)
    if p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("probabilities must lie in [0, 1]; pass sigmoid(logits)")
    return p


def sigmoid(x) -> np.ndarray:
    """Numerically stable float64 logistic function."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


# --------------------------------------------------------------------------- #
# Scalar metrics
# --------------------------------------------------------------------------- #

def roc_auc(y_true, y_score) -> float:
    """ROC-AUC via average ranks (identical to sklearn, handles ties). NaN if one class."""
    from scipy.stats import rankdata

    y = _as_labels(y_true)
    s = _as_scores(y_score, y.shape[0])
    n_pos = int(y.sum())
    n_neg = y.shape[0] - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)  # average ranks for ties
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true, y_score) -> float:
    from sklearn.metrics import average_precision_score

    y = _as_labels(y_true)
    s = _as_scores(y_score, y.shape[0])
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))


def brier_score(y_true, y_prob) -> float:
    """Mean squared error between predicted fake-probability and the 0/1 label."""
    y = _as_labels(y_true)
    p = _as_probs(y_prob, y.shape[0])
    return float(np.mean((p - y) ** 2))


def ece_score(y_true, y_prob, n_bins: int = 10) -> float:
    """Expected calibration error of the fake-probability, ``n_bins`` uniform bins.

    ``ECE = sum_b (n_b / N) * |frac_positives_b - mean_prob_b|`` over non-empty bins.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y = _as_labels(y_true)
    p = _as_probs(y_prob, y.shape[0])
    edges = np.linspace(0.0, 1.0 + 1e-8, n_bins + 1)
    ids = np.searchsorted(edges[1:-1], p)  # same binning as sklearn's calibration_curve
    n = y.shape[0]
    ece = 0.0
    for b in range(n_bins):
        m = ids == b
        nb = int(m.sum())
        if nb:
            ece += nb / n * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def confusion_counts(y_true, y_pred) -> dict[str, int]:
    y = _as_labels(y_true)
    yp = np.asarray(y_pred).reshape(-1).astype(bool)
    if yp.shape[0] != y.shape[0]:
        raise ValueError("y_pred and y_true differ in length")
    pos = y == 1
    return {
        "tn": int(np.sum(~pos & ~yp)),
        "fp": int(np.sum(~pos & yp)),
        "fn": int(np.sum(pos & ~yp)),
        "tp": int(np.sum(pos & yp)),
    }


def _ratio(num: float, den: float, zero: float = float("nan")) -> float:
    return float(num / den) if den > 0 else zero


def compute_binary_metrics(y_true, y_score, threshold: float) -> dict:
    """All headline metrics at a fixed operating point.

    ``y_score``: probability of fake. Returns ``roc_auc``, ``average_precision``,
    ``accuracy``, ``precision``, ``recall``, ``f1``, ``fpr``, ``fnr``,
    ``confusion_matrix`` (``{tn, fp, fn, tp}``), ``brier``, ``ece`` (10-bin), plus
    ``threshold``, ``n``, ``n_real``, ``n_fake``.

    Undefined ratios: ``precision``/``f1`` are 0.0 when nothing is predicted positive
    (sklearn ``zero_division=0``); ``recall``/``fpr``/``fnr`` are NaN when their class
    is absent.
    """
    y = _as_labels(y_true)
    p = _as_probs(y_score, y.shape[0])
    thr = float(threshold)
    cm = confusion_counts(y, p >= thr)
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    precision = _ratio(tp, tp + fp, zero=0.0)
    recall = _ratio(tp, tp + fn)
    denom = precision + recall
    f1 = 0.0 if (not math.isfinite(denom) or denom == 0.0) else 2.0 * precision * recall / denom
    return {
        "roc_auc": roc_auc(y, p),
        "average_precision": average_precision(y, p),
        "accuracy": float((tp + tn) / y.shape[0]),
        "precision": precision,
        "recall": recall,
        "f1": float(f1),
        "fpr": _ratio(fp, fp + tn),
        "fnr": _ratio(fn, fn + tp),
        "confusion_matrix": cm,
        "brier": brier_score(y, p),
        "ece": ece_score(y, p, 10),
        "threshold": thr,
        "n": int(y.shape[0]),
        "n_real": int(tn + fp),
        "n_fake": int(fn + tp),
    }


# --------------------------------------------------------------------------- #
# Operating points
# --------------------------------------------------------------------------- #

def find_threshold_fpr(y_true, y_score, max_fpr: float = 0.01) -> float:
    """Smallest threshold whose FPR on the *real* images (label 0) is ``<= max_fpr``.

    Only reals are used (labels 1 are ignored); a real is a false positive when
    ``score >= threshold``. Candidates are the observed real scores plus the next
    representable float above the largest one (so ``max_fpr = 0`` yields a threshold
    that rejects every real). Hence ``FPR(threshold) <= max_fpr`` holds *by
    construction* on the data passed in, ties included.
    """
    if not 0.0 <= max_fpr <= 1.0:
        raise ValueError("max_fpr must be in [0, 1]")
    y = _as_labels(y_true)
    s = _as_scores(y_score, y.shape[0])
    reals = np.sort(s[y == 0])
    n = reals.shape[0]
    if n == 0:
        raise ValueError("no real (label 0) samples to calibrate the threshold on")
    allowed = int(math.floor(max_fpr * n + 1e-9))  # max false positives
    if allowed >= n:
        return float(reals[0])  # every real may be flagged: the smallest observed score
    # Sorted ascending: reals[n - allowed - 1] is the (allowed+1)-th largest. A threshold
    # t flags `allowed` or fewer reals iff t > that value.
    pivot = reals[n - allowed - 1]
    above = reals[reals > pivot]
    thr = float(above[0]) if above.size else float(np.nextafter(reals[-1], np.inf))
    assert fpr_at_threshold(y, s, thr) <= max_fpr + 1e-12
    return thr


def fpr_at_threshold(y_true, y_score, threshold: float) -> float:
    y = _as_labels(y_true)
    s = _as_scores(y_score, y.shape[0])
    reals = s[y == 0]
    if reals.size == 0:
        return float("nan")
    return float(np.mean(reals >= threshold))


def tpr_at_fpr(y_true, y_score, max_fpr: float = 0.01) -> float:
    """Descriptive only: recall on the same data at the threshold that gives FPR <= max_fpr."""
    thr = find_threshold_fpr(y_true, y_score, max_fpr)
    y = _as_labels(y_true)
    s = _as_scores(y_score, y.shape[0])
    pos = s[y == 1]
    return float(np.mean(pos >= thr)) if pos.size else float("nan")


# --------------------------------------------------------------------------- #
# Aggregates across conditions
# --------------------------------------------------------------------------- #

def summarize_robustness(
    aucs: Mapping[str, float],
    seen: Sequence[str],
    unseen: Sequence[str],
    clean_key: str = "clean",
) -> dict[str, float]:
    """Clean-to-corrupted gap, mean and worst AUC for seen and unseen conditions.

    ``aucs`` maps condition name -> ROC-AUC. Conditions missing from ``aucs`` are an
    error (no silent partial summary).
    """
    missing = [c for c in (clean_key, *seen, *unseen) if c not in aucs]
    if missing:
        raise KeyError(f"missing conditions: {missing}")
    seen_v = np.array([aucs[c] for c in seen], dtype=np.float64)
    unseen_v = np.array([aucs[c] for c in unseen], dtype=np.float64)
    clean = float(aucs[clean_key])
    out = {
        "clean_auc": clean,
        "seen_mean_auc": float(seen_v.mean()),
        "seen_worst_auc": float(seen_v.min()),
        "seen_worst_condition": seen[int(seen_v.argmin())],
        "seen_gap": clean - float(seen_v.mean()),
    }
    if len(unseen):
        out.update(
            unseen_mean_auc=float(unseen_v.mean()),
            unseen_worst_auc=float(unseen_v.min()),
            unseen_worst_condition=unseen[int(unseen_v.argmin())],
            unseen_gap=clean - float(unseen_v.mean()),
        )
    return out
