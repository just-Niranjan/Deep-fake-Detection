"""Paired bootstrap for candidate-minus-reference metric differences.

Resampling unit: the test image (index). The *same* resampled indices are applied to
both models and, in the multi-condition (macro) case, to every condition. This is valid
because Test-S uses the identical images in every condition. The interval therefore
covers test-sampling variance only, not training-seed variance.
"""

from __future__ import annotations

from typing import Callable, Mapping

import numpy as np

from .metrics import roc_auc

__all__ = ["paired_bootstrap_diff", "macro_scores"]

MetricFn = Callable[[np.ndarray, np.ndarray], float]


def macro_scores(per_condition: Mapping[str, np.ndarray], order: list[str] | None = None) -> np.ndarray:
    """Stack ``{condition: scores[N]}`` into ``[C, N]`` (``order`` or sorted keys)."""
    keys = order if order is not None else sorted(per_condition)
    return np.stack([np.asarray(per_condition[k], dtype=np.float64) for k in keys])


def _as_matrix(x, name: str, keys: list[str] | None) -> tuple[np.ndarray, list[str] | None]:
    if isinstance(x, Mapping):
        keys = keys if keys is not None else sorted(x)
        missing = [k for k in keys if k not in x]
        if missing:
            raise KeyError(f"{name} is missing conditions {missing}")
        return macro_scores(x, keys), keys
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D [N], 2-D [C, N] or a dict of 1-D arrays")
    return arr, keys


def paired_bootstrap_diff(
    scores_a,
    scores_b,
    y_true,
    metric_fn: MetricFn = roc_auc,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
    return_samples: bool = False,
) -> dict:
    """Bootstrap ``metric(A) - metric(B)`` over test images (A = candidate, B = reference).

    Inputs
    ------
    ``scores_a`` / ``scores_b``: ``[N]`` (single condition), ``[C, N]`` or a dict
    ``{condition: [N]}``. ``y_true``: ``[N]`` (shared labels) or ``[C, N]`` / dict.

    With ``C > 1`` the statistic of each resample is the **macro average of
    ``metric_fn`` over the C conditions** (e.g. macro corrupted AUC); resamples whose
    metric is undefined (single-class draw) are ignored, conditions with an undefined
    value are skipped within a resample.

    Returns ``mean_diff`` (mean over resamples), ``ci_low`` / ``ci_high`` (percentile
    ``confidence`` interval), ``point_diff`` (full-sample difference), ``std``,
    ``n_resamples`` (valid), ``n_conditions``; with ``return_samples`` also ``samples``.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    a, keys = _as_matrix(scores_a, "scores_a", None)
    b, _ = _as_matrix(scores_b, "scores_b", keys)
    if a.shape != b.shape:
        raise ValueError(f"score shapes differ: {a.shape} vs {b.shape}")
    n_cond, n = a.shape

    if isinstance(y_true, Mapping):
        y, _ = _as_matrix(y_true, "y_true", keys)
    else:
        y = np.asarray(y_true)
        y = y[None, :] if y.ndim == 1 else y
    if y.shape[1] != n:
        raise ValueError(f"y_true has {y.shape[1]} samples, scores have {n}")
    if y.shape[0] == 1 and n_cond > 1:
        y = np.broadcast_to(y, (n_cond, n))
    if y.shape[0] != n_cond:
        raise ValueError(f"y_true has {y.shape[0]} conditions, scores have {n_cond}")
    y = y.astype(np.int64)

    def stat(idx: np.ndarray | None) -> tuple[float, float]:
        va, vb = [], []
        for c in range(n_cond):
            yc = y[c] if idx is None else y[c][idx]
            sa = a[c] if idx is None else a[c][idx]
            sb = b[c] if idx is None else b[c][idx]
            ma, mb = float(metric_fn(yc, sa)), float(metric_fn(yc, sb))
            if np.isfinite(ma) and np.isfinite(mb):
                va.append(ma)
                vb.append(mb)
        if not va:
            return float("nan"), float("nan")
        return float(np.mean(va)), float(np.mean(vb))

    pa, pb = stat(None)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        ma, mb = stat(idx)
        diffs[r] = ma - mb
    valid = diffs[np.isfinite(diffs)]
    if valid.size == 0:
        raise ValueError("every bootstrap resample was degenerate (metric undefined)")
    lo = (1.0 - confidence) / 2.0 * 100.0
    out = {
        "mean_diff": float(valid.mean()),
        "ci_low": float(np.percentile(valid, lo)),
        "ci_high": float(np.percentile(valid, 100.0 - lo)),
        "point_diff": float(pa - pb),
        "std": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "n_resamples": int(valid.size),
        "n_conditions": int(n_cond),
        "seed": int(seed),
    }
    if return_samples:
        out["samples"] = valid
    return out
