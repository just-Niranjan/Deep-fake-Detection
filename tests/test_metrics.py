"""Metrics, thresholding and paired bootstrap against sklearn / hand computation."""

import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from dinomac.metrics import (
    brier_score, compute_binary_metrics, ece_score, find_threshold_fpr, fpr_at_threshold,
    roc_auc, sigmoid, summarize_robustness,
)
from dinomac.stats import paired_bootstrap_diff


def synth(n=4000, sep=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    logit = rng.normal(0, 1, n) + sep * (2 * y - 1)
    return y, sigmoid(logit)


def test_binary_metrics_match_sklearn():
    y, p = synth()
    thr = 0.4
    m = compute_binary_metrics(y, p, thr)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    assert m["confusion_matrix"] == {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert m["average_precision"] == pytest.approx(average_precision_score(y, p))
    assert m["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert m["precision"] == pytest.approx(precision_score(y, pred))
    assert m["recall"] == pytest.approx(recall_score(y, pred))
    assert m["f1"] == pytest.approx(f1_score(y, pred))
    assert m["fpr"] == pytest.approx(fp / (fp + tn))
    assert m["fnr"] == pytest.approx(fn / (fn + tp))
    assert m["brier"] == pytest.approx(brier_score_loss(y, p))


def test_auc_with_ties_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500), 1)  # many ties
    assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_ece_matches_sklearn_binning_and_hand_value():
    y, p = synth(seed=3)
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="uniform")
    edges = np.linspace(0.0, 1.0 + 1e-8, 11)
    counts = np.bincount(np.searchsorted(edges[1:-1], p), minlength=10)
    counts = counts[counts > 0]
    expected = float(np.sum(counts / len(y) * np.abs(frac - mean)))
    assert ece_score(y, p) == pytest.approx(expected, abs=1e-12)
    # hand example: one bin (all p = 0.8), 5 of 10 positive -> |0.5 - 0.8| = 0.3
    assert ece_score([1] * 5 + [0] * 5, [0.8] * 10) == pytest.approx(0.3)
    assert brier_score([1, 0], [0.9, 0.2]) == pytest.approx((0.01 + 0.04) / 2)


def test_threshold_gives_fpr_at_most_one_percent_by_construction():
    for seed in range(5):
        y, p = synth(n=3000, sep=0.5, seed=seed)
        thr = find_threshold_fpr(y, p, 0.01)
        assert fpr_at_threshold(y, p, thr) <= 0.01
        # smallest: the next lower observed real score would break the constraint
        reals = np.sort(p[y == 0])
        lower = reals[reals < thr]
        if lower.size:
            assert fpr_at_threshold(y, p, lower[-1]) > 0.01


def test_threshold_with_ties_and_zero_fpr():
    y = np.array([0] * 100 + [1] * 10)
    p = np.concatenate([np.full(100, 0.5), np.full(10, 0.9)])  # all reals tied
    thr = find_threshold_fpr(y, p, 0.01)
    assert fpr_at_threshold(y, p, thr) == 0.0 and thr > 0.5
    thr0 = find_threshold_fpr(y, p, 0.0)
    assert fpr_at_threshold(y, p, thr0) == 0.0


def test_threshold_ignores_fake_scores():
    y, p = synth(seed=7)
    p2 = p.copy()
    p2[y == 1] = np.random.default_rng(0).random((y == 1).sum())
    assert find_threshold_fpr(y, p, 0.01) == find_threshold_fpr(y, p2, 0.01)


def test_single_class_and_validation():
    assert np.isnan(roc_auc([0, 0], [0.1, 0.2]))
    with pytest.raises(ValueError):
        brier_score([0, 1], [0.5, 1.5])
    with pytest.raises(ValueError):
        roc_auc([0, 2], [0.1, 0.2])


def test_summarize_robustness():
    aucs = {"clean": 0.99, "a": 0.9, "b": 0.8, "u": 0.7}
    s = summarize_robustness(aucs, ["a", "b"], ["u"])
    assert s["seen_mean_auc"] == pytest.approx(0.85)
    assert s["seen_worst_condition"] == "b" and s["unseen_gap"] == pytest.approx(0.29)
    with pytest.raises(KeyError):
        summarize_robustness(aucs, ["a", "zzz"], [])


def test_paired_bootstrap_contains_true_difference():
    rng = np.random.default_rng(0)
    n = 3000
    y = rng.integers(0, 2, n)
    a = rng.normal(size=n) + 1.2 * y
    b = rng.normal(size=n) + 0.8 * y
    true = roc_auc_score(y, a) - roc_auc_score(y, b)
    r = paired_bootstrap_diff(a, b, y, roc_auc, n_resamples=400, seed=1)
    assert r["ci_low"] < true < r["ci_high"] and r["ci_low"] > 0
    assert r["point_diff"] == pytest.approx(true)
    assert abs(r["mean_diff"] - true) < 0.01
    again = paired_bootstrap_diff(a, b, y, roc_auc, n_resamples=400, seed=1)
    assert again["ci_low"] == r["ci_low"]  # seeded


def test_paired_bootstrap_macro_over_conditions():
    rng = np.random.default_rng(2)
    n, c = 1500, 4
    y = rng.integers(0, 2, n)
    a = np.stack([rng.normal(size=n) + (1.0 - 0.1 * k) * y for k in range(c)])
    b = np.stack([rng.normal(size=n) + (0.7 - 0.1 * k) * y for k in range(c)])
    true = np.mean([roc_auc_score(y, a[k]) - roc_auc_score(y, b[k]) for k in range(c)])
    r = paired_bootstrap_diff(a, b, y, n_resamples=200, seed=3)
    assert r["n_conditions"] == c and r["ci_low"] < true < r["ci_high"]
    rd = paired_bootstrap_diff({f"c{k}": a[k] for k in range(c)}, {f"c{k}": b[k] for k in range(c)}, y,
                               n_resamples=200, seed=3)
    assert rd["mean_diff"] == pytest.approx(r["mean_diff"])
    null = paired_bootstrap_diff(a, a, y, n_resamples=50, seed=3)
    assert null["ci_low"] == null["ci_high"] == 0.0
