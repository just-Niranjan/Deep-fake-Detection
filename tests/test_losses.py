"""Phase 4 gate (with test_model.py): SupCon and total loss."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from dinomac import losses as L

T = 0.1


def reference_supcon(features: np.ndarray, labels: np.ndarray, temperature: float = T) -> float:
    """Independent, loop-based SupCon (Khosla et al.), single view, self-pairs excluded,
    anchors without a same-class positive omitted."""
    z = features.astype(np.float64)
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    sim = z @ z.T / temperature
    n = len(z)
    per_anchor = []
    for i in range(n):
        positives = [p for p in range(n) if p != i and labels[p] == labels[i]]
        if not positives:
            continue  # anchor omitted
        denom = sum(math.exp(sim[i, a]) for a in range(n) if a != i)
        per_anchor.append(-np.mean([math.log(math.exp(sim[i, p]) / denom) for p in positives]))
    return float(np.mean(per_anchor)) if per_anchor else 0.0


def _feats(n: int, d: int = 16, seed: int = 0, device="cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g).to(device)


# --------------------------------------------------------------------------- #
# SupCon
# --------------------------------------------------------------------------- #


def test_defaults_match_spec():
    assert L.SUPCON_WEIGHT == pytest.approx(1 / 16)
    assert L.AUX_WEIGHT == pytest.approx(0.25)
    assert L.MIN_SUPCON_BATCH == 3
    import inspect

    assert inspect.signature(L.supervised_contrastive_loss).parameters["temperature"].default == 0.1


@pytest.mark.parametrize("labels", [[0, 0, 1, 1, 0, 1], [0, 0, 0, 1, 1, 1, 0, 1], [1, 0, 0]])
def test_supcon_matches_independent_reference(labels, device):
    f = _feats(len(labels), seed=len(labels), device=device)
    got = L.supervised_contrastive_loss(f, torch.tensor(labels, device=device)).item()
    assert got == pytest.approx(reference_supcon(f.cpu().numpy(), np.array(labels)), rel=1e-5, abs=1e-6)


def test_supcon_omits_anchors_without_positive():
    # Three classes: class 2 has a single member -> that anchor has no positive and must be omitted,
    # i.e. the mean runs over the 4 anchors that have one (not over 5 with a zero).
    labels = np.array([0, 0, 1, 1, 2])
    f = _feats(5, seed=3)
    got = L.supervised_contrastive_loss(f, torch.tensor(labels)).item()
    expected = reference_supcon(f.numpy(), labels)
    assert got == pytest.approx(expected, rel=1e-5)
    zero_filled = expected * 4 / 5  # what averaging over all five anchors would give
    assert abs(got - zero_filled) > 1e-3


def test_supcon_excludes_self_pairs():
    # If self-pairs stayed in the denominator, an anchor identical to its positive would give a
    # different value from the reference that excludes them.
    base = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    labels = torch.tensor([0, 0, 1, 1])
    got = L.supervised_contrastive_loss(base, labels).item()
    # float32 implementation vs float64 reference: agree to ~2e-7 absolute
    assert got == pytest.approx(reference_supcon(base.numpy(), labels.numpy()), abs=1e-6)
    # with self excluded and 2 negatives at sim 0: -log(e^10 / (e^10 + 2)) is tiny but strictly positive
    assert got == pytest.approx(-math.log(math.exp(10) / (math.exp(10) + 2)), abs=1e-6)
    with_self = -math.log(math.exp(10) / (2 * math.exp(10) + 2))
    assert abs(got - with_self) > 0.1


def test_supcon_finite_with_and_without_positives(device):
    f = _feats(6, device=device)
    with_pos = L.supervised_contrastive_loss(f, torch.tensor([0, 0, 1, 1, 0, 1], device=device))
    assert torch.isfinite(with_pos) and with_pos.item() > 0
    # no anchor has a positive (three distinct classes in a batch of 3)
    no_pos = L.supervised_contrastive_loss(f[:3].clone().requires_grad_(True), torch.tensor([0, 1, 2], device=device))
    assert torch.isfinite(no_pos) and no_pos.item() == 0.0
    # still differentiable (graph kept) and the gradient is finite
    x = _feats(3, device=device).requires_grad_(True)
    L.supervised_contrastive_loss(x, torch.tensor([0, 1, 2], device=device)).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("batch", [0, 1, 2])
def test_supcon_rejects_microbatch_below_three(batch):
    f = _feats(max(batch, 1))[:batch]
    with pytest.raises(ValueError, match="at least 3"):
        L.supervised_contrastive_loss(f, torch.zeros(batch, dtype=torch.long))


def test_supcon_accepts_batch_of_exactly_three():
    v = L.supervised_contrastive_loss(_feats(3), torch.tensor([0, 0, 1]))
    assert torch.isfinite(v)


def test_supcon_is_scale_invariant_and_runs_in_float32(device):
    f = _feats(8, device=device)
    y = torch.tensor([0, 1] * 4, device=device)
    a = L.supervised_contrastive_loss(f, y)
    b = L.supervised_contrastive_loss(f * 37.0, y)
    assert a.item() == pytest.approx(b.item(), rel=1e-5)
    h = L.supervised_contrastive_loss(f.half() if device == "cuda" else f.bfloat16(), y)
    assert h.dtype == torch.float32 and torch.isfinite(h)


def test_supcon_gradient_flows_to_features():
    f = _feats(8).requires_grad_(True)
    L.supervised_contrastive_loss(f, torch.tensor([0, 1] * 4)).backward()
    assert f.grad is not None and f.grad.abs().sum() > 0


def test_supcon_rejects_bad_inputs():
    with pytest.raises(ValueError):
        L.supervised_contrastive_loss(torch.zeros(2, 3, 4), torch.zeros(2))
    with pytest.raises(ValueError):
        L.supervised_contrastive_loss(_feats(4), torch.tensor([0, 1, 0]))  # label count mismatch
    with pytest.raises(ValueError):
        L.supervised_contrastive_loss(_feats(4), torch.tensor([0.0, 0.5, 1.0, 0.0]))  # not binary
    with pytest.raises(ValueError):
        L.supervised_contrastive_loss(_feats(4), torch.tensor([0, 1, 0, 1]), temperature=0.0)


# --------------------------------------------------------------------------- #
# Layer and total loss
# --------------------------------------------------------------------------- #


def _outputs(batch=8, n_aux=3, head_type="mac", seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    d = 12
    outs = {
        "logits_final": torch.randn(batch, generator=g).to(device).requires_grad_(True),
        "logits_aux": [torch.randn(batch, generator=g).to(device).requires_grad_(True) for _ in range(n_aux)],
        "features_fused": [torch.randn(batch, d, generator=g).to(device).requires_grad_(True) for _ in range(n_aux + 1)],
        "head_type": head_type,
    }
    labels = torch.tensor([0, 1] * (batch // 2), device=device)
    return outs, labels


def test_layer_loss_is_bce_plus_one_sixteenth_supcon(device):
    outs, y = _outputs(device=device)
    lg, feats = outs["logits_final"], outs["features_fused"][-1]
    got = L.layer_loss(lg, y, feats, use_supcon=True)
    bce = F.binary_cross_entropy_with_logits(lg, y.float())
    sc = L.supervised_contrastive_loss(feats, y, temperature=0.1)
    assert got["bce"].item() == pytest.approx(bce.item(), rel=1e-6)
    assert got["total"].item() == pytest.approx(bce.item() + sc.item() / 16, rel=1e-5)
    off = L.layer_loss(lg, y, None, use_supcon=False)
    assert off["total"].item() == pytest.approx(bce.item(), rel=1e-6) and off["supcon"].item() == 0.0
    with pytest.raises(ValueError):
        L.layer_loss(lg, y, None, use_supcon=True)  # SupCon needs features


def test_pos_weight_one_means_plain_bce():
    lg = torch.tensor([2.0, -1.0, 0.3, -0.2])
    y = torch.tensor([1, 0, 1, 0])
    got = L.layer_loss(lg, y, use_supcon=False)["bce"]
    manual = -(y * F.logsigmoid(lg) + (1 - y) * F.logsigmoid(-lg)).mean()
    assert got.item() == pytest.approx(manual.item(), rel=1e-6)


def test_total_loss_formula_final_plus_quarter_of_aux_sum(device):
    outs, y = _outputs(device=device)
    out = L.compute_loss(outs, y)
    layers = []
    for lg, f in zip(outs["logits_aux"] + [outs["logits_final"]], outs["features_fused"]):
        bce = F.binary_cross_entropy_with_logits(lg, y.float()).item()
        layers.append(bce + reference_supcon(f.detach().cpu().numpy(), y.cpu().numpy()) / 16)
    *aux, final = layers
    assert out["loss_final"].item() == pytest.approx(final, rel=1e-5)
    assert [t.item() for t in out["loss_aux"]] == pytest.approx(aux, rel=1e-5)
    assert out["total"].item() == pytest.approx(final + 0.25 * sum(aux), rel=1e-5)
    assert torch.isfinite(out["total"])
    out["total"].backward()
    for t in [outs["logits_final"], *outs["logits_aux"], *outs["features_fused"]]:
        assert t.grad is not None and torch.isfinite(t.grad).all()


def test_total_loss_flags_disable_aux_and_supcon():
    outs, y = _outputs()
    bce = lambda lg: F.binary_cross_entropy_with_logits(lg, y.float()).item()  # noqa: E731
    no_aux_no_sc = L.compute_loss(outs, y, use_supcon=False, use_aux=False)
    assert no_aux_no_sc["total"].item() == pytest.approx(bce(outs["logits_final"]), rel=1e-6)
    assert no_aux_no_sc["loss_aux"] == []
    aux_only = L.compute_loss(outs, y, use_supcon=False, use_aux=True)
    expect = bce(outs["logits_final"]) + 0.25 * sum(bce(a) for a in outs["logits_aux"])
    assert aux_only["total"].item() == pytest.approx(expect, rel=1e-6)


def test_cls_baseline_is_bce_only_even_if_flags_say_otherwise():
    outs, y = _outputs(n_aux=0, head_type="cls")
    outs["features_fused"] = outs["features_fused"][-1:]
    out = L.compute_loss(outs, y, use_supcon=True, use_aux=True)
    assert out["total"].item() == pytest.approx(
        F.binary_cross_entropy_with_logits(outs["logits_final"], y.float()).item(), rel=1e-6)
    assert out["supcon_final"].item() == 0.0 and out["loss_aux"] == []


def test_total_loss_requires_matching_feature_count():
    outs, y = _outputs()
    outs["features_fused"] = outs["features_fused"][:-1]
    with pytest.raises(ValueError):
        L.compute_loss(outs, y)
