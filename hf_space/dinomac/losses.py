"""Losses for DINO-MAC Lite.

* ``layer_loss  = BCEWithLogits + (1/16) * SupCon`` (``pos_weight = 1``: balanced pool).
* ``total_loss  = L_final + 0.25 * sum_k L_aux_k``.
* F1 (CLS baseline): BCE only, no SupCon, no aux heads.

SupCon is computed *within the microbatch only* (no cross-microbatch memory, no
cross-GPU gather), on L2-normalised fused features, excluding self-pairs, and anchors
without a same-class positive are omitted from the average.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "SUPCON_WEIGHT",
    "AUX_WEIGHT",
    "MIN_SUPCON_BATCH",
    "supervised_contrastive_loss",
    "layer_loss",
    "compute_loss",
]

SUPCON_WEIGHT = 1.0 / 16.0
AUX_WEIGHT = 0.25
MIN_SUPCON_BATCH = 3


def _as_binary_labels(labels: Tensor, batch: int) -> Tensor:
    labels = labels.detach().reshape(-1)
    if labels.numel() != batch:
        raise ValueError(f"labels has {labels.numel()} entries for a batch of {batch}")
    if labels.dtype.is_floating_point:
        if not bool(((labels == 0) | (labels == 1)).all()):
            raise ValueError("labels must be 0 (real) or 1 (fake)")
        return labels.long()
    return labels.long()


def supervised_contrastive_loss(
    features: Tensor, labels: Tensor, temperature: float = 0.1
) -> Tensor:
    """Supervised contrastive loss (Khosla et al., 2020), single view, per microbatch.

    Args:
        features: ``[B, D]`` fused features (L2-normalised internally, in float32).
        labels: ``[B]`` class ids (0 real / 1 fake).
        temperature: softmax temperature.

    Rules: self-pairs excluded from both numerator and denominator; anchors with no
    same-class positive in the microbatch are omitted; ``B >= 3`` is required
    (``ValueError`` otherwise). If no anchor has a positive the loss is a differentiable
    zero, so it is finite with or without positives.
    """
    if features.ndim != 2:
        raise ValueError(f"features must be [B, D], got {tuple(features.shape)}")
    batch = features.shape[0]
    if batch < MIN_SUPCON_BATCH:
        raise ValueError(
            f"SupCon needs a microbatch of at least {MIN_SUPCON_BATCH}, got {batch}"
        )
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    labels = _as_binary_labels(labels, batch).to(features.device)

    z = F.normalize(features.float(), p=2, dim=1, eps=1e-8)
    logits = (z @ z.T) / temperature  # [B, B]

    eye = torch.eye(batch, dtype=torch.bool, device=features.device)
    # Exclude self-pairs from the softmax denominator (B >= 3 -> every row keeps >= 2 entries).
    logits = logits.masked_fill(eye, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    pos = (labels[:, None] == labels[None, :]) & ~eye
    n_pos = pos.sum(dim=1)
    has_pos = n_pos > 0
    if not bool(has_pos.any()):
        return features.float().sum() * 0.0  # finite, keeps the graph connected

    # Zero out non-positives (including the -inf diagonal) before summing.
    pos_log_prob = log_prob.masked_fill(~pos, 0.0).sum(dim=1)
    per_anchor = -pos_log_prob[has_pos] / n_pos[has_pos]
    return per_anchor.mean()


def layer_loss(
    logits: Tensor,
    labels: Tensor,
    features: Tensor | None = None,
    use_supcon: bool = True,
    supcon_weight: float = SUPCON_WEIGHT,
    temperature: float = 0.1,
    pos_weight: float = 1.0,
) -> dict[str, Tensor]:
    """``BCEWithLogits + supcon_weight * SupCon`` for one supervised layer.

    Returns ``{"total", "bce", "supcon"}``; ``supcon`` is a zero tensor when disabled.
    """
    logits = logits.reshape(-1).float()
    targets = labels.reshape(-1).to(logits.device).float()
    if logits.shape != targets.shape:
        raise ValueError(f"logits {tuple(logits.shape)} vs labels {tuple(targets.shape)}")
    pw = None if pos_weight == 1.0 else torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)

    if use_supcon:
        if features is None:
            raise ValueError("features are required when use_supcon=True")
        sc = supervised_contrastive_loss(features, labels, temperature)
        total = bce + supcon_weight * sc
    else:
        sc = torch.zeros((), device=logits.device)
        total = bce
    return {"total": total, "bce": bce, "supcon": sc}


def compute_loss(
    outputs: Mapping[str, Any],
    labels: Tensor,
    use_supcon: bool = True,
    use_aux: bool = True,
    supcon_weight: float = SUPCON_WEIGHT,
    aux_weight: float = AUX_WEIGHT,
    temperature: float = 0.1,
    pos_weight: float = 1.0,
) -> dict[str, Any]:
    """Total DINO-MAC loss from a :class:`~dinomac.model.DinoMacModel` output dict.

    ``outputs`` needs ``logits_final``, ``logits_aux`` and ``features_fused`` (aux
    first, final last). For CLS-head outputs (``head_type == 'cls'``, baseline F1) the
    loss is BCE only. Returns a dict with:

    * ``total``: ``L_final + aux_weight * sum(L_aux)``
    * ``loss_final``, ``loss_aux`` (list), ``loss_aux_sum``
    * ``bce_final``, ``supcon_final``, ``bce_aux`` (list), ``supcon_aux`` (list)
    """
    cls_baseline = outputs.get("head_type") == "cls"
    supcon_on = use_supcon and not cls_baseline

    logits_aux: Sequence[Tensor] = outputs.get("logits_aux") or []
    feats: Sequence[Tensor] = outputs.get("features_fused") or []
    if supcon_on and not feats:
        raise ValueError("outputs['features_fused'] is required for SupCon")
    aux_on = use_aux and not cls_baseline and len(logits_aux) > 0
    if aux_on and supcon_on and len(feats) != len(logits_aux) + 1:
        raise ValueError(
            f"features_fused has {len(feats)} entries, expected {len(logits_aux) + 1} "
            "(aux layers first, final layer last)"
        )

    kw = dict(use_supcon=supcon_on, supcon_weight=supcon_weight,
              temperature=temperature, pos_weight=pos_weight)
    final = layer_loss(outputs["logits_final"], labels, feats[-1] if feats else None, **kw)

    aux_terms = []
    if aux_on:
        for i, lg in enumerate(logits_aux):
            aux_terms.append(layer_loss(lg, labels, feats[i] if supcon_on else None, **kw))

    aux_sum = sum((t["total"] for t in aux_terms), start=torch.zeros_like(final["total"]))
    total = final["total"] + aux_weight * aux_sum
    return {
        "total": total,
        "loss_final": final["total"],
        "loss_aux": [t["total"] for t in aux_terms],
        "loss_aux_sum": aux_sum,
        "bce_final": final["bce"],
        "supcon_final": final["supcon"],
        "bce_aux": [t["bce"] for t in aux_terms],
        "supcon_aux": [t["supcon"] for t in aux_terms],
    }
