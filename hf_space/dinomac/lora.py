"""Explicit LoRA for DINO-MAC Lite (no ``peft`` dependency).

Implements ``W' = W + (alpha / r) * B @ A`` on frozen ``nn.Linear`` layers.

* ``A`` (r x in_features) is initialised with Kaiming-uniform (``a=sqrt(5)``, the
  same scheme as ``nn.Linear``), ``B`` (out_features x r) is initialised to zero, so
  the adapted network is *exactly* the pretrained network at initialisation.
* Two attention layouts are supported:

  - separate projections: ``q_proj / k_proj / v_proj`` (DINOv3 and DINOv2-with-registers
    in ``transformers``) or ``query / key / value`` (older HF ViTs). Each projection gets
    its own ``LoRALinear``.
  - packed projection: a single ``qkv = nn.Linear(d, 3d)`` (timm / original DINO repos).
    The wrapper keeps *three independent* ``(A, B)`` pairs (one for each of Q, K, V), so
    the adapter parameter count is identical to the separate-projection layout.

Parameter count for DINOv3-S (d=384, r=8), blocks 6..11:
``6 blocks x 3 proj x (2 * 384 * 8) = 110,592``.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "LoRALinear",
    "install_lora",
    "find_attention_projections",
    "count_lora_params",
    "lora_parameters",
    "mark_only_lora_trainable",
    "merge_lora",
    "verify_lora_blocks",
    "lora_b_is_zero",
]

# Recognised attention layouts, in priority order. Each entry is a tuple of child names
# that must all be present (nn.Linear) in the same parent module.
_SEPARATE_QKV_LAYOUTS: tuple[tuple[str, str, str], ...] = (
    ("q_proj", "k_proj", "v_proj"),
    ("query", "key", "value"),
)
_PACKED_QKV_NAMES: tuple[str, ...] = ("qkv",)


class LoRALinear(nn.Module):
    """Frozen ``nn.Linear`` plus a trainable low-rank update.

    ``num_splits=1`` is a normal LoRA adapter. ``num_splits=3`` is used for a packed
    ``qkv`` linear whose output is ``[Q; K; V]`` along the feature dim: each third gets
    its own ``(A_s, B_s)`` pair, i.e. ``lora_A`` has shape ``(3, r, in)`` and
    ``lora_B`` has shape ``(3, out/3, r)``.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        num_splits: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear wraps nn.Linear, got {type(base).__name__}")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        if num_splits < 1 or base.out_features % num_splits != 0:
            raise ValueError(
                f"out_features={base.out_features} not divisible by num_splits={num_splits}"
            )

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.num_splits = int(num_splits)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.split_out = base.out_features // self.num_splits
        self.merged = False

        # Frozen pretrained weights.
        for p in self.base.parameters():
            p.requires_grad_(False)

        factory = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(
            torch.empty(self.num_splits, self.rank, self.in_features, **factory)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.num_splits, self.split_out, self.rank, **factory)
        )
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.reset_lora_parameters()

    # -- init -----------------------------------------------------------------
    def reset_lora_parameters(self) -> None:
        """A: Kaiming-uniform (per split, fan_in = in_features); B: zeros."""
        with torch.no_grad():
            for s in range(self.num_splits):
                nn.init.kaiming_uniform_(self.lora_A[s], a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    # -- nn.Linear-compatible surface ------------------------------------------
    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    # -- forward ----------------------------------------------------------------
    def delta(self, x: torch.Tensor) -> torch.Tensor:
        """Low-rank update ``(alpha/r) * x A^T B^T`` (shape ``[..., out_features]``)."""
        x = self.lora_dropout(x)
        if self.num_splits == 1:
            out = F.linear(F.linear(x, self.lora_A[0]), self.lora_B[0])
        else:
            # x: [..., in]; A: [S, r, in] -> h: [..., S, r]; B: [S, o, r] -> [..., S, o]
            h = torch.einsum("...i,sri->...sr", x, self.lora_A.to(x.dtype))
            out = torch.einsum("...sr,sor->...so", h, self.lora_B.to(x.dtype)).flatten(-2)
        return out * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.merged:
            return y
        return y + self.delta(x).to(y.dtype)

    # -- merging ----------------------------------------------------------------
    @torch.no_grad()
    def delta_weight(self) -> torch.Tensor:
        """Dense ``(alpha/r) * B @ A`` of shape ``[out_features, in_features]``."""
        dw = torch.einsum("sor,sri->soi", self.lora_B.float(), self.lora_A.float())
        return (dw.reshape(self.out_features, self.in_features) * self.scaling).to(
            self.base.weight.dtype
        )

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Return a plain ``nn.Linear`` with ``W' = W + (alpha/r) B A`` baked in."""
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        lin.weight.copy_(self.base.weight + self.delta_weight())
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        lin.requires_grad_(False)
        return lin

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, r={self.rank}, "
            f"alpha={self.alpha}, splits={self.num_splits}"
        )


# --------------------------------------------------------------------------------
# Discovery / installation
# --------------------------------------------------------------------------------
def find_attention_projections(
    module: nn.Module, target_modules: Sequence[str] | None = None
) -> list[tuple[nn.Module, str, int]]:
    """Locate Q/K/V projections below ``module``.

    Returns a list of ``(parent, child_name, num_splits)`` where ``num_splits`` is 3
    for a packed ``qkv`` linear and 1 otherwise. Layout is auto-detected per attention
    module when ``target_modules`` is ``None``; otherwise any ``nn.Linear`` whose leaf
    name is in ``target_modules`` is selected (``qkv`` is treated as packed).
    Already-wrapped ``LoRALinear`` layers are skipped.
    """
    found: list[tuple[nn.Module, str, int]] = []
    wanted = None if target_modules is None else set(target_modules)

    for parent in module.modules():
        children = dict(parent.named_children())
        if wanted is not None:
            for name in sorted(wanted & set(children)):
                child = children[name]
                if isinstance(child, nn.Linear):
                    found.append((parent, name, _splits_for(name, child)))
            continue

        for layout in _SEPARATE_QKV_LAYOUTS:
            if all(isinstance(children.get(n), (nn.Linear, LoRALinear)) for n in layout):
                found.extend(
                    (parent, n, 1) for n in layout if isinstance(children[n], nn.Linear)
                )
                break
        else:
            for name in _PACKED_QKV_NAMES:
                child = children.get(name)
                if isinstance(child, nn.Linear):
                    found.append((parent, name, _splits_for(name, child)))
    return found


def _splits_for(name: str, linear: nn.Linear) -> int:
    if name in _PACKED_QKV_NAMES:
        if linear.out_features != 3 * linear.in_features:
            raise ValueError(
                f"packed '{name}' expected out_features == 3*in_features, got "
                f"{linear.out_features} vs {linear.in_features}"
            )
        return 3
    return 1


def install_lora(
    module: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: Sequence[str] | None = None,
    dropout: float = 0.0,
) -> list[str]:
    """Wrap Q/K/V linears under ``module`` with :class:`LoRALinear` (in place).

    ``module`` may be a single transformer block, a ``ModuleList`` of blocks or a whole
    model. Call it on exactly the blocks that should be adapted (e.g. blocks 6-11);
    nothing outside ``module`` is touched. ``target_modules=None`` auto-detects
    ``q_proj/k_proj/v_proj`` (or ``query/key/value``) vs. packed ``qkv``.

    Returns the relative names of the wrapped layers. Raises if nothing was found.
    """
    sites = find_attention_projections(module, target_modules)
    if not sites:
        raise ValueError(
            "No attention projections found (looked for q_proj/k_proj/v_proj, "
            f"query/key/value or qkv; target_modules={target_modules})"
        )
    names: list[str] = []
    for parent, name, splits in sites:
        base = getattr(parent, name)
        setattr(parent, name, LoRALinear(base, rank, alpha, num_splits=splits, dropout=dropout))
        names.append(name)
    return names


# --------------------------------------------------------------------------------
# Accounting / verification
# --------------------------------------------------------------------------------
def lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in module.modules():
        if isinstance(m, LoRALinear):
            params.extend([m.lora_A, m.lora_B])
    return params


def count_lora_params(module: nn.Module, trainable_only: bool = False) -> int:
    """Number of LoRA adapter parameters (A and B) in ``module``."""
    return sum(
        p.numel() for p in lora_parameters(module) if (p.requires_grad or not trainable_only)
    )


def mark_only_lora_trainable(module: nn.Module) -> None:
    """Freeze every parameter in ``module`` except LoRA ``A``/``B``."""
    for p in module.parameters():
        p.requires_grad_(False)
    for p in lora_parameters(module):
        p.requires_grad_(True)


@torch.no_grad()
def lora_b_is_zero(module: nn.Module) -> bool:
    return all(bool((m.lora_B == 0).all()) for m in module.modules() if isinstance(m, LoRALinear))


def merge_lora(module: nn.Module) -> int:
    """Replace every ``LoRALinear`` below ``module`` by a merged ``nn.Linear``.

    Returns the number of merged layers. Irreversible; intended for export.
    """
    n = 0
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, name, child.merged_linear())
                n += 1
    return n


def verify_lora_blocks(
    blocks: Sequence[nn.Module] | Iterable[nn.Module],
    start: int = 6,
    end: int = 11,
    projections_per_block: int = 3,
    check_zero_b: bool = False,
) -> dict[str, int]:
    """Check that LoRA exists in blocks ``start..end`` (inclusive) and nowhere else.

    For every block index ``i``:

    * ``start <= i <= end``: exactly ``projections_per_block`` adapted projections
      (Q, K, V), all adapter tensors trainable, every non-LoRA parameter frozen.
    * otherwise: no ``LoRALinear`` and **no trainable parameter at all** (so the block
      builds no autograd graph when its input does not require grad).

    Raises ``AssertionError`` on any violation; returns a summary dict.
    """
    blocks = list(blocks)
    if not (0 <= start <= end < len(blocks)):
        raise AssertionError(f"invalid LoRA range [{start}, {end}] for {len(blocks)} blocks")

    adapted = 0
    for i, blk in enumerate(blocks):
        loras = [m for m in blk.modules() if isinstance(m, LoRALinear)]
        n_proj = sum(m.num_splits for m in loras)
        lora_ids = {id(p) for p in lora_parameters(blk)}
        stray = [
            n for n, p in blk.named_parameters() if p.requires_grad and id(p) not in lora_ids
        ]
        if start <= i <= end:
            assert n_proj == projections_per_block, (
                f"block {i}: expected {projections_per_block} LoRA projections, found {n_proj}"
            )
            assert all(p.requires_grad for p in lora_parameters(blk)), (
                f"block {i}: LoRA adapters must be trainable"
            )
            assert not stray, f"block {i}: non-LoRA trainable params: {stray}"
            adapted += n_proj
        else:
            assert not loras, f"block {i}: unexpected LoRA outside [{start}, {end}]"
            trainable = [n for n, p in blk.named_parameters() if p.requires_grad]
            assert not trainable, f"block {i}: must be frozen, trainable params: {trainable}"
    if check_zero_b:
        assert all(lora_b_is_zero(b) for b in blocks), "LoRA B must be zero at init"

    n_params = sum(count_lora_params(b) for b in blocks)
    return {"adapted_projections": adapted, "lora_params": n_params, "blocks": len(blocks)}
