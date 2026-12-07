"""DINO-MAC Lite (Fast) model.

Contract
--------
* Input ``B x 3 x 224 x 224``.
* Backbone ``facebook/dinov3-vits16-pretrain-lvd1689m`` (d=384, 12 blocks, 4 register
  tokens, patch 16 -> 1 + 4 + 196 = 201 tokens). Fallbacks:
  ``facebook/dinov2-with-registers-small`` / ``-base`` (patch 14 -> 1 + 4 + 256 tokens).
* **Token order is always ``[CLS, register_0..register_{R-1}, patch_0..patch_{P-1}]``.**
  Both DINOv3 and DINOv2-with-registers in ``transformers`` produce this order; it is
  asserted in :func:`assert_token_layout` and relied upon by :func:`mac_fuse`.
* MAC fusion = ``concat(CLS, reg_0, ..., reg_{R-1}, mean(patches))`` -> ``(R + 2) * d``
  (= 6d = 2304 for ViT-S with 4 registers).
* Four heads on the outputs of the last four blocks. Every head reads tokens that went
  through the backbone's *final* LayerNorm (shared, frozen). Each head is
  ``Linear(6d, d) -> ReLU -> Dropout(0.2) -> Linear(d, 1)``. Fake = class 1.
* Backbone frozen. LoRA (rank 8, alpha 16, B=0) on Q/K/V of blocks 6-11 only.
  Drop path 0.1 (set at load time), SDPA attention when supported.
* Blocks ``< lora_start_block`` contain no trainable parameter and run under
  ``torch.no_grad()`` on inputs that do not require grad, so no autograd graph is built.
* Inference uses only the last block's head; :meth:`DinoMacModel.export_inference`
  strips the auxiliary heads.
* F1 baseline (``head_type='cls'``): a single head
  ``Linear(d, d) -> ReLU -> Dropout(0.2) -> Linear(d, 1)`` on the final-layer CLS token.

Output convention
-----------------
``features_fused`` and the logits lists are ordered **shallow -> deep** with the final
(last-block) layer last: ``features_fused[-1]`` belongs to ``logits_final`` and
``features_fused[:-1]`` belong to ``logits_aux``. Logits have shape ``(B,)``.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from .lora import (
    count_lora_params,
    install_lora,
    lora_parameters,
    mark_only_lora_trainable,
    merge_lora,
    verify_lora_blocks,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_REPO_ID",
    "FALLBACK_REPO_IDS",
    "DinoMacModel",
    "load_backbone",
    "mac_fuse",
    "assert_token_layout",
    "build_head",
    "head_parameter_count",
]

DEFAULT_REPO_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"
FALLBACK_REPO_IDS: tuple[str, ...] = (
    "facebook/dinov2-with-registers-small",
    "facebook/dinov2-with-registers-base",
)
NUM_SUPERVISED_LAYERS = 4  # last four blocks (3 aux + final)


# ----------------------------------------------------------------------------------
# Backbone loading
# ----------------------------------------------------------------------------------
def load_backbone(
    repo_id: str = DEFAULT_REPO_ID,
    device: str | torch.device = "cpu",
    *,
    drop_path_rate: float = 0.1,
    attn_implementation: str = "sdpa",
    allow_fallback: bool = True,
    rope_augmentation: bool = False,
    local_files_only: bool = False,
    **from_pretrained_kwargs: Any,
) -> nn.Module:
    """Load a ViT backbone with registers through ``transformers.AutoModel``.

    * ``drop_path_rate`` (default 0.1) is injected into the config before the weights
      are built, because drop-path modules are created at construction time.
    * SDPA attention is requested; if the architecture/version rejects it the loader
      falls back to the library default (and logs it).
    * If ``repo_id`` cannot be loaded (e.g. gated DINOv3 repo without access) and
      ``allow_fallback`` is true, the ids in :data:`FALLBACK_REPO_IDS` are tried in order.
    * DINOv3's config carries train-time RoPE coordinate augmentation
      (``pos_embed_rescale=2.0``). That augmentation would be active in ``train()``
      mode and makes train/eval geometry differ, so it is disabled unless
      ``rope_augmentation=True``.

    The resolved id is stored in ``backbone.dinomac_repo_id``.
    """
    import os

    from transformers import AutoConfig, AutoModel

    token = from_pretrained_kwargs.get("token") or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        from_pretrained_kwargs = {**from_pretrained_kwargs, "token": token}

    candidates = [repo_id]
    if allow_fallback:
        candidates += [r for r in FALLBACK_REPO_IDS if r != repo_id]

    errors: list[str] = []
    for rid in candidates:
        try:
            config_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
            if token:
                config_kwargs["token"] = token
            config = AutoConfig.from_pretrained(rid, **config_kwargs)
            config.drop_path_rate = float(drop_path_rate)
            if not rope_augmentation:
                for key in ("pos_embed_shift", "pos_embed_jitter", "pos_embed_rescale"):
                    if hasattr(config, key):
                        setattr(config, key, None)
            kwargs = dict(from_pretrained_kwargs, config=config, local_files_only=local_files_only)
            try:
                backbone = AutoModel.from_pretrained(rid, attn_implementation=attn_implementation, **kwargs)
            except (ValueError, ImportError, NotImplementedError) as exc:
                logger.warning("attn_implementation=%r unavailable for %s (%s); using default", attn_implementation, rid, exc)
                backbone = AutoModel.from_pretrained(rid, **kwargs)
        except Exception as exc:  # noqa: BLE001 - try next candidate, report all at the end
            errors.append(f"{rid}: {type(exc).__name__}: {exc}")
            logger.warning("Failed to load backbone %s: %s", rid, exc)
            continue

        if rid != repo_id:
            warnings.warn(f"Requested backbone {repo_id!r} unavailable; using fallback {rid!r}", stacklevel=2)
        backbone.dinomac_repo_id = rid
        backbone = backbone.to(device)
        logger.info(
            "Loaded %s (attn=%s, drop_path=%.3f)", rid,
            getattr(backbone.config, "_attn_implementation", "?"), drop_path_rate,
        )
        return backbone

    hint = ""
    if "dinov3" in repo_id:
        hint = (
            "\nThe LoRA checkpoint matches DINOv3 only. A DINOv2 fallback will not load. "
            "Add Space secret HF_TOKEN from an account that has accepted the license at "
            "https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m and restart the Space."
        )
    raise RuntimeError("Could not load any backbone:\n  " + "\n  ".join(errors) + hint)


# ----------------------------------------------------------------------------------
# Architecture adaptation (DINOv3 ViT vs DINOv2-with-registers)
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class _BackboneParts:
    embeddings: nn.Module
    blocks: nn.ModuleList
    final_norm: nn.LayerNorm
    rope: nn.Module | None  # DINOv3 only: returns (cos, sin) from pixel_values
    hidden_size: int
    num_registers: int
    patch_size: int


def _resolve_parts(backbone: nn.Module) -> _BackboneParts:
    cfg = backbone.config
    patch = cfg.patch_size
    patch = int(patch[0] if isinstance(patch, (tuple, list)) else patch)
    if hasattr(backbone, "rope_embeddings") and hasattr(backbone, "model") and hasattr(backbone, "norm"):
        # transformers DINOv3ViTModel: embeddings -> rope -> model.layer[*] -> norm
        embeddings, blocks, norm, rope = backbone.embeddings, backbone.model.layer, backbone.norm, backbone.rope_embeddings
    elif hasattr(backbone, "encoder") and hasattr(backbone, "layernorm"):
        # transformers Dinov2WithRegistersModel: embeddings -> encoder.layer[*] -> layernorm
        embeddings, blocks, norm, rope = backbone.embeddings, backbone.encoder.layer, backbone.layernorm, None
    else:
        raise TypeError(f"Unsupported backbone architecture: {type(backbone).__name__}")
    registers = int(getattr(cfg, "num_register_tokens", 0))
    if registers < 1:
        raise ValueError("Backbone has no register tokens; DINO-MAC requires registers")
    return _BackboneParts(embeddings, blocks, norm, rope, int(cfg.hidden_size), registers, patch)


# ----------------------------------------------------------------------------------
# Token helpers
# ----------------------------------------------------------------------------------
def assert_token_layout(tokens: Tensor, num_registers: int, num_patches: int | None = None) -> None:
    """Assert ``tokens`` is ``[B, 1 + R + P, d]`` ordered ``CLS, registers, patches``.

    The order itself cannot be recovered from a tensor; this check pins the shape and
    is paired with the construction guarantee of the supported backbones (see module
    docstring). ``num_patches`` is checked when given.
    """
    assert tokens.ndim == 3, f"tokens must be [B, N, d], got {tuple(tokens.shape)}"
    n_prefix = 1 + num_registers
    assert tokens.shape[1] > n_prefix, (
        f"expected 1 CLS + {num_registers} registers + patches, got N={tokens.shape[1]}"
    )
    if num_patches is not None:
        assert tokens.shape[1] == n_prefix + num_patches, (
            f"expected {n_prefix + num_patches} tokens (1+{num_registers}+{num_patches}), "
            f"got {tokens.shape[1]}"
        )


def mac_fuse(tokens: Tensor, num_registers: int = 4) -> Tensor:
    """Multi-token fusion: ``concat(CLS, reg_0..reg_{R-1}, mean(patches))``.

    ``tokens``: ``[B, 1 + R + P, d]`` in order CLS, registers, patches. Returns
    ``[B, (R + 2) * d]`` (6d = 2304 for ViT-S, R=4). Registers stay separate (not pooled).
    """
    assert_token_layout(tokens, num_registers)
    cls = tokens[:, 0]
    regs = tokens[:, 1 : 1 + num_registers].flatten(1)  # reg_0 | reg_1 | ... each d wide
    patch_mean = tokens[:, 1 + num_registers :].mean(dim=1)
    return torch.cat([cls, regs, patch_mean], dim=-1)


def build_head(in_dim: int, hidden_dim: int, dropout: float = 0.2) -> nn.Sequential:
    """``Linear(in, hidden) -> ReLU -> Dropout -> Linear(hidden, 1)``."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


def head_parameter_count(in_dim: int, hidden_dim: int) -> int:
    return in_dim * hidden_dim + hidden_dim + hidden_dim + 1


# ----------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------
class DinoMacModel(nn.Module):
    """Frozen DINO backbone + LoRA (blocks >= ``lora_start_block``) + MAC/CLS heads."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        head_type: str = "mac",
        n_aux_heads: int = 3,
        lora_start_block: int = 6,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        head_hidden_dim: int | None = None,
        head_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if head_type not in ("mac", "cls"):
            raise ValueError(f"head_type must be 'mac' or 'cls', got {head_type!r}")
        self.backbone = backbone
        self._parts = _resolve_parts(backbone)  # holds references, no new parameters
        parts = self._parts
        n_blocks = len(parts.blocks)

        self.head_type = head_type
        # F1 (CLS baseline) has a single head on the final layer, never aux heads.
        self.n_aux_heads = int(n_aux_heads) if head_type == "mac" else 0
        if not 0 <= self.n_aux_heads <= NUM_SUPERVISED_LAYERS - 1:
            raise ValueError(f"n_aux_heads must be in [0, {NUM_SUPERVISED_LAYERS - 1}]")
        self.n_supervised = self.n_aux_heads + 1
        if self.n_supervised > n_blocks:
            raise ValueError("more supervised layers than backbone blocks")
        if not 0 <= lora_start_block < n_blocks:
            raise ValueError(f"lora_start_block must be in [0, {n_blocks - 1}]")

        self.lora_start_block = int(lora_start_block)
        self.lora_end_block = n_blocks - 1
        self.hidden_size = parts.hidden_size
        self.num_registers = parts.num_registers
        self.patch_size = parts.patch_size
        self.inference_only = False

        d = self.hidden_size
        self.fused_dim = (self.num_registers + 2) * d if head_type == "mac" else d
        hidden = head_hidden_dim or d
        self.aux_heads = nn.ModuleList(
            [build_head(self.fused_dim, hidden, head_dropout) for _ in range(self.n_aux_heads)]
        )
        self.final_head = build_head(self.fused_dim, hidden, head_dropout)

        # Freeze everything in the backbone, then add trainable LoRA to blocks >= start.
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        install_lora(
            nn.ModuleList(list(parts.blocks)[self.lora_start_block :]),
            rank=lora_rank,
            alpha=lora_alpha,
        )
        self.freeze_backbone_enable_lora()
        self.verify_lora()
        self.to(next(backbone.parameters()).device)  # new heads/adapters follow backbone

    # -- construction helpers -----------------------------------------------------
    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        device: str | torch.device = "cpu",
        *,
        drop_path_rate: float = 0.1,
        attn_implementation: str = "sdpa",
        allow_fallback: bool = True,
        **model_kwargs: Any,
    ) -> "DinoMacModel":
        backbone = load_backbone(
            repo_id, device, drop_path_rate=drop_path_rate,
            attn_implementation=attn_implementation, allow_fallback=allow_fallback,
        )
        model = cls(backbone, **model_kwargs)
        model.repo_id = backbone.dinomac_repo_id
        return model

    def freeze_backbone_enable_lora(self) -> None:
        """Backbone frozen; only LoRA A/B (and the new heads) require grad."""
        mark_only_lora_trainable(self.backbone)
        for p in self.heads_parameters():
            p.requires_grad_(not self.inference_only)

    def verify_lora(self) -> dict[str, int]:
        """Check LoRA lives in blocks ``[lora_start_block, last]`` only."""
        return verify_lora_blocks(
            self._parts.blocks, start=self.lora_start_block, end=self.lora_end_block,
            projections_per_block=3, check_zero_b=False,
        )

    # -- parameter groups / accounting ---------------------------------------------
    def heads_parameters(self) -> list[nn.Parameter]:
        return list(self.aux_heads.parameters()) + list(self.final_head.parameters())

    def lora_parameters(self) -> list[nn.Parameter]:
        return lora_parameters(self.backbone)

    def count_parameters(self) -> dict[str, int]:
        head = sum(p.numel() for p in self.heads_parameters())
        lora = count_lora_params(self.backbone)
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"heads": head, "lora": lora, "trainable": total_trainable,
                "total": sum(p.numel() for p in self.parameters())}

    @property
    def num_blocks(self) -> int:
        return len(self._parts.blocks)

    @property
    def supervised_block_indices(self) -> list[int]:
        """Block indices (shallow -> deep) whose outputs feed the heads."""
        return list(range(self.num_blocks - self.n_supervised, self.num_blocks))

    # -- forward pieces ---------------------------------------------------------------
    def _front(self, pixel_values: Tensor) -> tuple[Tensor, Any]:
        """Embeddings + frozen blocks ``< lora_start_block``; no trainable params."""
        parts = self._parts
        pixel_values = pixel_values.to(next(parts.embeddings.parameters()).dtype)
        hidden = parts.embeddings(pixel_values)
        pos = parts.rope(pixel_values) if parts.rope is not None else None
        kwargs = {} if pos is None else {"position_embeddings": pos}
        for blk in list(parts.blocks)[: self.lora_start_block]:
            hidden = _run_block(blk, hidden, kwargs)
        return hidden, kwargs

    def _front_nograd(self, pixel_values: Tensor) -> tuple[Tensor, Any]:
        with torch.no_grad():
            return self._front(pixel_values)

    def _check_input(self, pixel_values: Tensor) -> int:
        assert pixel_values.ndim == 4 and pixel_values.shape[1] == 3, (
            f"expected Bx3xHxW input, got {tuple(pixel_values.shape)}"
        )
        h, w = pixel_values.shape[-2:]
        assert h % self.patch_size == 0 and w % self.patch_size == 0, (
            f"H, W must be multiples of patch size {self.patch_size}, got {h}x{w}"
        )
        return (h // self.patch_size) * (w // self.patch_size)

    def get_intermediate_tokens(
        self, pixel_values: Tensor, n_last: int | None = None, apply_norm: bool = True
    ) -> list[Tensor]:
        """Outputs of the last ``n_last`` blocks (default: all supervised ones).

        Returns ``[B, 1 + R + P, d]`` tensors ordered shallow -> deep (last entry is the
        final block). With ``apply_norm`` each goes through the backbone's final
        LayerNorm (what the heads consume). Blocks ``< lora_start_block`` run under
        ``no_grad``.
        """
        n_last = self.n_supervised if n_last is None else int(n_last)
        if not 1 <= n_last <= self.num_blocks:
            raise ValueError(f"n_last must be in [1, {self.num_blocks}]")
        num_patches = self._check_input(pixel_values)

        hidden, kwargs = self._front_nograd(pixel_values)
        first_kept = self.num_blocks - n_last
        outs: list[Tensor] = []
        if first_kept < self.lora_start_block:
            raise ValueError("n_last reaches into the frozen front blocks; not supported")
        for i in range(self.lora_start_block, self.num_blocks):
            hidden = _run_block(self._parts.blocks[i], hidden, kwargs)
            if i >= first_kept:
                outs.append(hidden)
        if apply_norm:
            outs = [self._parts.final_norm(o) for o in outs]
        for o in outs:
            assert_token_layout(o, self.num_registers, num_patches)
        return outs

    def mac_fuse(self, tokens: Tensor) -> Tensor:
        return mac_fuse(tokens, self.num_registers)

    def fuse(self, tokens: Tensor) -> Tensor:
        """Head input for this model: MAC (6d) or final-layer CLS (d)."""
        return self.mac_fuse(tokens) if self.head_type == "mac" else tokens[:, 0]

    def forward(
        self,
        pixel_values: Tensor,
        return_tokens: bool = False,
        return_aux: bool | None = None,
    ) -> dict[str, Any]:
        """Run the model.

        ``return_aux`` defaults to ``self.training`` (aux heads only matter for the
        loss). Aux heads are skipped when absent (after :meth:`export_inference`) or
        when ``return_aux`` is false: only the last block's head is evaluated.

        Returns a dict with ``logits_final`` ``(B,)``, ``logits_aux`` (list of ``(B,)``,
        shallow -> deep, empty when unused), ``features_fused`` (list of ``(B, fused_dim)``
        pre-head features, aux first, final last), ``head_type``, and optionally
        ``tokens`` (final-layer normalised tokens ``[B, N, d]``).
        """
        use_aux = (self.training if return_aux is None else bool(return_aux)) and len(self.aux_heads) > 0
        n_last = self.n_supervised if use_aux else 1
        tokens = self.get_intermediate_tokens(pixel_values, n_last=n_last, apply_norm=True)

        feats = [self.fuse(t) for t in tokens]
        logits_aux = [head(f).squeeze(-1) for head, f in zip(self.aux_heads, feats[:-1])] if use_aux else []
        logits_final = self.final_head(feats[-1]).squeeze(-1)
        out: dict[str, Any] = {
            "logits_final": logits_final,
            "logits_aux": logits_aux,
            "features_fused": feats,
            "head_type": self.head_type,
        }
        if return_tokens:
            out["tokens"] = tokens[-1]
        return out

    # -- inference export ------------------------------------------------------------------
    def export_inference(self, merge_lora_weights: bool = False) -> "DinoMacModel":
        """Strip auxiliary heads (in place) and freeze for deployment.

        Afterwards ``forward`` evaluates only the last block's head and the state dict
        contains no ``aux_heads.*`` keys. ``merge_lora_weights=True`` additionally bakes
        ``W + (alpha/r) B A`` into the Q/K/V linears (irreversible, faster, no LoRA keys).
        """
        self.aux_heads = nn.ModuleList()
        self.n_aux_heads = 0
        self.n_supervised = 1
        self.inference_only = True
        if merge_lora_weights:
            merge_lora(self.backbone)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    # -- sanity checks -------------------------------------------------------------------------
    def verify_frozen_front(self, device: str | torch.device | None = None) -> None:
        """Prove blocks ``< lora_start_block`` build no autograd graph.

        Checks (i) no trainable parameter in embeddings / front blocks and (ii) that the
        front, run *without* the ``no_grad`` guard and with grad mode on, yields a tensor
        with ``requires_grad == False`` for an input without grad.
        """
        parts = self._parts
        for name, mod in [("embeddings", parts.embeddings)] + [
            (f"block{i}", b) for i, b in enumerate(list(parts.blocks)[: self.lora_start_block])
        ]:
            bad = [n for n, p in mod.named_parameters() if p.requires_grad]
            assert not bad, f"{name} has trainable params: {bad}"
        device = device or next(self.parameters()).device
        x = torch.zeros(1, 3, 224, 224, device=device)  # 224 is a multiple of 14 and 16
        assert not x.requires_grad
        with torch.enable_grad():
            hidden, _ = self._front(x)
        assert not hidden.requires_grad and hidden.grad_fn is None, (
            "frozen front blocks built an autograd graph"
        )


def _run_block(block: nn.Module, hidden: Tensor, kwargs: dict[str, Any]) -> Tensor:
    out = block(hidden, **kwargs)
    return out[0] if isinstance(out, (tuple, list)) else out
