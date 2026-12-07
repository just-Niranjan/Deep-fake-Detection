"""Phase 4 gate: backbone wrapper, token order, MAC fusion, LoRA install, frozen front, heads, export.

Structure tests run on a random-init DINOv3 ViT-S-shaped backbone built from a config (no download,
identical architecture: d=384, 12 blocks, 4 registers, patch 16). ``test_pretrained_*`` repeats the
key contract checks on the real ``facebook/dinov3-vits16-pretrain-lvd1689m`` weights from the local
Hugging Face cache (``python -m dinomac doctor`` downloads them).
"""

from __future__ import annotations

import copy
import re

import pytest
import torch
import torch.nn.functional as F
from conftest import build_random_backbone, tiny_dinov3_config

from dinomac.config import load_config
from dinomac.losses import compute_loss
from dinomac.lora import LoRALinear, count_lora_params, lora_b_is_zero
from dinomac.model import DinoMacModel, assert_token_layout, head_parameter_count, load_backbone, mac_fuse

D, BLOCKS, REGS, PATCHES = 384, 12, 4, 196
LORA_PARAMS = 6 * 3 * (2 * D * 8)  # 110,592
HEAD_PARAMS_ONE = 2304 * 384 + 384 + 384 * 1 + 1  # 885,505
HEAD_PARAMS = 4 * HEAD_PARAMS_ONE  # 3,542,020
BASE_REPO = load_config("configs/base.yaml")["backbone"]


def vits_config(**kw):
    return tiny_dinov3_config(hidden_size=D, intermediate_size=4 * D, num_attention_heads=6,
                              image_size=224, **kw)


@pytest.fixture()
def raw_backbone(device):
    """Random-init ViT-S-shaped backbone, drop path 0.1, SDPA (fresh per test: wrappers mutate it)."""
    return build_random_backbone(vits_config(drop_path_rate=0.1), device, seed=0)


@pytest.fixture()
def fp32_exact(device):
    """FP32 without TF32 so that parity differences are real differences."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def images(batch: int, device: str, seed: int = 0, size: int = 224) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 3, size, size, generator=g).to(device)


# --------------------------------------------------------------------------- #
# Token order and count
# --------------------------------------------------------------------------- #


def test_token_order_is_cls_registers_patches_in_the_transformers_source(raw_backbone, device):
    """Set every token source to a distinct sentinel and read the embeddings output."""
    emb = raw_backbone.embeddings
    with torch.no_grad():
        emb.cls_token.fill_(1.0)
        for i in range(REGS):
            emb.register_tokens[:, i].fill_(2.0 + i)
        emb.patch_embeddings.weight.zero_()
        emb.patch_embeddings.bias.fill_(7.0)
        tokens = emb(images(2, device))
    assert tokens.shape == (2, 1 + REGS + PATCHES, D)  # 201 tokens at 224 x 224
    assert torch.all(tokens[:, 0] == 1.0)  # CLS first
    for i in range(REGS):
        assert torch.all(tokens[:, 1 + i] == 2.0 + i), f"register {i} is not at position {1 + i}"
    assert torch.all(tokens[:, 1 + REGS :] == 7.0)  # patches last
    assert_token_layout(tokens, REGS, PATCHES)


def test_model_outputs_201_tokens_and_assert_token_layout_catches_wrong_counts(raw_backbone, device):
    model = DinoMacModel(raw_backbone).eval()
    with torch.no_grad():
        out = model(images(2, device), return_tokens=True)
    assert out["tokens"].shape == (2, 201, D)
    with pytest.raises(AssertionError):
        assert_token_layout(out["tokens"], REGS, num_patches=195)
    with pytest.raises(AssertionError):
        assert_token_layout(out["tokens"][:, :4], REGS)  # fewer tokens than 1 + registers + 1 patch


# --------------------------------------------------------------------------- #
# MAC fusion
# --------------------------------------------------------------------------- #


def test_mac_vector_is_cls_each_register_and_mean_patch_length_2304(device):
    g = torch.Generator().manual_seed(1)
    tokens = torch.randn(3, 201, D, generator=g).to(device)
    fused = mac_fuse(tokens, REGS)
    assert fused.shape == (3, 2304) and fused.shape[1] == 6 * D
    assert torch.equal(fused[:, :D], tokens[:, 0])
    for i in range(REGS):  # registers stay separate, in order
        assert torch.equal(fused[:, D * (1 + i) : D * (2 + i)], tokens[:, 1 + i])
    assert torch.allclose(fused[:, 5 * D :], tokens[:, 5:].mean(dim=1), atol=1e-6)
    assert fused[:, 5 * D :].abs().max() < fused[:, :D].abs().max()  # averaged, not summed


def test_cls_model_uses_only_the_final_cls_token(raw_backbone, device):
    model = DinoMacModel(raw_backbone, head_type="cls").eval()
    with torch.no_grad():
        out = model(images(2, device), return_tokens=True)
    assert model.fused_dim == D and out["features_fused"][-1].shape == (2, D)
    assert torch.equal(out["features_fused"][-1], out["tokens"][:, 0])


# --------------------------------------------------------------------------- #
# LoRA installation and parameter accounting
# --------------------------------------------------------------------------- #


def test_lora_in_exactly_blocks_6_to_11_qkv_with_110592_parameters(raw_backbone):
    model = DinoMacModel(raw_backbone, lora_start_block=6, lora_rank=8, lora_alpha=16)
    sites = {n for n, m in model.backbone.named_modules() if isinstance(m, LoRALinear)}
    expected = {f"model.layer.{i}.attention.{p}_proj" for i in range(6, 12) for p in "qkv"}
    assert sites == expected and len(sites) == 18  # 6 blocks x 3 projections, nothing else
    assert all(m.rank == 8 and m.alpha == 16 and m.scaling == 2.0
               for m in model.backbone.modules() if isinstance(m, LoRALinear))
    assert count_lora_params(model.backbone) == LORA_PARAMS == 110_592
    assert model.verify_lora() == {"adapted_projections": 18, "lora_params": 110_592, "blocks": 12}
    assert lora_b_is_zero(model.backbone)  # B initialised to zero
    assert all(p.requires_grad for p in model.lora_parameters())
    assert not any(isinstance(m, LoRALinear) for n, m in model.backbone.named_modules()
                   if re.search(r"layer\.([0-5])\.", n))


def test_head_parameter_count_is_3542020(raw_backbone):
    model = DinoMacModel(raw_backbone)
    assert head_parameter_count(2304, 384) == HEAD_PARAMS_ONE == 885_505
    assert sum(p.numel() for p in model.heads_parameters()) == HEAD_PARAMS == 3_542_020
    assert len(model.aux_heads) == 3 and model.fused_dim == 2304
    counts = model.count_parameters()
    assert counts["heads"] == 3_542_020 and counts["lora"] == 110_592
    assert counts["trainable"] == 3_542_020 + 110_592  # nothing else is trainable
    for head in [*model.aux_heads, model.final_head]:
        layers = [type(m).__name__ for m in head]
        assert layers == ["Linear", "ReLU", "Dropout", "Linear"]
        assert (head[0].in_features, head[0].out_features, head[3].out_features) == (2304, 384, 1)
        assert head[2].p == 0.2


def test_cls_baseline_has_one_small_head(raw_backbone):
    model = DinoMacModel(raw_backbone, head_type="cls")
    assert len(model.aux_heads) == 0 and model.n_supervised == 1
    assert sum(p.numel() for p in model.heads_parameters()) == head_parameter_count(384, 384) == 148_225
    head = model.final_head
    assert (head[0].in_features, head[0].out_features, head[3].out_features, head[2].p) == (384, 384, 1, 0.2)


# --------------------------------------------------------------------------- #
# Equality with the base model at initialisation (FP32)
# --------------------------------------------------------------------------- #


def _hook_block_outputs(backbone, indices):
    store: dict[int, torch.Tensor] = {}
    handles = []
    for i in indices:
        def hook(_m, _inp, out, i=i):
            store[i] = out[0] if isinstance(out, (tuple, list)) else out
        handles.append(backbone.model.layer[i].register_forward_hook(hook))
    return store, handles


def test_outputs_equal_the_base_model_at_initialisation(raw_backbone, device, fp32_exact):
    base = copy.deepcopy(raw_backbone).eval()
    store, handles = _hook_block_outputs(base, range(8, 12))
    x = images(2, device, seed=3)
    with torch.no_grad():
        ref_last = base(pixel_values=x).last_hidden_state
    for h in handles:
        h.remove()
    model = DinoMacModel(raw_backbone).eval()
    with torch.no_grad():
        toks = model.get_intermediate_tokens(x)  # last four blocks, final LayerNorm applied
    assert len(toks) == 4
    assert (toks[-1] - ref_last).abs().max().item() < 1e-5
    for k, i in enumerate(range(8, 12)):  # every supervised layer equals base block i + the final norm
        with torch.no_grad():
            ref = base.norm(store[i])
        assert (toks[k] - ref).abs().max().item() < 1e-5, f"block {i}"


def test_lora_changes_outputs_only_after_b_is_nonzero(raw_backbone, device, fp32_exact):
    model = DinoMacModel(raw_backbone).eval()
    x = images(2, device, seed=4)
    with torch.no_grad():
        before = model.get_intermediate_tokens(x, n_last=1)[0]
        for m in model.backbone.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.normal_(0, 0.05)
        after = model.get_intermediate_tokens(x, n_last=1)[0]
    assert (after - before).abs().max().item() > 1e-3
    assert not lora_b_is_zero(model.backbone)


# --------------------------------------------------------------------------- #
# Frozen front: no autograd graph in blocks 0-5; gradients only on LoRA and heads
# --------------------------------------------------------------------------- #


def test_blocks_0_to_5_build_no_autograd_graph(raw_backbone, device):
    model = DinoMacModel(raw_backbone).train()
    store, handles = _hook_block_outputs(model.backbone, range(12))
    with torch.enable_grad():
        out = model(images(2, device))
        out["logits_final"].sum().backward()
    for h in handles:
        h.remove()
    for i in range(6):
        assert store[i].grad_fn is None and not store[i].requires_grad, f"block {i} has a grad_fn"
    for i in range(6, 12):
        assert store[i].grad_fn is not None and store[i].requires_grad, f"block {i} has no grad_fn"
    model.verify_frozen_front()


def test_after_one_backward_gradients_exist_only_on_lora_and_heads(raw_backbone, device):
    model = DinoMacModel(raw_backbone).train()
    labels = torch.tensor([0, 1, 0, 1], device=device)
    out = model(images(4, device))
    losses = compute_loss(out, labels)
    losses["total"].backward()
    lora_ids = {id(p) for p in model.lora_parameters()}
    head_ids = {id(p) for p in model.heads_parameters()}
    with_grad = {n for n, p in model.named_parameters() if p.grad is not None}
    expected = {n for n, p in model.named_parameters() if id(p) in lora_ids | head_ids}
    assert with_grad == expected, (sorted(with_grad - expected)[:5], sorted(expected - with_grad)[:5])
    assert len(with_grad) == len(lora_ids) + len(head_ids) == 36 + 16
    for n, p in model.named_parameters():
        assert p.requires_grad == (n in expected), n
        if n in expected:
            assert torch.isfinite(p.grad).all(), n
    for m in model.backbone.modules():  # B = 0 at init: dL/dB != 0 in every adapted layer
        if isinstance(m, LoRALinear):
            assert m.lora_B.grad.abs().sum() > 0


def test_all_four_heads_receive_gradient_from_their_own_layer(raw_backbone, device):
    model = DinoMacModel(raw_backbone).train()
    out = model(images(4, device))
    assert len(out["logits_aux"]) == 3 and len(out["features_fused"]) == 4
    out["logits_aux"][1].sum().backward()  # only aux head 2 contributes
    got = [any(p.grad is not None for p in h.parameters()) for h in [*model.aux_heads, model.final_head]]
    assert got == [False, True, False, False]


# --------------------------------------------------------------------------- #
# Stochastic regularisation, attention, precision
# --------------------------------------------------------------------------- #


def test_drop_path_and_head_dropout_are_active_in_train_and_off_in_eval(raw_backbone, device):
    assert raw_backbone.config.drop_path_rate == 0.1
    assert raw_backbone.config._attn_implementation == "sdpa"
    model = DinoMacModel(raw_backbone)
    x = images(2, device, seed=5)
    model.train()
    a, b = model(x)["logits_final"], model(x)["logits_final"]
    assert not torch.equal(a, b)  # drop path + dropout make train mode stochastic
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(x)["logits_final"], model(x)["logits_final"])


def test_forward_runs_under_bf16_autocast_and_is_finite(raw_backbone, device):
    model = DinoMacModel(raw_backbone).train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(images(4, device))
        loss = compute_loss(out, torch.tensor([0, 1, 0, 1], device=device))["total"]
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.lora_parameters())


# --------------------------------------------------------------------------- #
# Output convention and inference export
# --------------------------------------------------------------------------- #


def test_forward_output_contract(raw_backbone, device):
    model = DinoMacModel(raw_backbone)
    model.train()
    out = model(images(3, device))
    assert out["logits_final"].shape == (3,) and [t.shape for t in out["logits_aux"]] == [(3,)] * 3
    assert [f.shape for f in out["features_fused"]] == [(3, 2304)] * 4
    model.eval()
    with torch.no_grad():
        ev = model(images(3, device))
    assert ev["logits_aux"] == [] and len(ev["features_fused"]) == 1  # inference: last block's head only


def test_export_strips_auxiliary_heads_and_keeps_final_logits(raw_backbone, device, fp32_exact):
    model = DinoMacModel(raw_backbone).eval()
    x = images(2, device, seed=6)
    with torch.no_grad():
        before = model(x, return_aux=False)["logits_final"]
    assert any(k.startswith("aux_heads.") for k in model.state_dict())
    model.export_inference()
    keys = list(model.state_dict())
    assert not any(k.startswith("aux_heads.") for k in keys)
    assert any(k.startswith("final_head.") for k in keys) and len(model.aux_heads) == 0
    with torch.no_grad():
        after = model(x)["logits_final"]
    assert torch.equal(before, after)
    assert model.inference_only and not any(p.requires_grad for p in model.parameters())
    assert model(x, return_aux=True)["logits_aux"] == []  # nothing left to evaluate


def test_export_with_merge_matches_unmerged_logits(raw_backbone, device, fp32_exact):
    model = DinoMacModel(raw_backbone).eval()
    x = images(2, device, seed=7)
    with torch.no_grad():
        for m in model.backbone.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.normal_(0, 0.02)
        ref = model(x, return_aux=False)["logits_final"]
    model.export_inference(merge_lora_weights=True)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert not any("lora_" in k for k in model.state_dict())
    with torch.no_grad():
        merged = model(x)["logits_final"]
    assert (merged - ref).abs().max().item() < 1e-4


def test_constructor_validation(raw_backbone):
    with pytest.raises(ValueError):
        DinoMacModel(raw_backbone, head_type="avg")
    with pytest.raises(ValueError):
        DinoMacModel(raw_backbone, n_aux_heads=4)
    with pytest.raises(ValueError):
        DinoMacModel(raw_backbone, lora_start_block=12)


# --------------------------------------------------------------------------- #
# Real pretrained DINOv3-Small (local cache)
# --------------------------------------------------------------------------- #


def test_pretrained_dinov3_small_contract(device, fp32_exact):
    backbone = load_backbone(BASE_REPO, device, drop_path_rate=0.1, allow_fallback=False,
                             local_files_only=True)
    assert backbone.dinomac_repo_id == "facebook/dinov3-vits16-pretrain-lvd1689m"
    cfg = backbone.config
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.num_register_tokens, cfg.patch_size) == (384, 12, 4, 16)
    assert cfg.drop_path_rate == 0.1 and cfg._attn_implementation == "sdpa"
    # RoPE coordinate augmentation would make train-mode geometry differ from eval: it must be off
    assert cfg.pos_embed_shift is None and cfg.pos_embed_jitter is None and cfg.pos_embed_rescale is None
    base = copy.deepcopy(backbone).eval()
    model = DinoMacModel(backbone)
    assert model.count_parameters()["lora"] == 110_592
    assert sum(p.numel() for p in model.heads_parameters()) == 3_542_020
    model.eval()
    x = images(2, device, seed=8)
    with torch.no_grad():
        ref = base(pixel_values=x).last_hidden_state
        out = model(x, return_tokens=True)
    assert out["tokens"].shape == (2, 201, 384)
    assert (out["tokens"] - ref).abs().max().item() < 1e-5  # equals the base model at init
    assert out["features_fused"][-1].shape == (2, 2304)
    model.verify_frozen_front()
    # real pretrained backward: gradients only on LoRA and heads, one CUDA forward+backward
    model.train()
    losses = compute_loss(model(images(4, device)), torch.tensor([0, 1, 0, 1], device=device))
    losses["total"].backward()
    assert torch.isfinite(losses["total"])
    names = {n for n, p in model.named_parameters() if p.grad is not None}
    assert names and all(("lora_" in n) or n.startswith(("aux_heads.", "final_head.")) for n in names)
    del model, base, backbone
    torch.cuda.empty_cache()


def test_binary_cross_entropy_of_untrained_heads_is_near_log2(raw_backbone, device):
    """A freshly initialised model should be uninformative: loss close to ln 2, not an exploding value."""
    model = DinoMacModel(raw_backbone).eval()
    y = torch.tensor([0, 1] * 4, device=device)
    with torch.no_grad():
        lg = model(images(8, device, seed=9))["logits_final"]
    bce = F.binary_cross_entropy_with_logits(lg, y.float()).item()
    assert 0.3 < bce < 1.5
