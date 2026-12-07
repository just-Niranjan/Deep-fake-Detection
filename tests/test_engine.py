"""Engine tests on a tiny random-init DINOv3 backbone (12 blocks, d=32, 64 x 64 inputs) on CUDA.

Same code path as the real run: ``DinoMacModel`` + LoRA, ``create_optimizer``, ``create_scheduler``,
``train_one_step`` (gradient accumulation, SupCon, aux heads), ``save_checkpoint`` / ``load_checkpoint``
and ``predict_logits``. No CPU fallback exists in the engine, so these tests need the GPU too.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch
from conftest import build_random_backbone, tiny_dinov3_config
from sklearn.metrics import roc_auc_score

from dinomac import engine
from dinomac.config import load_config
from dinomac.model import DinoMacModel

IMG = 64


def make_cfg(**kw) -> engine.TrainConfig:
    base = dict(name="tiny", n_seen=64, effective_batch=8, microbatch=4, lr_lora=2e-4, lr_heads=1e-3,
                precision="fp32", num_workers=0, eval_num_workers=0, image_size=IMG)
    base.update(kw)
    return engine.TrainConfig(**base)


def make_model(cfg: engine.TrainConfig, seed: int = 0) -> DinoMacModel:
    engine.set_seed(seed)
    backbone = build_random_backbone(tiny_dinov3_config(drop_path_rate=cfg.drop_path), "cuda", seed=seed)
    return DinoMacModel(
        backbone, head_type=cfg.head_type, n_aux_heads=cfg.n_aux, lora_start_block=cfg.lora_start_block,
        lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha, head_dropout=cfg.head_dropout,
    ).to("cuda")


def synthetic_batch(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 [n, 64, 64, 3] images; the label is carried by brightness plus noise (learnable)."""
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    base = np.where(y == 1, 150, 100)[:, None, None, None]
    x = np.clip(base + rng.normal(0, 40, (n, IMG, IMG, 3)), 0, 255).astype(np.uint8)
    return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def microbatches(x, y, mb: int):
    return [(x[i : i + mb], y[i : i + mb]) for i in range(0, len(x), mb)]


@torch.no_grad()
def eval_loss(model, x, y, cfg) -> float:
    """Deterministic (eval-mode) final-head BCE on a fixed batch."""
    was = model.training
    model.eval()
    logits = model(engine.prepare_images(x), return_aux=False)["logits_final"].float()
    model.train(was)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, y.cuda().float()).item()


# --------------------------------------------------------------------------- #
# Configuration validation
# --------------------------------------------------------------------------- #


def test_train_config_validation():
    assert make_cfg().total_steps == 8 and make_cfg().accumulation_steps == 2
    with pytest.raises(ValueError):
        make_cfg(n_seen=60)  # not a multiple of the effective batch
    with pytest.raises(ValueError):
        make_cfg(microbatch=3)  # does not divide the effective batch
    with pytest.raises(ValueError):
        make_cfg(microbatch=2, effective_batch=8)  # SupCon needs >= 3 per microbatch
    make_cfg(microbatch=2, effective_batch=8, use_supcon=False, head_type="cls")  # fine without SupCon
    with pytest.raises(ValueError):
        make_cfg(precision="fp8")
    with pytest.raises(ValueError):
        engine.TrainConfig.from_dict({"bogus": 1})


def test_f1_and_f2_project_configs_map_to_identical_training_settings():
    gen = {"microbatch": 16, "samples_seen": 51200, "precision": "bf16", "num_workers": 4}
    mapped = {}
    for name in ("f1_cls", "f2_mac"):
        cfg = load_config(f"configs/tier1/{name}.yaml")
        cfg["train"].update(gen)
        mapped[name] = engine._train_config_from_project(cfg)
    a, b = (dataclasses.asdict(mapped[n]) for n in ("f1_cls", "f2_mac"))
    differing = {k for k in a if a[k] != b[k]}
    assert differing == {"name", "output_dir", "head_type", "use_aux", "n_aux_heads", "use_supcon"}, differing
    assert (a["head_type"], a["use_aux"], a["use_supcon"], a["n_aux_heads"]) == ("cls", False, False, 0)
    assert (b["head_type"], b["use_aux"], b["use_supcon"], b["n_aux_heads"]) == ("mac", True, True, 3)
    for k in ("seed", "n_seen", "effective_batch", "microbatch", "lr_lora", "lr_heads", "weight_decay",
              "warmup_frac", "grad_clip", "precision", "n_val_passes", "image_size", "lora_rank",
              "lora_alpha", "lora_start_block", "drop_path", "head_dropout"):
        assert a[k] == b[k], k
    assert (b["lr_lora"], b["lr_heads"], b["weight_decay"], b["effective_batch"]) == (2e-4, 1e-3, 0.01, 64)
    assert mapped["f1_cls"].config_hash() != mapped["f2_mac"].config_hash()
    assert mapped["f2_mac"].n_aux == 3 and mapped["f1_cls"].n_aux == 0


def test_smoke_run_never_writes_into_the_real_run_directory():
    cfg = load_config("configs/tier1/f2_mac.yaml")
    cfg["train"].update({"microbatch": 16, "samples_seen": 51200, "precision": "bf16", "num_workers": 4})
    smoke = engine._train_config_from_project(cfg, smoke=True)
    real = engine._train_config_from_project(cfg)
    assert smoke.run_dir != real.run_dir and smoke.run_dir.name == "f2_mac_smoke"
    assert smoke.n_seen == 8000 and smoke.n_seen % smoke.effective_batch == 0


# --------------------------------------------------------------------------- #
# Optimizer and scheduler
# --------------------------------------------------------------------------- #


def test_optimizer_groups_lora_2e4_heads_1e3_decay_001_covering_each_trainable_parameter_once():
    cfg = make_cfg()
    model = make_model(cfg)
    opt = engine.create_optimizer(model, cfg)
    assert isinstance(opt, torch.optim.AdamW) and len(opt.param_groups) == 2
    g_lora, g_heads = opt.param_groups
    assert (g_lora["lr"], g_heads["lr"]) == (2e-4, 1e-3)
    assert g_lora["weight_decay"] == g_heads["weight_decay"] == 0.01
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(p.requires_grad for p in model.parameters())
    assert {id(p) for p in g_lora["params"]} == {id(p) for p in model.lora_parameters()}
    assert {id(p) for p in g_heads["params"]} == {id(p) for p in model.heads_parameters()}


def test_scheduler_is_5_percent_linear_warmup_then_cosine():
    cfg = make_cfg(n_seen=800)  # 100 steps -> 5 warmup steps
    model = make_model(cfg)
    opt = engine.create_optimizer(model, cfg)
    sched = engine.create_scheduler(opt, cfg.total_steps, cfg.warmup_frac)
    lrs = []
    for _ in range(cfg.total_steps):
        lrs.append([g["lr"] for g in opt.param_groups])
        opt.step()
        sched.step()
    lora, head = np.array([l[0] for l in lrs]), np.array([l[1] for l in lrs])
    assert lora[:5] == pytest.approx(2e-4 * np.arange(1, 6) / 5)  # linear warmup, reaches the peak at step 4
    assert lora.max() == pytest.approx(2e-4) and head.max() == pytest.approx(1e-3)
    assert np.all(np.diff(lora[4:]) <= 1e-15)  # monotone non-increasing after the peak
    assert lora[-1] < 1e-7 and lora[50] == pytest.approx(2e-4 * 0.5 * (1 + np.cos(np.pi * 45 / 95)), rel=1e-6)
    assert head / lora == pytest.approx(np.full(100, 5.0))  # both groups follow the same shape


# --------------------------------------------------------------------------- #
# Training step
# --------------------------------------------------------------------------- #


def test_one_training_step_lowers_loss_on_a_tiny_overfit_batch():
    cfg = make_cfg()
    model = make_model(cfg)
    opt = engine.create_optimizer(model, cfg)
    amp = engine.AmpPrecision("fp32")
    x, y = synthetic_batch(8, seed=1)
    before = eval_loss(model, x, y, cfg)
    stats = engine.train_one_step(model, opt, None, amp, microbatches(x, y, 4), cfg)
    after = eval_loss(model, x, y, cfg)
    assert np.isfinite(stats.loss) and np.isfinite(stats.grad_norm) and stats.stepped and stats.samples == 8
    assert len(stats.loss_aux) == 3 and stats.lrs == [2e-4, 1e-3]
    assert after < before, f"one step did not lower the loss: {before:.5f} -> {after:.5f}"
    for _ in range(25):  # and the batch can be overfit
        engine.train_one_step(model, opt, None, amp, microbatches(x, y, 4), cfg)
    assert eval_loss(model, x, y, cfg) < 0.5 * before


def test_gradient_accumulation_equals_one_big_batch_for_a_bce_only_model():
    """Without SupCon (per-microbatch by design) 2 x 4 accumulated equals one batch of 8."""
    cfg4 = make_cfg(head_type="cls", use_aux=False, use_supcon=False, n_aux_heads=0)
    cfg8 = make_cfg(head_type="cls", use_aux=False, use_supcon=False, n_aux_heads=0, microbatch=8)
    x, y = synthetic_batch(8, seed=2)
    out = []
    amp = engine.AmpPrecision("fp32")  # enables TF32 (the training policy) ...
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # ... which this exactness
    torch.set_float32_matmul_precision("highest")  # test must not use: TF32 rounding differs per batch shape
    for cfg, mb in ((cfg4, 4), (cfg8, 8)):
        model = make_model(cfg, seed=3)
        for m in model.modules():  # remove stochastic layers so both runs see identical networks
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        for blk in model.backbone.model.layer:
            blk.drop_path = torch.nn.Identity()
        opt = engine.create_optimizer(model, cfg)
        st = engine.train_one_step(model, opt, None, amp, microbatches(x, y, mb), cfg)
        out.append((st.loss, torch.cat([p.detach().flatten() for p in model.heads_parameters()])))
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old[0], old[1]
    torch.set_float32_matmul_precision(old[2])
    assert out[0][0] == pytest.approx(out[1][0], rel=1e-5)
    assert torch.allclose(out[0][1], out[1][1], atol=1e-6)


def test_non_finite_loss_raises_before_touching_the_weights():
    cfg = make_cfg()
    model = make_model(cfg)
    opt = engine.create_optimizer(model, cfg)
    x, y = synthetic_batch(8)
    snapshot = [p.detach().clone() for p in model.heads_parameters()]
    with torch.no_grad():
        model.final_head[0].weight[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        engine.train_one_step(model, opt, None, engine.AmpPrecision("fp32"), microbatches(x, y, 4), cfg)
    after = [p.detach() for p in model.heads_parameters()]
    changed = [i for i, (a, b) in enumerate(zip(snapshot, after)) if not torch.equal(a, b) and not torch.isnan(b).any()]
    assert not changed


def test_wrong_number_of_microbatches_is_rejected():
    cfg = make_cfg()
    model = make_model(cfg)
    x, y = synthetic_batch(8)
    with pytest.raises(ValueError):
        engine.train_one_step(model, engine.create_optimizer(model, cfg), None, engine.AmpPrecision("fp32"),
                              microbatches(x[:4], y[:4], 4), cfg)


# --------------------------------------------------------------------------- #
# Checkpoint save / resume gives the identical next-step loss
# --------------------------------------------------------------------------- #


def _make_run(cfg, seed=0):
    model = make_model(cfg, seed=seed)
    opt = engine.create_optimizer(model, cfg)
    sched = engine.create_scheduler(opt, cfg.total_steps, cfg.warmup_frac)
    return model, opt, sched, engine.AmpPrecision("fp32")


def test_checkpoint_resume_reproduces_the_next_step_loss(tmp_path):
    cfg = make_cfg()
    x, y = synthetic_batch(8, seed=4)
    model, opt, sched, amp = _make_run(cfg)
    for _ in range(3):
        engine.train_one_step(model, opt, sched, amp, microbatches(x, y, 4), cfg)
    ckpt = engine.save_checkpoint(tmp_path / "last.pt", model, opt, sched, amp, extra={"step": 3})
    assert ckpt.is_file() and not list(tmp_path.glob("*.tmp"))  # atomic write leaves no temp file
    continued = engine.train_one_step(model, opt, sched, amp, microbatches(x, y, 4), cfg)  # step 4, original run
    ref_weights = torch.cat([p.detach().flatten() for p in model.trainable_parameters()]) if hasattr(
        model, "trainable_parameters") else torch.cat([p.detach().flatten() for p in model.heads_parameters()])

    model2, opt2, sched2, amp2 = _make_run(cfg)  # a fresh process would rebuild exactly this
    extra = engine.load_checkpoint(ckpt, model2, opt2, sched2, amp2, restore_rng=True)
    assert extra == {"step": 3}
    resumed = engine.train_one_step(model2, opt2, sched2, amp2, microbatches(x, y, 4), cfg)  # step 4, resumed
    assert resumed.loss == continued.loss  # bit-identical: weights, optimizer state, lr and RNG all restored
    assert resumed.loss_aux == continued.loss_aux and resumed.lrs == continued.lrs
    assert resumed.grad_norm == pytest.approx(continued.grad_norm, rel=1e-6)
    new_weights = torch.cat([p.detach().flatten() for p in model2.heads_parameters()])
    assert torch.allclose(new_weights, ref_weights, atol=1e-7)


def test_resume_without_restoring_rng_or_optimizer_state_does_not_reproduce(tmp_path):
    """Guards the guard: the reproduction above is not trivially true."""
    cfg = make_cfg()
    x, y = synthetic_batch(8, seed=4)
    model, opt, sched, amp = _make_run(cfg)
    for _ in range(3):
        engine.train_one_step(model, opt, sched, amp, microbatches(x, y, 4), cfg)
    ckpt = engine.save_checkpoint(tmp_path / "last.pt", model, opt, sched, amp)
    continued = engine.train_one_step(model, opt, sched, amp, microbatches(x, y, 4), cfg)
    model2, opt2, sched2, amp2 = _make_run(cfg, seed=0)
    engine.load_checkpoint(ckpt, model2, None, None, None, restore_rng=False)  # weights only
    torch.manual_seed(12345)
    sloppy = engine.train_one_step(model2, opt2, sched2, amp2, microbatches(x, y, 4), cfg)
    assert sloppy.loss != continued.loss


def test_checkpoint_rejects_a_mismatched_model(tmp_path):
    cfg = make_cfg()
    model, opt, sched, amp = _make_run(cfg)
    ckpt = engine.save_checkpoint(tmp_path / "m.pt", model, opt, sched, amp)
    cls_cfg = make_cfg(head_type="cls", use_aux=False, use_supcon=False, n_aux_heads=0)
    other = make_model(cls_cfg)
    with pytest.raises(RuntimeError, match="mismatch"):
        engine.load_checkpoint(ckpt, other)
    state = engine.trainable_state_dict(model)
    assert len(state) == 52 and all(not k.startswith("backbone.model.layer.0.") for k in state)  # LoRA + heads only


# --------------------------------------------------------------------------- #
# Evaluation refuses to run without frozen.json (test labels never guide a choice)
# --------------------------------------------------------------------------- #


def _frozen_kwargs(ckpt):
    return dict(checkpoint_path=ckpt, threshold=0.37, manifest_hash="m" * 64, seed=42, config_hash="c" * 64)


def test_load_frozen_and_evaluate_refuse_without_frozen_json(tmp_path):
    run = tmp_path / "f2_mac"
    run.mkdir()
    (run / "best.pt").write_bytes(b"checkpoint exists, but it was never frozen")
    (run / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(engine.FrozenMissingError, match="frozen.json"):
        engine.load_frozen(run)
    with pytest.raises(engine.FrozenMissingError):
        engine.evaluate(run)  # path-based entry: gate is the first thing that happens, no data/GPU touched
    assert not (tmp_path / "eval").exists()  # nothing was written
    assert issubclass(engine.FrozenMissingError, RuntimeError)


def test_cli_evaluate_refuses_before_any_model_is_evaluated(tmp_path):
    cfg = load_config("configs/base.yaml", {"runs_dir": (tmp_path / "runs").as_posix()})
    (tmp_path / "runs" / "f1_cls").mkdir(parents=True)
    (tmp_path / "runs" / "f1_cls" / "frozen.json").write_text("{}", encoding="utf-8")  # F1 half-frozen
    # F2 has no frozen.json at all: no model may be evaluated, not even the frozen one
    with pytest.raises((engine.FrozenMissingError, RuntimeError)):
        engine.evaluate(cfg, ["f1_cls", "f2_mac"])
    assert not (tmp_path / "runs" / "eval").exists()
    with pytest.raises(engine.FrozenMissingError):
        engine.evaluate(cfg, ["f2_mac"])


def test_frozen_json_roundtrip_is_complete_and_immutable(tmp_path):
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"weights")
    payload = engine.write_frozen(tmp_path, **_frozen_kwargs(ckpt))
    loaded = engine.load_frozen(tmp_path)
    assert loaded == json.loads((tmp_path / "frozen.json").read_text(encoding="utf-8")) == payload
    from dinomac.data import file_sha256

    assert loaded["checkpoint_hash"] == file_sha256(ckpt) and len(loaded["checkpoint_hash"]) == 64
    assert (loaded["threshold"], loaded["seed"], loaded["manifest_hash"], loaded["config_hash"]) == (
        0.37, 42, "m" * 64, "c" * 64)
    with pytest.raises(RuntimeError, match="immutable"):
        engine.write_frozen(tmp_path, **_frozen_kwargs(ckpt))  # frozen runs cannot be re-frozen
    (tmp_path / "frozen.json").write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete"):
        engine.load_frozen(tmp_path)


# --------------------------------------------------------------------------- #
# Reproducibility: the same seed gives the same validation AUC (within 1e-3)
# --------------------------------------------------------------------------- #


def _train_and_validate(seed: int) -> tuple[float, np.ndarray]:
    cfg = make_cfg()
    model, opt, sched, amp = _make_run(cfg, seed=seed)
    x, y = synthetic_batch(8, seed=11)
    for _ in range(4):
        engine.train_one_step(model, opt, sched, amp, microbatches(x, y, 4), cfg)
    vx, vy = synthetic_batch(64, seed=99)
    logits, labels = engine.predict_logits(model, engine.iter_array_batches(vx.numpy(), vy.numpy(), 16), amp)
    return float(roc_auc_score(labels, logits)), logits


def test_same_seed_reproduces_validation_auc_within_1e_3():
    auc_a, logits_a = _train_and_validate(seed=7)
    auc_b, logits_b = _train_and_validate(seed=7)
    assert abs(auc_a - auc_b) < 1e-3
    assert np.allclose(logits_a, logits_b, atol=1e-4)
    _, logits_c = _train_and_validate(seed=8)
    assert not np.allclose(logits_a, logits_c, atol=1e-4)  # a different seed really is different


def test_predict_logits_is_deterministic_eval_and_restores_train_mode():
    cfg = make_cfg()
    model, _, _, amp = _make_run(cfg)
    vx, vy = synthetic_batch(16, seed=5)
    model.train()
    a, ya = engine.predict_logits(model, engine.iter_array_batches(vx.numpy(), vy.numpy(), 8), amp)
    b, yb = engine.predict_logits(model, engine.iter_array_batches(vx.numpy(), vy.numpy(), 8), amp)
    assert model.training and np.array_equal(a, b) and np.array_equal(ya, vy.numpy()) and a.dtype == np.float32
    with pytest.raises(ValueError):
        engine.predict_logits(model, iter(()), amp)


# --------------------------------------------------------------------------- #
# Samples-seen budget and resumable sampling
# --------------------------------------------------------------------------- #


def test_seen_sampler_yields_exactly_n_seen_keys_and_resumes_identically():
    full = list(engine.SeenSampler(n_items=100, n_seen=350, seed=42))
    assert len(full) == 350 == len(engine.SeenSampler(100, 350, 42))
    for epoch in range(3):  # every image exactly once per full epoch
        chunk = full[epoch * 100 : (epoch + 1) * 100]
        assert sorted(i for i, _ in chunk) == list(range(100)) and {e for _, e in chunk} == {epoch}
    assert {e for _, e in full[300:]} == {3} and len({i for i, _ in full[300:]}) == 50
    assert full[:100] != full[100:200]  # reshuffled each epoch
    assert list(engine.SeenSampler(100, 350, 42, start=137)) == full[137:]  # resume continues the sequence
    assert list(engine.SeenSampler(100, 350, 43))[:20] != full[:20]
    with pytest.raises(ValueError):
        engine.SeenSampler(100, 350, 42, start=351)


def test_prepare_images_normalises_with_imagenet_statistics_on_gpu():
    x = torch.full((2, IMG, IMG, 3), 255, dtype=torch.uint8)
    out = engine.prepare_images(x)
    assert out.is_cuda and out.shape == (2, 3, IMG, IMG) and out.dtype == torch.float32
    expected = (1.0 - torch.tensor(engine.IMAGENET_MEAN)) / torch.tensor(engine.IMAGENET_STD)
    assert torch.allclose(out[0, :, 0, 0].cpu(), expected, atol=1e-6)


def test_amp_precision_modes():
    assert engine.AmpPrecision("bf16").dtype == torch.bfloat16
    assert engine.AmpPrecision("fp16").scaler.is_enabled() and not engine.AmpPrecision("bf16").scaler.is_enabled()
    assert engine.AmpPrecision("fp32").dtype is None
    with pytest.raises(ValueError):
        engine.AmpPrecision("fp64")
    assert engine.require_cuda().type == "cuda"
