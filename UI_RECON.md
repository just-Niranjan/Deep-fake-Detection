# UI recon (U0)

Read-only survey of the trained project before any UI code. Nothing under `runs/`, `Dataset/`, `reports/`, or `figures/` was modified.

## Checkpoints and thresholds

| Model | Run | Checkpoint | Frozen threshold (probability of fake) | Head |
| --- | --- | --- | --- | --- |
| F1, the default served model | `runs/f1_cls/` | `best.pt`, hash `418fb30bf1b040906cfb181b3f7e93f4a50ba328979db19b5663d115b2126ecf` | 0.9707134889852906 | CLS, `n_aux_heads` 0 |
| F2 | `runs/f2_mac/` | `best.pt`, hash `bd3a807552369df851fc9f1c963e81e570645b4a01945ab3ea7f2c183d2374f1` | 0.978847901833761 | MAC, `n_aux_heads` 3, stripped at export |

Both `frozen.json` files say the threshold is the sigmoid of the final-head logit, chosen so clean validation reals have FPR at most 1% (`val_n_real` 3000). Precision is fp32. Backbone is `facebook/dinov3-vits16-pretrain-lvd1689m`. Seed 42. Manifest hash `68c42a828f69ca9f3822437e12a824f7004e3d30f93cb2aaa79fcd82e61f8de9`.

`runs/f1_cls/config.json` and `runs/f2_mac/config.json` are what `engine.build_model` needs (LoRA rank 8, alpha 16, start block 6, 128,768 samples seen). `engine.load_checkpoint` then `DinoMacModel.export_inference` is the serving path. Export strips auxiliary heads, so inference uses the final head only.

Smoke and tier-0 runs (`f2_mac_smoke`, `tier0/m0`, `tier0/e1`) are not served.

## Validation scores for the balanced threshold

`runs/f1_cls/val_clean_scores.npz` and `runs/f2_mac/val_clean_scores.npz` each hold `logits` and `labels` with shape (6000,). These are the clean Val-S scores written when the run was frozen. The balanced threshold (Youden's J) is computed from these files only. Test labels are not an input to that choice.

Saved test predictions for the "what this threshold did on the test set" note: `runs/eval/f1_cls/preds_clean.npz` and `runs/eval/f2_mac/preds_clean.npz` (`logits`, `labels`, `rel_paths`, 10,905 rows).

## Evaluation files the dashboard reads

- `runs/eval/f1_cls/metrics.json`, `runs/eval/f2_mac/metrics.json` (also `m0`, `e1`, not the served models).
- `runs/eval/benchmark.json` (batch-1 fp32 latency).
- `runs/eval/<model>/preds_<condition>.npz` for the acceptance bootstrap.
- `figures/fig01_data_audit.png` through `figures/fig18_wallclock.png`, each with a CSV.
- Acceptance logic already lives in `dinomac/report.py` (`_c0` … `_c5`) and reads those files. The API calls those functions so the chips match the report.

## Code to reuse

| Need | Symbol |
| --- | --- |
| Build and load | `dinomac.engine.build_model`, `load_checkpoint`, `load_frozen`, `prepare_images`, `require_cuda` |
| Export | `DinoMacModel.export_inference` |
| Eval crop | `dinomac.data.center_crop`, `is_native_like`, `load_rgb` |
| Resize | `dinomac.data._resize_short_side` (the project's bicubic) |
| Normalize | `prepare_images` (ImageNet mean/std, uint8 NHWC to float NCHW) |
| Score to probability | `dinomac.metrics.sigmoid` |
| Corruptions | `dinomac.corruptions.apply_condition`, `condition_seed`, `SEEN_CONDITIONS` (15) |
| Pixel hash for the corruption seed | `dinomac.data.pixel_sha256` |

Eval order for a native ~256 image is decode RGB, then `center_crop` 224, then `prepare_images`. Uploads that are not native-like follow the UI spec: short side to 256, then a 224 center crop. That differs from training, which resizes the short side to 224, and the About page says so.

## Samples

`Dataset/Test/Real` and `Dataset/Test/Fake` are readable JPEGs. The sample picker uses a fixed NumPy seed (42) and does not write into `Dataset/`.

## Environment

- Python 3.12 venv at `.venv`. Pillow is already installed.
- Node v24.11.0 and npm 11.6.1, so the frontend is Vite + React + TypeScript. No vanilla fallback.
- The folder is not a git repository. Per-phase commits are recorded as not done in `UI_DECISIONS.md` rather than running `git init` over `Dataset/`.
- GPU path is CUDA via `require_cuda` (TF32 on), matching evaluation. CPU only with `--device cpu`.
