# Cursor master prompt: DINO-MAC Lite (Fast)

A self-contained prompt that tells Cursor's agent to build, run, test, debug and report the whole project on your laptop. Cursor cannot see this chat or the architecture doc, so everything it needs is below.

**How to use it:** open an empty project folder in Cursor, switch to Agent mode with terminal access and command auto-run enabled, and paste everything under 'Prompt' as one message. For a long run, also save it as `.cursor/rules/dino-mac.mdc` so it survives context resets. Before starting: run `huggingface-cli login`, accept the DINOv3 license on the model page (the weights are gated), and put the dataset at `Dataset/`.

## Prompt

### 0. Role and mission

You are an autonomous senior ML engineer working in Cursor Agent mode, with full terminal access, on a Windows 11 laptop. Build, run, test, debug and report the project **DINO-MAC Lite (Fast)** end to end. Writing code is not the goal. The goal is a finished, tested, evaluated pipeline with verified plots and an honest report. Do not stop after scaffolding. Keep going until the definition of done in section 12 is met, or until a genuine blocker is logged under section 9.

**Research objective (do not overclaim):** test whether DINOv3-Small + LoRA + MAC (a head that fuses CLS, four register tokens and the mean patch token) keeps robustness to image degradations at low compute, on ONE public dataset, compared with a CLS-head baseline and frozen-feature models. This is not a reproduction of a paper, makes no cross-dataset claim, and makes no claim against any challenge result.

### 1. Hard rules (never violate)

1. **No fabricated numbers.** Every number in the report comes from files in `runs/` written by code.
2. **Test labels never guide any choice** (checkpoint, threshold, hyperparameters, subsets). The test split is evaluated once per final model, and only after `runs/<exp>/frozen.json` exists. The evaluation command must refuse to run otherwise.
3. **No silent deviations.** Never silently change the protocol, shrink data, drop a model, fall back to CPU, or lower precision. Every deviation goes into `DEVIATIONS.md` (what, why, effect on claims) and into the report.
4. **Fix root causes.** No bare `except`, no warning suppression to hide a problem, no loosened test or threshold to make something pass, no skipped test. If a test is wrong, fix it and explain why in the log.
5. **F1 and F2 are compared fairly:** same data, subsets, seeds, corruption seeds, preprocessing, sample budget, optimizer settings and microbatch.
6. **Training corruption is label-independent.** The sampler function must not receive labels.
7. **Do not modify `Dataset/`** and do not download other datasets (the Kaggle mirror is not used).
8. **Ask me a question only** for a missing secret or path, or a decision that blocks all progress. Otherwise decide, log the decision in `DECISIONS.md`, and continue.

### 2. Machine and environment

| Item | Value |
| --- | --- |
| OS | Windows 11 native (PowerShell), not WSL |
| CPU / RAM | Intel i7-13700H (6 performance + 8 efficiency cores), 16 GB DDR4 |
| GPU | RTX 3050 laptop, 6 GB VRAM, 75 W; Ampere, so bf16 and TF32 are available |
| Python | 3.10-3.12 in `.venv`; CUDA build of PyTorch matching `nvidia-smi` |
| Key packages | `transformers>=4.56` (the project was designed against 4.57.1), numpy, pandas, scikit-learn, pillow, tqdm, pyyaml, matplotlib, seaborn, pytest, psutil, huggingface\_hub, safetensors, pyarrow |
| Environment variables | `PYTHONUTF8=1`, `MPLBACKEND=Agg` |
| Not allowed | `torch.compile`, silent CPU fallback, `peft` (implement LoRA explicitly so install and parity checks are exact) |

Freeze versions to `requirements.lock` after the first successful `doctor` run. Run `git init` and commit after every phase.

**Models:** Small = `facebook/dinov3-vits16-pretrain-lvd1689m`, Base = `facebook/dinov3-vitb16-pretrain-lvd1689m` (verify the exact repo ids on the Hub). **Fallback only if gated access cannot be obtained after one honest attempt:** `facebook/dinov2-with-registers-small` and `-base` (CLS + 4 registers, patch size 14, 224 input gives 256 patches). Log it as a deviation and change every claim and title in the report accordingly.

### 3. Repository layout

```
dinomac/            data.py corruptions.py model.py lora.py losses.py engine.py
                    features.py metrics.py stats.py probe.py plots.py report.py cli.py
configs/            base.yaml tier0/*.yaml tier1/{f1_cls,f2_mac}.yaml generated/
tests/              test_env.py test_data.py test_corruptions.py test_model.py
                    test_losses.py test_metrics.py test_engine.py test_plots.py
data/               manifest.csv audit.json subsets.json materialized/
runs/               probe/ tier0/ f1_cls/ f2_mac/ eval/   (one folder per experiment, immutable)
figures/            *.png and the CSV behind every figure
reports/            REPORT.md REPORT.html
logs/               errors.md  <phase>_<timestamp>.log
PROGRESS.md DEVIATIONS.md DECISIONS.md BLOCKERS.md run_all.ps1 README.md
```

CLI: `python -m dinomac {doctor,audit,materialize,probe,extract,tier0,train,evaluate,benchmark,report,all}`.

### 4. Specification (authoritative)

**4.1 Data (single dataset, official splits).** Hugging Face `Hemg/deepfake-and-real-images`, local copy `Dataset/` with Train / Validation / Test and Real / Fake folders (about 190,335 images). Parse split and class names case-insensitively; ambiguous names fail instead of being guessed. Hash decoded RGB pixels, remove duplicates with priority test > validation > train, fail on conflicting labels, and report every exclusion. Record the native size distribution. If sizes are about 256 x 256, use a random 224 crop (train) and center 224 crop (eval) with no resize; otherwise resize the short side to 224, then crop, and log a deviation.

**Dataset path:** the dataset root is `Dataset/`. The former `Dataset/D2` folder was removed and all of its contents were copied directly into `Dataset/`, so `Dataset/` holds the Train / Validation / Test folders. Never look for or create a `D2` folder. If the audit finds the split folders anywhere else, report the actual layout, log the decision in `DECISIONS.md`, and continue with it.

| Set | Source | Size | Use |
| --- | --- | --- | --- |
| Pool | Train | 40,000 balanced, seed 42 | Tier 1 training draws |
| Feature subset | Pool | 20,000 balanced | Tier 0 cache, 3 views each (clean + 2 random training-style corruptions) |
| Val-S | Validation | 6,000 balanced | Clean validation, checkpoint, threshold |
| Val-S corrupted | 3,000-image balanced subset of Val-S | 4 families at severity 2 | Checkpoint selection |
| Test | Test | Full split | Clean metrics, operational FPR |
| Test-S | Test | 4,000 balanced (or largest balanced size available) | 19 corrupted conditions |

Save subset indices in `data/subsets.json`; every model uses identical images. Leakage check: with frozen CLS embeddings, find each test image's nearest Pool neighbour (cosine) and report AUC separately on the most-similar half and the rest.

**4.2 Model contract.** Input B x 3 x 224 x 224. DINOv3-Small: d = 384, 12 blocks, 4 register tokens, patch 16, so 1 + 4 + 196 tokens. Verify the token order (CLS, registers, patches) against the transformers source and assert it in a test. MAC = concat of CLS, each of the 4 register tokens separately, and the mean of the patch tokens: 6d = 2304. Four heads on the last four blocks' outputs, each normalized with the backbone's final LayerNorm, each `Linear(2304,384), ReLU, Dropout(0.2), Linear(384,1)`. Fake = class 1. Backbone frozen; LoRA on Q, K, V in blocks 6-11 only, rank 8, alpha 16, B initialised to zero; drop path 0.1; SDPA attention. Inference uses only the last block's head; strip auxiliary heads at export. Blocks 0-5 must build no autograd graph.

Loss: `L = L_final + 0.25 x sum(L_aux)`, `L_layer = BCEWithLogits + (1/16) x SupCon`. SupCon: temperature 0.1 (record as an implementation choice), L2-normalised fused features, self-pairs excluded, anchors without a same-class positive omitted, computed within a microbatch only, requires microbatch >= 3. Balanced pool, so `pos_weight = 1`.

Baseline F1: same backbone, adapters, data, budget and optimizer, with one head on the final-layer CLS token (`Linear(384,384), ReLU, Dropout(0.2), Linear(384,1)`) and BCE only.

**4.3 Tier 1 recipe.** AdamW; LoRA lr 2e-4, heads lr 1e-3, weight decay 0.01, 5% warmup then cosine, grad clip 1.0; effective batch 64 through accumulation; horizontal flip p = 0.5; bf16 autocast if the parity check passes, else fp16 with GradScaler, else FP32; TF32 on; DataLoader workers from the probe (try 4, 6, 8), persistent, `pin_memory`, `non_blocking`, prefetch 4, entry point under `if __name__ == '__main__':`. Four validation passes evenly spaced. Checkpoint = best mean validation ROC-AUC over clean + the 4 corrupted families at severity 2. After training, choose ONE threshold on clean Val-S real images at the smallest value with FPR <= 1%, write `frozen.json` (checkpoint hash, threshold, manifest hash, seed, config hash).

**4.4 Corruptions.** Applied to the full native image before the crop, in the fixed order blur, noise, resample, JPEG. Noise is added on the 0-255 scale and clipped. Resample = bicubic down then bicubic up.

| Use | Definition |
| --- | --- |
| Training sampler | 20% clean, 50% one operation, 30% a mixture of 2-4 operations; JPEG quality U\[10,90\], blur radius U\[0.3,2.5\], noise sigma U\[1,20\], downsample factor U\[0.2,0.9\] |
| Seen grid, 15 conditions | JPEG 70/40/15; blur radius 0.5/1/2; noise sigma 3/8/15; downsample 0.75/0.5/0.25; Mixed (blur, noise, resize, JPEG) at mild/medium/severe |
| Unseen, 4 conditions | WebP quality 30; horizontal motion blur with a 9-pixel box kernel; shot (Poisson) noise, peak 30; gamma 0.6 then contrast x 0.7 |

Materialize Val-S corrupted and Test-S (19 conditions) once as uint8 memory-mapped arrays `[N,224,224,3]`, with per-image seeds derived from (image hash, condition). Save a sha256 per array in `data/materialized/index.json`. Regenerating any 100-image sample must reproduce identical bytes. Expect about 13 GB on disk.

**4.5 Metrics and statistics.** Clean on full Test; the 19 corrupted conditions on Test-S. Report ROC-AUC, average precision, accuracy, precision, recall, F1, FPR, FNR, confusion matrix, Brier score, 10-bin ECE; clean-to-corrupted AUC gap, mean and worst corrupted AUC (seen and unseen reported separately); recall and FPR at the frozen threshold. Paired bootstrap, 1,000 resamples over test images, for candidate-minus-reference macro corrupted AUC. Tier 0: seeds 42, 43, 44, mean and std. Tier 1: seed 42 only (seed 43 optional), and say that its intervals cover test sampling, not training-seed variance.

**4.6 Calibration probe (phase 5).** Compare bf16, fp16 and FP32 fused features and logits on 256 validation images (accept a reduced precision only if max absolute logit difference < 0.05 and AUC difference < 0.001). Measure forward-only and forward+backward images per second at microbatch 32, 16, 8, 4 with peak VRAM from `torch.cuda.max_memory_allocated`; keep peak reserved memory under about 5 GB. Time the chosen setting for at least 3 minutes while sampling `nvidia-smi` (clocks, temperature, power) every 2 s to expose throttling. Measure CPU augmentation images per second at 4, 6, 8 workers (must exceed training throughput; stop adding workers when free RAM < 4 GB). Then `N_seen = 0.9 x 45 min x 60 x sustained images/s`, rounded down to a multiple of 256. Write `runs/probe/probe.json` and `configs/generated/fast.yaml`.

**4.7 Experiments.**

| ID | Model | Backbone | Notes |
| --- | --- | --- | --- |
| M0 | Frozen Small + best MAC head from H1-H6 | Frozen | Fallback deliverable; best head chosen on validation |
| H1-H6 | CLS final; MAC final; MAC + 4-layer supervision; + SupCon; + dropout 0; H4 on clean views only | Frozen | Batch 512, AdamW lr 1e-3, 3 seeds |
| E1 | Frozen Base + best head | Frozen | Same cached views |
| F2 | Small + LoRA (blocks 6-11) + MAC + 4-layer supervision + SupCon | LoRA | Primary; run first |
| F1 | Small + LoRA (blocks 6-11) + CLS head | LoRA | Baseline |
| O1-O3 | LoRA all 12 blocks at one third budget; F2 seed 43; small CNN baseline |  | Only if more than 45 minutes of the 4-hour compute cap remain |

### 5. Phases and gates

Work phase by phase. Do not start a phase until the previous gate passes. After each phase, update `PROGRESS.md` (what ran, wall-clock, key numbers, next step) and commit.

| Phase | Work | Gate |
| --- | --- | --- |
| P0 Environment | venv, packages, `doctor` | `doctor` exits 0 and prints GPU name, CUDA, torch and transformers versions, free VRAM/RAM/disk (>= 20 GB free), a tiny CUDA forward+backward, HF access, Small and Base downloaded, bf16 support; `pytest tests/test_env.py` green |
| P1 Data audit | manifest, hashes, dedup, subsets, audit plots | Counts consistent, zero hash overlap across splits, native-size histogram and sample grid saved and inspected, `pytest tests/test_data.py` green |
| P2 Corruptions | library, unit tests, gallery | Monotone severity (PSNR decreases with severity per family), sampler is label-free, `pytest tests/test_corruptions.py` green |
| P3 Materialize | Val-S and Test-S sets | `index.json` complete, determinism spot-check passes, disk use logged |
| P4 Model | backbone wrapper, LoRA, MAC, losses | `pytest tests/test_model.py tests/test_losses.py` green (section 6), one forward+backward on CUDA |
| P5 Probe | section 4.6 | `probe.json`, generated config, probe figures; stop and apply the fallback ladder if `N_seen` < 40,000 |
| P6 Tier 0 | extract features (Small, Base), H1-H6 x 3 seeds, M0, E1, leakage check | Complete results CSV, no NaN, figures written |
| P7 Tier 1 smoke | 8,000 samples through the full code path | Loss in the last quarter below the first quarter, no NaN or inf, peak VRAM under limit, checkpoint resume reproduces the next-step loss, validation runs, full-run time extrapolated and within 1.3 x target |
| P8 Tier 1 full | F2 then F1, in the background with a log file; poll the log; auto-resume after a crash (max 3 times) | Best checkpoint, `history.csv`, `frozen.json`, no NaN |
| P9 Final evaluation | M0, F1, F2 on all 20 conditions, bootstrap, latency and VRAM benchmark | 3 models x 20 conditions complete, predictions saved per condition, acceptance table computed |
| P10 Plots and report | section 7 and 8 | All figures pass the figure checks, report built from result files, `pytest -q` fully green, `run_all.ps1` verified |

Long commands: run them in the background with output to `logs/`, then poll; never block on a command longer than about 10 minutes without checking progress.

### 6. Testing requirements

Write these tests before or alongside the code, run them after every change, and re-run the full suite at P10. A failing test is a bug to fix, not a test to weaken.

| File | Must assert |
| --- | --- |
| `test_data.py` | split and class parsing (case-insensitive, ambiguity fails); no hash shared across splits; conflicting labels fail; subsets balanced and reproducible from seed; manifest hash stable |
| `test_corruptions.py` | each family changes pixels and keeps shape and dtype; severity ordering by PSNR; same (image, condition) gives identical bytes; sampler signature has no label argument; unseen families never appear in the training sampler |
| `test_model.py` | token order and count (201 tokens at 224); MAC vector length 2304; LoRA installed in exactly blocks 6-11 q/k/v (6 x 3 projections, 110,592 adapter parameters); at init, outputs equal the base model (max abs difference < 1e-5 in FP32); blocks 0-5 activations have no grad\_fn; after one backward, gradients exist only on LoRA and head parameters; head parameter count 3,542,020; export strips auxiliary heads |
| `test_losses.py` | SupCon finite with and without positives, excludes self-pairs, omits anchors without positives, rejects microbatch < 3; total loss finite |
| `test_metrics.py` | AUC, AP, Brier, ECE agree with scikit-learn or hand-computed values on synthetic data; threshold gives FPR <= 1% on the validation reals by construction; paired bootstrap returns an interval containing the true mean difference on synthetic data |
| `test_engine.py` | one training step lowers loss on a tiny overfit batch; checkpoint save and resume gives identical next-step loss; evaluation refuses to run without `frozen.json`; same seed reproduces validation AUC within 1e-3 |
| `test_plots.py` | every required figure file exists, is larger than 10 KB, has a CSV beside it with no NaN, and its pixel size is at least 1,400 x 900 |

Integration checks (script, not pytest): the whole pipeline on 200 images per class completes end to end in under 10 minutes with every phase exercised.

### 7. Plots (all required)

Use matplotlib (seaborn optional), `Agg` backend, one colour-blind-safe palette used everywhere, labelled axes with units, readable fonts, legends where more than one series, 200 dpi PNG, and the data behind each figure saved as CSV beside it. Titles state what is shown. If your tools can view images, open every figure and fix overlap, clipping and unreadable text; otherwise rely on `test_plots.py` and the HTML report.

| ID | Figure |
| --- | --- |
| 1 | Class and split counts, duplicates removed, native image-size histogram |
| 2 | Sample grid of real and fake images from the train split |
| 3 | Corruption gallery: one image under every seen condition and the 4 unseen families |
| 4 | Probe: images/s versus microbatch (forward and forward+backward), peak VRAM versus microbatch |
| 5 | Sustained run: images/s, GPU clock, temperature and power over time |
| 6 | Tier 1 training curves for F1 and F2: total and per-head loss, learning rate, gradient norm, validation AUC per evaluation (clean and each family) |
| 7 | Head ablations H1-H6: macro corrupted AUC, mean and std over 3 seeds |
| 8 | AUC versus severity for each of the 5 corruption types, clean point included, M0 / F1 / F2, bootstrap bands |
| 9 | Heatmap of AUC: models x all 20 conditions |
| 10 | Clean-to-corrupted gap, mean corrupted AUC and worst-condition AUC per model (seen and unseen separated) |
| 11 | ROC and precision-recall curves, clean and severe Mixed |
| 12 | Reliability diagrams with ECE, clean and severe Mixed |
| 13 | Confusion matrices at the frozen threshold, clean |
| 14 | Score histograms real versus fake with the threshold line, clean and severe Mixed |
| 15 | Paired bootstrap distribution of F2 minus F1 macro corrupted AUC with the 95% interval and zero line |
| 16 | Cost frontier: batch-1 latency and peak VRAM versus macro corrupted AUC for M0, E1, F1, F2 |
| 17 | Leakage check: nearest-neighbour similarity histogram and AUC on the most-similar half versus the rest |
| 18 | Wall-clock per stage, actual versus planned |

### 8. Report

Build `reports/REPORT.md` and `reports/REPORT.html` (figures embedded) with a script that reads only result files. Contents: objective and honest scope; environment and versions; data audit; method summary; results tables for every model and condition; all figures with a one-sentence reading each; the acceptance table; deviations; limitations; reproduction commands; manifest hash, config hashes, seeds, git commit.

Acceptance criteria (declared now, evaluated mechanically and reported PASS or FAIL with numbers):

| ID | Criterion |
| --- | --- |
| C0 | Compute stages P5-P9 within 4 hours wall-clock, per-stage timings logged |
| C1 | F2 minus F1 macro corrupted AUC (15 seen conditions): lower end of the paired 95% interval above 0 |
| C2 | F2 clean-to-macro-corrupted gap no larger than F1's; worst-condition AUC reported for both |
| C3 | F2 mean unseen-family AUC no worse than F1's by more than 0.01 |
| C4 | F2 clean AUC within 0.005 of F1; FPR on test reals at the frozen threshold reported |
| C5 | Only if Base latency was measured on this machine: Small batch-1 median latency at least 2x lower than Base; otherwise report absolute latency, no comparative claim |

If clean AUC is near saturation (above about 0.995), say so and base conclusions on corrupted and unseen conditions. Never describe Tier 0 (frozen) results as evidence about the fine-tuned models.

### 9. Error protocol (applies to every error, warning and failed test)

1. Capture the full traceback and command.
2. Append an entry to `logs/errors.md`: timestamp, phase, command, error, root cause, fix, how it was verified.
3. Fix the root cause. Add a regression test where the bug is testable.
4. Re-run the failing command, its phase tests, and the previous phase's gate.
5. After 5 failed attempts at the same error, change strategy (different approach, smaller reproduction, read the library source), and record it. If still blocked, write `BLOCKERS.md`, apply the nearest legal fallback from section 11, log a deviation, and continue with the remaining phases.
6. Treat NaN, inf, silent CPU execution, a GPU that is not used, throughput far below the probe, or a metric that looks too good (for example AUC of exactly 1.0) as errors and investigate before continuing.

**Known Windows and CUDA pitfalls to handle proactively:**

| Symptom | Fix |
| --- | --- |
| `RuntimeError` about starting a new process | Put the entry point under `if __name__ == '__main__':`; keep the dataset object picklable (paths only) |
| DataLoader hangs or exhausts RAM | Test with `num_workers=0`, then raise; cap workers by free RAM; use the augmentation bank fallback |
| CUDA out of memory | Lower microbatch, enable activation checkpointing on the six LoRA blocks, shrink eval batch; do not rely on `empty_cache` as a fix |
| HF 401 or 403 on DINOv3 | Gated model: login and license acceptance; otherwise the documented DINOv2-with-registers fallback |
| `DINOv3` class missing | Upgrade `transformers` to >= 4.56 and re-freeze |
| NaN loss in fp16 | Use bf16, or GradScaler and a lower lr; check the parity test |
| `UnicodeEncodeError` (cp1252) | `PYTHONUTF8=1`; write files with `encoding='utf-8'` |
| Slow image reads during audit | Real-time antivirus scanning; ask me to exclude the dataset folder |
| memmap file locked or path too long | Short paths, close handles, forward slashes in configs |
| matplotlib window or backend errors | `MPLBACKEND=Agg` |
| NumPy 2 incompatibilities in older packages | Pin compatible versions and re-freeze |
| GPU clocks drop after minutes | Thermal or power throttling: recompute `N_seen` from the sustained rate, not the initial burst |

### 10. Time keeping

Log wall-clock for every stage. Compute plan (P5-P9): probe 5-10 min; materialize 10-15 min; Tier 0 25-35 min; F2 about 50 min; F1 about 50 min; final evaluation 15-20 min; benchmark, bootstrap and plots 15 min. Hard cap 4 hours of compute. Debugging time does not count, but log it.

### 11. Fallback ladder (use in order, log each as a deviation)

1. Skip optional runs.
2. Reduce the Tier 1 target from 45 to 30 minutes for BOTH F1 and F2.
3. Lower training and evaluation resolution to 192 or 160 for both models (resize, not crop; re-materialize).
4. Shrink Test-S to 2,500 images.
5. Drop F1 and narrow criterion C1 to the Tier 0 CLS-versus-MAC ablation, stating that it is a frozen-feature statement.

Never shorten one model's budget without the other, never evaluate on test to choose between options, never claim more than the evidence allows.

### 12. Definition of done

All of the following are true, and you state each with evidence in your final message:

- Every phase gate passed; `pytest -q` is fully green; the integration check passed.
- `runs/` holds M0, E1, F1, F2 results; `frozen.json` precedes every test evaluation.
- All 18 figures and their CSVs exist and pass the figure checks; `REPORT.md` and `REPORT.html` are built from result files.
- The acceptance table (C0-C5) shows PASS or FAIL with numbers; failures are reported plainly, not explained away.
- `DEVIATIONS.md`, `DECISIONS.md`, `logs/errors.md` are complete; `BLOCKERS.md` is empty or explained.
- `run_all.ps1` reproduces the pipeline from a clean checkout, and README lists the commands.
- Final self-review done: no leakage across splits, label-free training corruption, identical settings for F1 and F2, no CPU fallback, no test-set tuning, every claim in the report within section 8's honest scope.

When done, reply with: what was built, the acceptance table, the three most important findings, every deviation, and anything you could not verify.
