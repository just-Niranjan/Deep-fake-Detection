# DINO-MAC Lite (Fast): revised project architecture

Revision of ARCHITECTURE.md for a single dataset (Hugging Face `Hemg/deepfake-and-real-images`, local copy `Dataset/`) and a compute budget of a few hours on an RTX 3050 6GB (75 W) laptop GPU running CUDA. All time figures are planning targets, to be replaced by measurements from the calibration probe in section 10. Nothing in this revision has been run yet. Target machine: Windows 11, Intel i7-13700H (6 performance and 8 efficiency cores), 16 GB DDR4 RAM and the GPU above; section 10 lists the Windows-specific settings.

**Dataset path update:** the former `Dataset/D2` folder was removed and all of its contents (Train / Validation / Test, each with Real / Fake) were copied directly into `Dataset/`. Use `Dataset/` as the data root everywhere; every earlier mention of D2 in this plan means that folder.

## 1. What changed and why

Two constraints broke the original plan. First, only one dataset is usable, so every cross-dataset experiment is gone. Second, the original protocol (eight epochs over the full Train split, per-epoch validation with on-the-fly corruption, seven cumulative ablations, Base and Large backbones, three seeds, a 16-condition test grid) needs far more backbone passes than a few hours allow.

The revision follows four principles:

1. Spend backbone passes only where they buy information.
2. Compute once, reuse everywhere: cached corrupted evaluation sets and cached frozen features.
3. Always have a deliverable: a frozen-feature model exists before any fine-tuning starts.
4. Shrink the claims to what one dataset can support.

| Cost driver in the original plan | Fix in this revision | Expected effect |
| --- | --- | --- |
| 8 epochs over the full Train split | Fixed samples-seen budget sized from a measured throughput probe, drawn from a balanced pool | Largest saving. Training time becomes a chosen number instead of a consequence |
| Backward pass through all 12 blocks | LoRA only in the last 6 blocks; the frozen front runs without an autograd graph | Roughly halves backward cost and activation memory |
| Microbatch 4, accumulation 8, workers 0 | Largest microbatch that passes the probe; DataLoader workers 4 or more | Better device utilization; CPU augmentation stops being the bottleneck |
| FP32 on MPS | fp16 or bf16 autocast on CUDA tensor cores if a parity check passes | Faster steps and lower memory (to be verified) |
| Corrupted validation generated on the fly every epoch | Corrupted validation and test sets materialized once and reused by every model | Evaluation becomes a pure forward pass |
| Seven cumulative fine-tuned ablations | Head-level ablations on cached frozen features; two fine-tuned models | Minutes instead of days |
| Base and Large fine-tuned | Base (optionally Large) used frozen only | Keeps a size-versus-robustness view without fine-tuning cost |
| Three seeds everywhere | Three seeds for the cached-feature stage; one for fine-tuning (second optional) | Honest about which variance is actually measured |

## 2. Revised objective and claims

**Objective:** test whether DINOv3-Small + LoRA + MAC retains degradation robustness on one public dataset under a few-hour compute budget, compared with a CLS-head baseline and a frozen-feature model of the same backbone.

| This study can support | This study cannot support |
| --- | --- |
| In-distribution detection quality on the HF Hemg test split | Cross-dataset generalization |
| Robustness to the synthetic corruptions in section 8, including four families never seen in training | Superiority over DINOv3-Base or Large (not fine-tuned here) |
| Wall-clock, memory and batch-1 latency of the Small model | Comparison with the paper or challenge result |
| Whether MAC fusion helps over a CLS head at equal budget | Claims about real-world re-encoded media beyond the synthetic corruptions |

As before, this is a methodology-based adaptation, not a reproduction of the paper.

## 3. System overview

```
HF Hemg dataset (Dataset/: Train / Validation / Test x Real / Fake)
  |
  v
Validate labels -> decoded-pixel hashes -> dedup (test > val > train)
  |
  v
Frozen manifest + fixed subsets: Pool, Feature subset, Val-S, Test, Test-S
  |
  +--> Materialize ONCE: corrupted Val-S and Test-S (uint8 arrays, per-image seeds)
  |
  +--> TIER 0 (minutes): frozen DINOv3-Small -> cached 4-layer token features
  |       -> MAC heads on the cache -> head ablations (3 seeds) -> fallback model M0
  |
  +--> TIER 1 (about 45 min per run): Small + LoRA (last 6 blocks) + 4 MAC heads
          on-the-fly label-independent corruption (CPU workers), 224 crop, bf16
          -> validate on cached Val-S -> freeze checkpoint + threshold
  |
  v
Final evaluation on cached Test sets: clean + 15 seen + 4 unseen corruptions
  -> paired bootstrap -> latency and memory benchmark -> report
```

Tier 0 answers 'what can fixed features and a MAC head do?' in minutes. Tier 1 answers 'what does LoRA add on top?' in one or two controlled fine-tuning runs. Tier 0 also guarantees a complete, evaluated model even if fine-tuning has to be cut short.

## 4. Data protocol (single dataset)

Use the dataset's own Train / Validation / Test folders. Do not re-split. Validate labels and split names exactly as in the original manifest builder, hash decoded RGB pixels, and remove duplicates with priority test > validation > train. Report every exclusion. Conflicting labels fail the build.

| Set | Source split | Default size | Use |
| --- | --- | --- | --- |
| Pool | Train | 40,000 balanced (20k real / 20k fake), seed 42 | Tier 1 training draws; augmentation is re-sampled on every pass |
| Feature subset | Subset of Pool | 20,000 balanced | Tier 0 feature cache (3 views per image) |
| Val-S | Validation | 6,000 balanced | Clean validation, checkpoint selection, threshold |
| Val-S corrupted | 3,000-image balanced subset of Val-S | 4 families at severity 2 (12,000 cached images) | Checkpoint selection under degradation |
| Test | Test | Full split | Clean metrics and operational FPR |
| Test-S | Test | 4,000 balanced (2k/2k), or the largest balanced size available | All 19 corrupted conditions |

Subset indices are saved in the manifest so every model sees identical images. Balanced subsets keep PR-AUC and F1 interpretable; clean results on the full Test split are reported separately to show the natural class prior.

**Input geometry.** Assumption to verify in the audit: images are uniformly about 256 x 256. If so, training uses a random 224 crop and evaluation a center 224 crop. A crop keeps native pixel statistics (no interpolation) and costs 196 patch tokens instead of 256. If the audit shows a different size distribution, resize the short side to 224 and then crop, and say so in the report.

**Leakage checks that remain possible.** Hash dedup does not catch near-duplicates or identity overlap, and this dataset exposes no identity or video group IDs. As a partial control, use the frozen CLS embeddings already cached in Tier 0: for each test image, find the nearest Pool neighbour by cosine similarity and report AUC separately for the 'novel' and 'near-duplicate-like' halves. This lower-bounds leakage risk; it does not rule it out.

## 5. Model contract: what stays, what changes

An input batch is B x 3 x 224 x 224. DINOv3-Small (d = 384, 12 blocks, 4 register tokens) returns B x (1 + 4 + 196) x 384. MAC concatenates CLS, each of the four register tokens separately, and the mean of patch tokens, giving B x 2304. Register pooling stays out, as in the original design. Fake is class 1.

| Component | Original ARCHITECTURE.md | Fast revision | Reason |
| --- | --- | --- | --- |
| Backbone | Small primary; Base and Large fine-tuned | Small fine-tuned; Base (optionally Large) frozen only | Cost |
| LoRA | Q/K/V in every attention layer, rank 8, alpha 16 | Q/K/V in blocks 6-11 only, rank 8, alpha 16 (about 110k parameters) | Frozen front needs no backward; adapters still cover every supervised layer |
| MAC heads | 4 heads, 6d -> d -> 1 | Same (about 3.5M parameters in total) | Negligible cost next to the backbone |
| Supervision | Last four layers, final head at inference | Same | Same |
| Loss | L\_final + 0.25 sum(L\_aux); BCE + (1/16) SupCon | Same | Same |
| Resolution | Dynamic H/W 224-320 | Fixed 224 crop | Dynamic resolution is a cost multiplier with no budget left to ablate it |
| Precision | FP32 on MPS | fp16 or bf16 autocast on CUDA if parity check passes | Speed and memory |
| Batch | Microbatch 4, accumulation 8 | Probe-selected microbatch (target 16-32 on 6 GB of VRAM), effective batch 64 through accumulation | Utilization; SupCon gets a real positive/negative pool |
| Training length | 8 epochs, full Train | Fixed samples-seen budget | Time becomes a design choice |
| Validation | Every epoch, on-the-fly corruption | 4 passes on cached sets | Evaluation cost |

Because frozen blocks 0-5 have no trainable parameters and receive inputs that do not require gradients, autograd builds no graph for them. No custom forward pass is needed; just install adapters only from the chosen start block and verify the install (and parity with the original forward at initialization) in a unit check.

## 6. Tier 1 training recipe

| Item | Setting |
| --- | --- |
| Augmentation | Random 224 crop, horizontal flip p = 0.5, label-independent corruption (section 8) |
| Backbone | DINOv3-Small frozen, SDPA attention if the backend supports it, drop path 0.1 |
| LoRA | Q/K/V, blocks 6-11, rank 8, alpha 16, no LoRA dropout |
| MAC head | Linear(2304, 384), ReLU, Dropout 0.2, Linear(384, 1); features normalized with the backbone's final LayerNorm |
| Loss | L\_final + 0.25 x sum(L\_aux); each L\_layer = BCE + (1/16) SupCon on normalized fused features; balanced pool so pos\_weight = 1 |
| Optimizer | AdamW; LoRA lr 2e-4; heads lr 1e-3; weight decay 0.01; 5% linear warmup then cosine; gradient clip 1.0 |
| Batch | Microbatch from the probe (expect 16-32 on 6 GB), effective batch 64 through accumulation |
| Budget | N\_seen from the probe (default target 45 minutes); 4 validation passes evenly spaced |
| Precision | bf16 autocast if the parity check passes (Ampere supports it and needs no loss scaling); otherwise fp16 autocast with GradScaler; otherwise FP32 |
| Backend safety | Device fixed to cuda and the run fails if it is unavailable; enable TF32 matmul; keep the charger plugged in with a high-performance power mode; log GPU clocks and temperature |
| DataLoader | Workers set by the probe (try 4, 6 and 8 on the 13700H; Windows spawns each worker as a new process, so keep the entry point under a main guard), persistent workers, pin\_memory, non\_blocking transfers, prefetch 4, uint8 tensors. Fallback if workers misbehave on Windows or exhaust RAM: an augmentation bank with 3 pre-corrupted variants per pool image, sampled at random |
| Checkpoint | Best mean validation ROC-AUC over clean plus 4 corrupted families at severity 2; threshold fixed from that checkpoint |

The CLS baseline (F1) uses the same backbone, adapters, data, augmentation, budget and optimizer settings, with one head on the final-layer CLS token (Linear(384, 384), ReLU, Dropout 0.2, Linear(384, 1)) and BCE only.

## 7. Tier 0: cached frozen-feature stage

Extract features once from the frozen backbone, apply the final LayerNorm, and store the fused 6d vector for each of the last four layers in fp16: 4 x 2304 x 2 bytes, about 18 KB per view.

| Cached views | Count | Size (approx.) |
| --- | --- | --- |
| Feature subset: clean, plus two random training-style corruptions per image | 20,000 x 3 = 60,000 | 1.1 GB |
| Val-S clean and 4 corrupted families | 6,000 + 12,000 | 0.3 GB |
| Test clean and corrupted conditions (at final evaluation) | about 90,000 | 1.7 GB |
|  |  |  |

Heads train on the in-memory cache with batch 512 and AdamW (lr 1e-3), which takes seconds to minutes per run, so every head ablation runs with seeds 42, 43 and 44. The train and validation cache (about 1.4 GB) fits easily in 16 GB of RAM; load test features from disk at final evaluation only.

| ID | Head ablation (frozen features) | Question answered |
| --- | --- | --- |
| H1 | CLS of the final layer, BCE | Floor |
| H2 | MAC on the final layer | Does token fusion help? |
| H3 | H2 + four-layer supervision | Do auxiliary heads help? |
| H4 | H3 + SupCon | Does the contrastive term help? |
| H5 | H4 with head dropout 0 | Does dropout matter? |
| H6 | H4 trained on clean views only | Head-level contribution of corrupted training views |

These ablations answer whether a head design extracts more robust information from fixed features. They do not predict the gain from LoRA, and the report must say so. M0 is the best configuration chosen on validation, and it is the fallback deliverable.

**Size view (E1).** Repeat the cache and the best head on frozen DINOv3-Base over the same views (about 4x the extraction cost of Small). Large is optional and only on a reduced subset. Frozen fp16 inference for Base fits comfortably in 6 GB, and Large should fit at small batch sizes (to be confirmed by the probe). This gives a frozen-feature robustness-versus-latency view and nothing more.

## 8. Corruption protocol

**Training distribution (label-independent).** Per sample: 20% clean; 50% one operation; 30% a mixture of 2-4 operations. Operations are applied in the fixed order blur, noise, resample, JPEG, with parameters drawn uniformly from continuous ranges that cover the test severities:

| Operation | Training range |
| --- | --- |
| JPEG quality | 10-90 |
| Gaussian blur radius (Pillow pixels) | 0.3-2.5 |
| Gaussian noise sigma (0-255 scale) | 1-20 |
| Downsample factor, then restore | 0.2-0.9 |

Corruption is applied to the full native image before the crop.

**Seen-family test grid (15 conditions).** Unchanged from the original: JPEG 70/40/15, blur 0.5/1/2, noise 3/8/15, downsample 0.75/0.5/0.25, and Mixed (blur, noise, resize, JPEG) at mild, medium and severe. Because the severities lie inside the training ranges, this grid measures robustness to seen families only.

**Unseen-family test (4 conditions).** These never appear in training and partly replace the lost cross-dataset test:

| Family | Proposed setting |
| --- | --- |
| WebP re-encoding | quality 30 |
| Horizontal motion blur | 9-pixel box kernel |
| Shot (Poisson) noise | peak 30 |
| Color shift | gamma 0.6, then contrast x 0.7 |

These settings are proposals; fix them before looking at any test result.

All evaluation conditions are materialized once as uint8 arrays with per-image seeds and content hashes, then reused by every model.

## 9. Validation, threshold, metrics, statistics

- **Checkpoint:** best mean validation ROC-AUC over clean and the four corrupted families at severity 2 (cached sets).
- **Threshold:** one operating point chosen on clean Val-S real images at empirical FPR <= 1% (about 30 allowed false positives among 3,000 reals, so coarse), frozen for every condition. Never tune on test labels.
- **Metrics:** ROC-AUC, average precision, accuracy, precision, recall, F1, FPR/FNR, confusion matrix, Brier score, ten-bin ECE; clean-to-corrupted AUC gap, mean corrupted AUC, worst corrupted AUC; recall and FPR at the frozen threshold. The test-ROC TPR at 1% FPR is descriptive only. If clean AUC is near saturation (above about 0.995), concentrate the interpretation on corrupted and unseen conditions and on worst-case behaviour.
- **Statistics:** paired bootstrap (1,000 resamples) of candidate-minus-reference macro corrupted AUC on identical test images. Exact-image hashes are the resampling unit, which can understate uncertainty. Tier 0 reports mean and standard deviation over three seeds. Tier 1 bootstrap intervals cover test sampling only, not training-seed variance, and the report must say so.

## 10. Time budget and calibration probe

Run a 5-10 minute probe before choosing any budget:

1. **Parity:** bf16 and fp16 versus FP32 logits on 256 validation images; accept a reduced precision only if the maximum absolute logit difference and the AUC difference are both small (proposed: below 0.05 and below 0.001).
2. **Throughput:** forward-only and forward+backward images per second at microbatch 32, 16, 8 and 4, recording peak VRAM with torch.cuda.max\_memory\_allocated. Keep about 1 GB of the 6 GB free for the desktop and allocator overhead, and pick the largest microbatch that fits and is within about 10% of the best throughput. If microbatch 8 does not fit, enable activation checkpointing on the six LoRA blocks. Time the chosen setting for at least 3 minutes: a 75 W laptop GPU can throttle, and a short burst overstates sustained throughput.
3. **CPU augmentation:** images per second with 2, 4 and 6 workers; it must exceed the training throughput.
4. **Budget:** N\_seen = 0.9 x target minutes x 60 x measured training images per second, rounded to a multiple of the effective batch size times 4.

Worked example with hypothetical numbers: if the probe gives 60 images/s for training, a 45-minute target gives N\_seen of about 145,800, rounded to 144,000 samples (2,250 steps at batch 64). If it gives 250 images/s for inference, four validation passes over 18,000 images cost about 5 minutes in total.

| Stage | Planning target |
| --- | --- |
| 0. Environment check, manifest, hash audit | 15-20 min |
| 1. Calibration probe and parity check | 5-10 min |
| 2. Materialize Val-S and Test-S corrupted sets | 10-15 min |
| 3. Tier 0: extraction, head ablations, E1 | 25-35 min |
| 4. Tier 1: F2 (primary) | about 50 min |
| 5. Tier 1: F1 (CLS baseline) | about 50 min |
| 6. Final evaluation of M0, F1, F2 (about 90,000 forwards each) | 15-20 min |
| 7. Benchmark, bootstrap, report | 15 min |
| **Total** | **about 3.0-3.7 hours** |

If the probe shows lower throughput, change the target minutes, not the protocol.

**Settings for this machine (Windows 11, i7-13700H, 16 GB RAM, RTX 3050 6GB)**

| Topic | Setting |
| --- | --- |
| Workers | The 13700H has 6 performance and 8 efficiency cores. Probe 4, 6 and 8 workers. Each worker is a separate Python process with its own memory (roughly 0.5-1 GB with PyTorch imported), so stop adding workers when free RAM falls below about 4 GB |
| Windows process start | Workers are spawned, not forked: keep training code under `if __name__ == '__main__':` and keep the dataset object small and picklable (a manifest of paths, not decoded images) |
| RAM budget | Windows and background apps take several GB of the 16 GB. Close browsers and other GPU applications during runs, and avoid holding decoded images in RAM |
| Disk | Materialized evaluation sets need about 13 GB (12,000 Val-S images plus 76,000 Test-S images at 224 x 224 x 3 bytes each), plus about 3 GB of features. Keep them on the internal SSD and read them as memory-mapped arrays |
| Antivirus | Real-time scanning can slow reading 190,000 small image files during the hash audit; exclude the dataset folder if your policy allows it |
| Compilation | Skip `torch.compile`: Triton has no official native-Windows support. Use SDPA attention instead |
| Environment | A CUDA build of PyTorch. The `doctor` check must print the 3050 and a CUDA version before anything else runs. Freeze package versions after the first successful run |
| Power and cooling | Charger plugged in, Windows power mode set to best performance, laptop on a hard surface with airflow; log GPU temperature and clocks during the 3-minute sustained test |

## 11. Experiment matrix

| ID | Model | Backbone state | Budget | Purpose | Required |
| --- | --- | --- | --- | --- | --- |
| M0 | Frozen Small + best MAC head | Frozen | Tier 0 cache | Fallback and floor | Yes |
| H1-H6 | Head ablations | Frozen | Tier 0 cache, 3 seeds | Section 7 questions | Yes |
| E1 | Frozen Base + best head | Frozen | Same views | Size view | Yes (Large optional) |
| F1 | Small + LoRA + CLS head | LoRA, blocks 6-11 | Fast | Baseline | Yes |
| F2 | Small + LoRA + MAC, four-layer supervision, SupCon | LoRA, blocks 6-11 | Fast | Primary model | Yes |
| O1 | F2 with LoRA in all 12 blocks vs blocks 6-11 | LoRA | One third of Fast | Scope control | Optional |
| O2 | F2 with seed 43 | LoRA | Fast | Training-seed variance | Optional |
| O3 | EfficientNet-B0 or ResNet-18 baseline | Fine-tuned | Same samples seen | Is DINOv3 worth it? | Optional |

Run F2 before F1 so the primary model exists early.

## 12. Acceptance criteria

Declare these before looking at test results. Margins are proposals, to be confirmed with evaluators.

| ID | Criterion |
| --- | --- |
| C0 | Complete pipeline within the declared wall-clock budget (default 4 hours), with per-stage timings logged |
| C1 | F2 minus F1 macro corrupted AUC over the 15 seen conditions: lower end of the paired 95% bootstrap interval above 0 |
| C2 | F2 clean-to-macro-corrupted AUC gap no larger than F1's; worst-condition AUC reported for both |
| C3 | F2 mean unseen-family AUC no worse than F1's by more than 0.01 |
| C4 | Guardrail: F2 clean AUC within 0.005 of F1; FPR on test reals at the frozen threshold reported |
| C5 | Only if Base latency is measured on the same hardware: Small batch-1 median forward latency at least 2x lower than Base. Otherwise report absolute latency without a comparative claim |

The original noninferiority claim against the Large reference is dropped, because Large is not fine-tuned in this plan. Report per-condition failures even if the macro criteria pass.

## 13. Run order and fallbacks

**Order:** environment check, manifest and audit, probe, materialize evaluation sets, Tier 0 (M0, H1-H6, E1), F2, F1, final evaluation, benchmark, bootstrap, report. Optional runs follow in the order O2, O1, O3.

**If time runs out, cut in this order:**

1. Skip optional runs.
2. Reduce the Tier 1 target from 45 to 30 minutes for both F1 and F2 (keep them equal).
3. Lower the training and evaluation resolution to 192 or 160 for both models, and say so.
4. Shrink Test-S to 2,500 images.
5. Drop F1 and rely on the Tier 0 CLS-versus-MAC ablation; narrow claim C1 to a frozen-feature statement.

Never shorten one model's budget without the other, and never tune on test.

Latency benchmark: batch 1, 50 warmup and 200 timed forward passes using CUDA events and torch.cuda.synchronize, in FP32 and the chosen AMP precision, final layer and final head only (auxiliary heads removed at export). It excludes decoding, preprocessing and transfer. Record peak VRAM with torch.cuda.max\_memory\_allocated and confirm it with nvidia-smi.

## 14. Known limitations

- One dataset, in-distribution test; the uploader's split policy and the source of the fakes are not verified. Inspect samples and metadata locally before describing the fakes.
- No identity or video groups; near-duplicate leakage is only partly controlled.
- Corruptions are synthetic. The unseen families reduce, but do not remove, the risk of overfitting to the training corruption recipe.
- Fine-tuning variance is measured only if O2 runs.
- The mixed-precision speedup, VRAM use, sustained clocks under the 75 W limit, and all time targets are unmeasured until the probe runs.
- Cropping to 224 discards a 16-pixel border; resizing instead would change the pixel statistics. Whichever is used must be identical across all models.
- Frozen-feature results (Tier 0, E1) do not transfer automatically to fine-tuned models.

## 15. Implementation changes needed

| Module | Change |
| --- | --- |
| `dinomac/data.py` | Balanced subset selection with saved indices; crop pipeline; unseen-family corruptions; materialization of corrupted evaluation sets with hashes; augmentation bank fallback |
| `dinomac/model.py` | `lora_start_block` option (default 6) and an install check; CLS-head variant for F1 |
| `dinomac/engine.py` | Samples-seen budget and four evenly spaced validation passes; CUDA AMP (bf16, or fp16 with GradScaler) with parity check; probe command that logs VRAM and GPU clocks |
| `dinomac/features.py` (new) | Feature caching, head-only trainer, nearest-neighbour leakage report |
| `dinomac/metrics.py` | Unchanged except for the added unseen-family reporting |
| `configs/` | Profiles: smoke, fast (default), full; Tier 0 head-ablation configs H1-H6 |
| Notebook | One cell per stage in section 10, each logging wall-clock time |
