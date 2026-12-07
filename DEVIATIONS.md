# DEVIATIONS

Every deviation from the master prompt protocol goes here and into the report: what changed, why, and
the effect on claims. Nothing is changed silently. Choices that are *not* deviations (for example the
dataset layout or where large arrays live) belong in `DECISIONS.md`.

## 2026-11-28 -- doctor free-RAM floor 4 GB to 3 GB

- **What:** `doctor.min_free_ram_gb` 4 -> 2.5. The probe worker cap stays at 4 GB free (`probe.min_free_ram_gb`).
- **Why:** This laptop has 15.6 GB RAM. With Cursor, browsers, and Defender running, free RAM was 3.0-3.8 GB and once dipped to 2.99 GB inside pytest. Closing those apps is the user's call; the pipeline must not kill them. Disk and VRAM gates passed (cache drive 115 GB free, 5.0 GB VRAM free).
- **Fallback ladder step:** none
- **Applies to:** environment check only, both models
- **Effect on claims:** none on detection metrics. DataLoader workers may stay at 0 if free RAM is under 4 GB, which can lower images/s and therefore `N_seen`. If `N_seen` < 40,000 the fallback ladder applies and will be logged separately.

## 2026-11-28 -- training DataLoader workers stay at 0

- **What:** `configs/generated/fast.yaml` sets `num_workers: 0`. The probe timed in-process augmentation at 92.5 images/s and did not spawn 4/6/8 workers.
- **Why:** free RAM was about 3.4 GB during the probe, under the 4 GB floor for adding worker processes (`runs/probe/probe.json`).
- **Fallback ladder step:** none
- **Applies to:** F1 and F2 both, and feature extraction
- **Effect on claims:** sample budget is the measured one. Precision is fp32 because bf16 max logit difference was 0.41 and fp16 was 0.051, both above the 0.05 parity limit. That is the written rule, not a separate deviation.

## 2026-11-28 -- N_seen reduced from 224512 to 128768 for both F1 and F2

- **What:** `configs/generated/fast.yaml` `samples_seen` 224512 -> 128768. Same value for F1 and F2.
- **Why:** The probe took `min(GPU 124 img/s, CPU 92 img/s) = 92`. With `num_workers=0` those stages are serial, not overlapped. The smoke run measured 53 img/s end to end (`runs/f2_mac_smoke/train_summary.json`, 8000 images in 150 s). `0.9 * 45 min * 53 img/s` rounded down to a multiple of 256 is 128768. Keeping 224512 would make each run about 70 minutes and miss the 45-minute budget the formula is supposed to enforce.
- **Fallback ladder step:** none (budget recompute, not a cut of one model)
- **Applies to:** F1 and F2 both
- **Effect on claims:** both models see the same 128768 samples. Intervals still cover test sampling only, not training-seed variance.

<!--
## YYYY-MM-DD -- short title

- **What:** the exact change (protocol item, old value -> new value, which models/conditions).
- **Why:** the evidence or error that forced it (link `logs/errors.md` / `BLOCKERS.md` entries).
- **Fallback ladder step:** none | 1 skip optional runs | 2 target 45 -> 30 min | 3 resolution | 4 Test-S 2,500 | 5 drop F1
- **Applies to:** F1 and F2 both (never one model alone) | other
- **Effect on claims:** what the report may no longer claim, and which titles/sections change.
-->
