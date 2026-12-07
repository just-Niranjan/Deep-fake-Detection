# DINO-MAC Lite (Fast)

Does **DINOv3-Small + LoRA + MAC** (a head that fuses the CLS token, the four register tokens and the mean
patch token) keep its robustness to image degradations at low compute? One public dataset, a CLS-head
baseline (F1) versus the MAC model (F2), and frozen-feature reference models (M0, E1).

Scope, stated plainly: this is **not** a paper reproduction, makes **no cross-dataset claim**, and makes
**no claim against any challenge result**. Every number in the report is read from files under `runs/`
that were written by code.

## Requirements

- Windows 11, PowerShell, Python 3.10-3.12, an NVIDIA GPU with CUDA (developed on an RTX 3050 laptop, 6 GB).
- No CPU fallback exists: without CUDA the `doctor` gate fails by design.
- DINOv3 weights are gated: run `huggingface-cli login` (or `hf auth login`) and accept the licence on
  the [Small](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) and
  [Base](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) model pages.
- Dataset at `Dataset/{Train,Validation,Test}/{Real,Fake}` (names are parsed case-insensitively and discovered automatically, see `DECISIONS.md`; `Dataset/` is never modified).
- Large arrays go to `%DINOMAC_CACHE%` (default `C:/MSA2_cache`; about 13 GB for the materialized sets).
  `D:` alone is too small.

## Reproduce everything

```powershell
.\run_all.ps1                 # venv, torch (CUDA), requirements, every phase with its gate, git commit per phase
.\run_all.ps1 -List           # step names
.\run_all.ps1 -From probe     # resume
```

`run_all.ps1` sets `PYTHONUTF8=1` and `MPLBACKEND=Agg`, runs each phase's gate (a pytest selection or a
built-in check), and stops at the first failure.

## Manual commands

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match `nvidia-smi`
pip install -r requirements.txt
$env:PYTHONUTF8 = "1" ; $env:MPLBACKEND = "Agg" ; $env:DINOMAC_CACHE = "C:/MSA2_cache"

python -m dinomac doctor                         # P0  GPU, CUDA, versions, VRAM/RAM/disk, fwd+bwd, HF, models, bf16
pytest tests/test_env.py

python -m dinomac audit --figures                # P1  manifest, hashes, dedup, subsets, figures 1-2
pytest tests/test_data.py
pytest tests/test_corruptions.py                 # P2
python -m dinomac materialize --figures          # P3  Val-S corrupted + Test-S (19 conditions), figure 3
pytest tests/test_model.py tests/test_losses.py  # P4
python -m dinomac probe --figures                # P5  precision parity, throughput, N_seen, figures 4-5
python -m dinomac extract                        # P6  frozen features (Small, Base)
python -m dinomac tier0 --figures                #     H1-H6 x 3 seeds, M0, E1, leakage check
python -m dinomac train --exp f2_mac --smoke     # P7  8,000 samples through the full code path
python -m dinomac train --exp f2_mac --supervise --figures   # P8  F2, auto-resume after crashes
python -m dinomac train --exp f1_cls --supervise --figures   #     F1 (same budget and optimizer)
python -m dinomac evaluate --figures             # P9  refuses unless runs/<exp>/frozen.json exists
python -m dinomac benchmark --figures            #     batch-1 latency, peak VRAM
python -m dinomac report                         # P10 18 figures, reports/REPORT.md and REPORT.html
pytest -q

python -m dinomac all                            # every stage above in order, stops at the first failure
```

Every command accepts `--config PATH` and repeated `--set KEY=VALUE` overrides
(for example `--set data.pool_size=400`). Exit codes: 0 ok, 1 failed, 2 refused (e.g. missing
`frozen.json`), 3 contract not implemented yet.

## Layout

```
dinomac/    data corruptions model lora losses config doctor cli  (+ engine features metrics stats probe plots report)
configs/    base.yaml  tier0/h1..h6  tier1/{f1_cls,f2_mac}.yaml  generated/fast.yaml (written by `probe`)
tests/      test_env test_data test_corruptions test_model test_losses test_metrics test_engine test_plots test_cli
data/       manifest.csv manifest_dedup.csv audit.json subsets.json materialized/index.json
runs/       probe/  tier0/{m0,e1,h*}/  f1_cls/  f2_mac/  eval/      (one folder per experiment, immutable)
figures/    fig01..fig18 (PNG, 200 dpi) and the CSV behind each
reports/    REPORT.md REPORT.html
logs/       errors.md  <phase>_<timestamp>.log  stage_times.jsonl  doctor.json
PROGRESS.md DEVIATIONS.md DECISIONS.md BLOCKERS.md run_all.ps1
```

## Rules the code enforces

- Test labels never guide a choice; `evaluate` refuses to run without `runs/<exp>/frozen.json`
  (checkpoint hash, threshold, manifest hash, seed, config hash).
- F1 and F2 differ only in head and loss: `configs/tier1/*.yaml` inherit data, budget, optimizer, seeds and
  corruption stream from `configs/base.yaml` (`tests/test_cli.py` checks this).
- The training corruption sampler takes no label argument (`tests/test_corruptions.py` checks the signature).
- No `peft`, no `torch.compile`, no bare `except`, no warning suppression (`tests/test_env.py` scans the source).
- Deviations: `DEVIATIONS.md`. Errors: `logs/errors.md`. Decisions: `DECISIONS.md`. Blockers: `BLOCKERS.md`.

## Detector

A local page for scoring one image, a batch of any size, and the saved results. It loads the frozen F1 and F2 checkpoints, binds to `127.0.0.1`, and does not retrain.

Double-click `DinoMacDetector.exe` in this folder. It loads the models, opens the browser, and stops the server when you press Enter in its window. The same start from a terminal:

```powershell
.\run_ui.ps1
```

`run_ui.ps1` builds `ui\dist` if it is missing, starts the server, and opens the browser when `/api/health` answers. The same server from a terminal:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m app.main --port 8000
```

F1 is the default model. F2 is the MAC head. Scores are uncalibrated estimates. Details, measured latency, and the Lighthouse numbers are in `UI_REPORT.md`.
