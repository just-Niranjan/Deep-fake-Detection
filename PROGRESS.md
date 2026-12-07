# PROGRESS

Updated after every phase: what ran, wall-clock, key numbers, next step. Numbers here are copied from
files written by code (`runs/`, `data/`, `logs/`), never typed in from memory. Stage timings are in
`logs/stage_times.jsonl` (written by every `python -m dinomac <stage>`).

## Phase status

| Phase | Work | Gate | Status | Wall-clock | Notes |
| --- | --- | --- | --- | --- | --- |
| P0 Environment | venv, packages, `doctor` | `doctor` exit 0, `pytest tests/test_env.py` green | passed | ~10 s doctor | RTX 3050, torch 2.6.0+cu124, transformers 5.24.1, Small and Base load, bf16 ok. RAM floor logged in DEVIATIONS.md. `requirements.lock` written. |
| P1 Data audit | manifest, hashes, dedup, subsets, audit plots | `pytest tests/test_data.py` green, size histogram + sample grid saved | passed | 5.9 min hash | 190335 images, kept 173200, 17135 duplicates removed, cross-split overlap 0, all native-size crop. Subsets 40000/20000/6000/3000/4000. fig01 and fig02 written. |
| P2 Corruptions | library, tests, gallery | PSNR monotone, sampler label-free, `pytest tests/test_corruptions.py` green | tests passed | - | gallery figure is written by materialize `--figures` |
| P3 Materialize | Val-S corrupted, Test-S | `index.json` complete, determinism spot-check | passed | 3.8 min | 23 arrays, 12.34 GiB, determinism spot-check passed |
| P4 Model | backbone, LoRA, MAC, losses | model and loss tests | passed | - | `pytest` model/loss/engine green |
| P5 Probe | section 4.6 | `probe.json`, `fast.yaml` | passed | 4.6 min | fp32, microbatch 32, workers 0, N_seen later set to 128768 |
| P6 Tier 0 | H1-H6, M0, E1 | results CSV | passed | 15.0 min | H2 best on validation; E1 frozen |
| P7 Smoke | 8000 samples | loss falls, frozen.json | passed | ~7 min | `runs/f2_mac_smoke`, val AUC 0.866 to 0.882 |
| P8 Tier 1 | F2 then F1 | frozen.json | passed | 56.9 + 40.2 min | both 128768 samples, seed 42 |
| P9 Eval | M0 E1 F1 F2 | metrics | passed | F1/F2 ~13 min, M0/E1 21 s | see `runs/eval/*/metrics.json` |
| P10 Report | 18 figures, REPORT | figure tests | passed | - | `reports/REPORT.md`. Full `pytest -q`: 257 passed, 1 failed (live free RAM under 2.5 GB) |

## Scaffolding delivered (this session)

- `dinomac/cli.py`, `dinomac/__main__.py`, `dinomac/doctor.py`, `dinomac/config.py` (CLI, phase-0 gate, YAML configs).
- `configs/base.yaml`, `configs/tier1/{f1_cls,f2_mac}.yaml`, `configs/tier0/h1..h6`.
- `tests/`: `test_env`, `test_data`, `test_corruptions`, `test_model`, `test_losses`, `test_metrics`,
  `test_engine`, `test_plots`, plus `test_cli` (CLI/config/fairness checks) and `conftest.py`.
- `requirements.txt`, `run_all.ps1`, `README.md`, this file, `DEVIATIONS.md`, `BLOCKERS.md`, `logs/errors.md`.

## Expected test status by phase

`pytest -q` is red by design until the module a test pins exists. Each file turns green at its gate:

| File | Needs | Turns green at |
| --- | --- | --- |
| `test_env.py` | `doctor` run (models cached, `requirements.lock`) | P0 |
| `test_cli.py`, `test_corruptions.py`, `test_losses.py` | existing code | P0 / P2 / P4 |
| `test_data.py` | existing code; the three `test_audit_*` tests need `python -m dinomac audit` | P1 |
| `test_model.py` | existing code; `test_pretrained_*` needs the cached Small model | P4 |
| `test_metrics.py` | `dinomac/metrics.py`, `dinomac/stats.py` (contract in the file docstring) | P6 |
| `test_engine.py` | `dinomac/engine.py` (contract in the file docstring) | P7 |
| `test_plots.py` | the 18 figures + CSVs (`test_required_figure_*`); validator tests pass at once | P10 |

No test is skipped. No threshold has been loosened to make anything pass.

## Log

### 2026-11-28 -- scaffolding

- Test status (excluding 	est_plots real-figure tests): 145 passed before the first expected failure (	est_audit_*, needs udit). 	est_env red only for RAM and equirements.lock.
- Remaining red by design: 18 figures (P10), 3 	est_audit_* (run udit), RAM gate (close apps, then rerun doctor).

- Read `dinomac/*.py` (data, corruptions, model, lora, losses) and `DECISIONS.md` before writing the CLI and tests.
- Module contracts that the CLI and tests rely on are listed in the docstring of `dinomac/cli.py`
  and in the docstrings of `tests/test_metrics.py` and `tests/test_engine.py`.

## Next step

1. `python -m dinomac doctor` (needs the CUDA build of torch, `huggingface-cli login`, DINOv3 licence accepted); then `pytest tests/test_env.py`.
2. `python -m dinomac audit --figures`, then `pytest tests/test_data.py tests/test_corruptions.py`.
3. Run `probe`, `extract`, `tier0`, then smoke/train, evaluate, then write `plots.py` and `report.py` (P10).

