# Robust Deepfake Detection (DINO-MAC Lite)

A deepfake detector that scores face images as real or fake using a fine-tuned vision model.

- Website: https://deep-fake-detection-dinomac.vercel.app
- Scoring service: https://sinjojo-deep-fake-detection.hf.space
- Dataset: https://huggingface.co/datasets/Hemg/deepfake-and-real-images

This project adapts **DINOv3-Small** with **LoRA** and compares two classification heads on the same training budget. It evaluates clean images and the same images under compression, blur, noise, rescaling, and mixed degradations. A local web UI can score uploaded faces.

---

## What this project does

1. Loads one public face dataset, [Hemg/deepfake-and-real-images](https://huggingface.co/datasets/Hemg/deepfake-and-real-images) (`Real` / `Fake` splits).
2. Removes exact pixel duplicates.
3. Preprocesses each image to a 224×224 crop and ImageNet-normalises it.
4. Fine-tunes DINOv3-Small with LoRA on later transformer blocks.
5. Compares:
   - **F1 (CLS):** one linear head on the class token, BCE only.
   - **F2 (MAC):** concatenates the class token, four register tokens, and the mean patch token (6 × 384 = 2304), with auxiliary heads and a supervised-contrastive term during training (stripped at export).
6. Also reports frozen-feature references (**M0** Small, **E1** Base) and a six-head frozen ablation (**H1–H6**).
7. Serves a local detector UI for single-image and batch scoring.

**Scope:** one dataset, one training seed, no cross-dataset claim, and no challenge-leaderboard claim. Scores are uncalibrated estimates, not probabilities of truth.

---

## Main results (clean test, frozen threshold)

Test set: **10,905** images (5,413 real / 5,492 fake). Threshold frozen so clean validation reals have at most **1%** false alarms.

| Model | Clean AUC | Accuracy | Recall | FPR |
| --- | ---: | ---: | ---: | ---: |
| F2 (MAC, adapted) | 0.98365 | 0.867 | 0.746 | 0.00998 |
| F1 (CLS, adapted) | 0.98368 | 0.878 | 0.767 | 0.00998 |
| M0 (frozen Small) | 0.95335 | 0.818 | 0.664 | 0.02605 |
| E1 (frozen Base) | 0.95894 | 0.826 | 0.674 | 0.02014 |

After equal LoRA adaptation, F1 and F2 are essentially tied on this test. The multi-token head is clearly better on **frozen** features; that advantage does not survive matched fine-tuning.

Seen-mean AUC (15 corruptions): about **0.976** for both adapted models. Strongest drop is on mixed severe (~0.923).

---

## Method (short)

### Backbone and adaptation

- Backbone: `facebook/dinov3-vits16-pretrain-lvd1689m` (width 384, 12 blocks, 4 registers, patch 16).
- LoRA: rank 8, alpha 16, on Q/K/V of blocks 6–11.
- Optimizer: AdamW (LoRA lr `2e-4`, head lr `1e-3`), cosine schedule, 5% warmup.
- Budget: **128,768** samples each for F1 and F2, seed **42**, effective batch 64, precision **fp32**.

### Preprocessing

1. Decode to RGB.
2. Native faces in this collection are ~256 px (sides in [224, 288]).
3. Evaluation: 224 center crop (no resize when native).
4. Training: random 224 crop + horizontal flip with probability 0.5.
5. ImageNet mean/std normalisation before the backbone.

### Corruption grid

- **Seen (15):** JPEG 70/40/15, blur 0.5/1/2, noise 3/8/15, downsample 0.75/0.5/0.25, mixed mild/medium/severe.
- **Held out (4):** WebP 30, motion blur 9, shot noise 30, color shift.

---

## Local detector UI

Tabs: **Detect**, **Batch**, **Model and results**.

```powershell
.\run_ui.ps1
# or
.\.venv\Scripts\python.exe -m app.main --port 8000
```

Then open `http://127.0.0.1:8000/`.

- Binds to **127.0.0.1** only.
- Uploads stay in memory for the request (not written, not logged).
- Default model: F1. Switch to F2 in the UI.
- Batch page accepts any number of images and sends them in groups of 20.
- Optional: double-click `DinoMacDetector.exe` if you build the local launcher (not shipped in this repo by default).

Frontend: Vite + React + TypeScript under `ui/` (build with `npm install && npm run build` in `ui/` if `ui/dist` is missing).

### Deploy the UI on Vercel

Vercel can host the **static React UI only**. The FastAPI + PyTorch detector (GPU, checkpoints, dataset samples) **cannot** run on Vercel.

1. Push this repo to GitHub.
2. In Vercel: **Add New Project** → import the repo.
3. Set **Root Directory** to `ui`.
4. Framework preset: Vite. Build: `npm run build`. Output: `dist`.
5. Deploy.

The Hugging Face Space is the public scoring API. Vercel stays a static site and calls that Space.

1. In the Vercel project, set **Environment Variable** `VITE_API_BASE` to `https://sinjojo-deep-fake-detection.hf.space` (no trailing slash).
2. Redeploy. Vite reads that variable at build time, so a new deploy is required.
3. Open the Vercel site, upload a face image, and submit. The first score can take a few minutes.

Detect and Batch use the Space. Sample images and the results charts are not on the Space, so those sections stay empty. Free ZeroGPU time still limits how many scores you can run per day.

Local use stays the same: `.\run_ui.ps1` with no `VITE_API_BASE`.

---

## Requirements

- Windows + PowerShell (or adapt the scripts).
- Python **3.10–3.12**.
- NVIDIA GPU with CUDA (training and default serving expect CUDA; CPU serving is available with `--device cpu`).
- Hugging Face access to gated DINOv3 weights:
  - [DINOv3-Small](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
  - [DINOv3-Base](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) (for E1 / latency reference)
- Dataset layout: `Dataset/{Train,Validation,Test}/{Real,Fake}` (names discovered case-insensitively). **`Dataset/` is never modified** and is **not** included in this repository.
- Optional cache for large arrays: env `DINOMAC_CACHE` (default often `C:/MSA2_cache`).

---

## Setup

```powershell
cd <this-repo>
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install torch for your CUDA version, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

huggingface-cli login   # or: hf auth login
# Accept the DINOv3 licences on the Hub pages above.

$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
```

Place the dataset under `Dataset/` as described, or point configs at your copy.

---

## Reproduce the research pipeline

Full orchestrated run:

```powershell
.\run_all.ps1              # phases with gates
.\run_all.ps1 -List        # step names
.\run_all.ps1 -From probe  # resume
```

Manual stages (order matters):

```powershell
python -m dinomac doctor
python -m dinomac audit --figures
python -m dinomac materialize --figures
python -m dinomac probe --figures
python -m dinomac extract
python -m dinomac tier0 --figures
python -m dinomac train --exp f2_mac --smoke
python -m dinomac train --exp f2_mac --supervise --figures
python -m dinomac train --exp f1_cls --supervise --figures
python -m dinomac evaluate --figures
python -m dinomac benchmark --figures
python -m dinomac report
pytest -q
```

Every command accepts `--config PATH` and `--set KEY=VALUE`. Exit codes: `0` ok, `1` failed, `2` refused (e.g. missing `frozen.json`).

---

## Repository layout

```
app/            FastAPI detector server (local UI backend)
dinomac/        Training / eval core (data, corruptions, model, LoRA, losses, metrics, plots, CLI)
ui/             React detector frontend (source + production dist)
configs/        base.yaml, tier0 (H1–H6), tier1 (f1_cls, f2_mac), generated/fast.yaml
tests/          pytest suite
scripts/        helpers (contrast check, loadtest, …)
figures/        fig01–fig18 (PNG + CSV)
runs/           experiment configs, frozen thresholds, metrics JSON
                (weight files *.pt are gitignored)
data/           audit / subset metadata (manifests with local paths are gitignored)
logs/           local run logs (gitignored)
paper/          LaTeX sources / figures used for reports (named PDFs gitignored)
presentation/   slide build tooling (named decks / scripts gitignored)
```

---

## What is not in this GitHub repo

For privacy, size, and licence reasons the following stay local (see `.gitignore`):

- `Dataset/` (~full image dump)
- `.venv/`, `ui/node_modules/`
- trained weights (`runs/**/*.pt`)
- `logs/` (may contain account / machine paths)
- data manifests with absolute paths
- named course reports, author cover pages, and presentation scripts with personal details
- `.env` / credential files

Clone the code, obtain the dataset and DINOv3 weights yourself, then train or place checkpoints under `runs/`.

---

## Acceptance rules (research checklist)

Fixed before the F2-vs-F1 comparison:

| Rule | Idea |
| --- | --- |
| C0 | Pipeline finishes within the time budget |
| C1 | F2 ahead of F1 on seen-mean AUC (paired 95% interval above 0) |
| C2 | F2’s clean→seen drop is no worse than F1’s |
| C3 | F2 unseen mean stays close to F1 |
| C4 | Clean AUC / FPR stay within agreed bounds |
| C5 | Small latency vs Base (speed rule) |

On the recorded run, C0 / C3 / C4 passed; C1 / C2 / C5 did not. That changes the **claim**, not whether the detectors run. After equal LoRA, F1 matches F2 on this set.

---

## Notes

- Numbers in reports and the UI results tab are read from files under `runs/` / `figures/` when present; missing files show as unavailable.
- Do not retune the operating threshold on test labels or on unlabeled outside images.
- Outside this dataset, low scores often mean “does not look like these fakes,” not “proven authentic.”
