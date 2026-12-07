# UI decisions

Choices made while building the detector. None of these change training artifacts.

## 2026-11-28 — No git repository, so phases were not committed

The workspace is not a git repo (`git` reports no `.git`). Initializing one would put `Dataset/` (about 190,000 images) in scope of the first commit. Per-phase commits from the UI prompt were skipped. `UI_PROGRESS.md` is the phase log instead.

## 2026-11-28 — Frontend stack

`node -v` is v24.11.0, so the UI is Vite, React and TypeScript with plain CSS. No UI kit, no CDN, no web fonts.

## 2026-11-28 — Balanced threshold source

`runs/f1_cls/val_clean_scores.npz` and `runs/f2_mac/val_clean_scores.npz` already exist from training. Youden's J is computed from those validation logits and labels. The frozen checkpoint is not re-run, and test labels are not an input. On a tie, the lower threshold is kept. The written values are in `app/thresholds.json`.

Test-set false-alarm rate and recall at each threshold are computed afterwards from `runs/eval/*/preds_clean.npz` and labelled "balanced was chosen on validation after the results were seen".

## 2026-11-28 — Preprocess split

Images whose sides both lie in [224, 288] use `dinomac.data.center_crop`, which is the evaluation crop (no resize). Every other upload is resized so the short side is 256 with the project's bicubic helper, then center-cropped to 224. The response lists the steps. The About page states that non-256 px images differ from training.

## 2026-11-28 — No face detector

The project has no cheap face check. None was added. The input panel does not invent a "probably not a face" warning.

## 2026-11-28 — Sensitivity wording

The map is labelled "How the score reacts to hiding regions. This does not show where an image was altered." The product line in the prompt used the word "proof"; rule 4 forbids that word, including inside a denial, so the sentence was rephrased.

## 2026-11-28 — Sample labels

`GET /api/samples` returns ids and image URLs only. The known real/fake label is attached to the predict response after the server reads the file and scores it.

## 2026-11-28 — Bind address, queue, cache

The server always binds `127.0.0.1`. A full inference queue returns 503 with `Retry-After: 2`. A job that exceeds 30 seconds returns 504. The LRU holds 64 results keyed by sha256 of the upload bytes, model id, and the stress and sensitivity flags. Thumbnails are written under `app/cache/thumbs/`, never into `figures/`.

## 2026-11-28 — GPU memory growth

`nvidia-smi` memory.used rose 158 MiB during the load sample (2840 to 2998). The target is under 50 MiB. The number is the whole GPU, and it was not remeasured to force a pass. Latency, startup, transfer size, and Lighthouse did meet their targets (`UI_REPORT.md`).

## 2026-11-28 — Lighthouse browser

`npx lighthouse` reported no Chrome installation. The score run pointed `CHROME_PATH` at the Chromium binary Playwright had just downloaded. Scores: performance 100, accessibility 100, best practices 100, CLS 0.

## 2026-11-29 — Launcher exe

`DinoMacDetector.exe` is a small .NET Framework program compiled from `launcher\DinoMacDetector.cs`. It starts `.venv\Scripts\python.exe -m app.main` and opens the browser. It is not a frozen copy of PyTorch or the checkpoints. Closing the launcher window stops the server it started. A second double-click, while `/api/health` is already ready, only opens the browser.

## 2026-11-28 — Batch size

The Batch page no longer stops at 20 images. It sends the files in groups of 20, which is still the server limit for one request, so a long run stays inside the 30-second GPU timeout and does not hold every image in one upload. There is no maximum on how many groups the page will send.

## 2026-11-28 — F1 is the default model

The prompt names F1 as the default (strict-setting accuracy is slightly higher, and the head is simpler). The switch starts on F1. The numbers themselves are loaded from `metrics.json` in the results tab.
