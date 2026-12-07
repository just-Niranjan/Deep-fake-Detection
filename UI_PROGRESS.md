# UI progress

The workspace is not a git repository, so the per-phase commits in the UI prompt were not created. See `UI_DECISIONS.md`.

| Phase | Gate | Result |
| --- | --- | --- |
| U0 Recon | `UI_RECON.md`; checkpoints load | Passed. F1 and F2 `best.pt` load through `build_model` and `load_checkpoint`. |
| U1 Serving core | Parity on 50 test images | Passed. Max absolute logit difference under 1e-4 for F1 and F2. |
| U2 Thresholds | `app/thresholds.json` from validation only | Passed. Youden values match `val_clean_scores.npz` and differ from the test-set Youden values. |
| U3 API | Rejection, queue, cache | Passed, after the JPEG `exif=None` test bug and the PNG pixel-cap warning were fixed. |
| U4 Design system | Contrast script; gallery screenshots | Passed. `scripts/check_contrast.py` prints PASS. Gallery screenshots are in `ui/screenshots/`. |
| U5 Detect | Playwright upload | Passed. Upload, paste, and a sample click return a verdict. |
| U6 Stress and sensitivity | Counts and latency | Passed. 16 and 49 variants. p95 stress 125 ms, saliency 219 ms. |
| U7 Batch | CSV and JSON export | Passed. Playwright downloads `batch.csv`. |
| U8 Results | Numbers match the JSON files | Passed. Clean accuracy, AUC, recall, and FPR equal `metrics.json`. |
| U9 Optimize | Budget or a logged miss | Latency, startup, JS size, and Lighthouse meet the targets. GPU memory growth does not. See `UI_REPORT.md`. |
| U10 Browser QA | axe; screenshots at 3 widths, both themes | Passed. Zero serious or critical axe violations. Screenshots inspected; the gauge arc was redrawn after the first set clipped it. |
| U11 Docs | Report, README, `run_ui.ps1` | Passed. `.\run_ui.ps1` printed `DINO-MAC Detector is open at http://127.0.0.1:8000/` and `/api/health` returned 200. |
