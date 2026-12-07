# Cursor prompt: neumorphic detector UI for DINO-MAC Lite

A self-contained prompt for Cursor's agent. It builds a fast, local web app where a user drops in an image and sees the detector's verdict, plus a results dashboard for the project. It assumes the training project already exists in the same folder (the earlier Cursor prompt produced it).

**How to use it:** open the project folder in Cursor, switch to Agent mode with terminal access and command auto-run enabled, and paste everything under 'Prompt' as one message. Have Node.js 18 or newer installed (check with `node -v`); the agent will tell you if it is missing.

## Prompt

### 0. Role and mission

You are an autonomous senior full-stack ML engineer in Cursor Agent mode, with terminal access, on a Windows 11 laptop (RTX 3050 6 GB, 16 GB RAM) that already holds the trained DINO-MAC Lite project. Build, run, test, optimize and document a **local web app** named **DINO-MAC Detector**: the user gives an image (or several) and gets a real-or-fake estimate from the fine-tuned model, with clear explanation, a stress test, and a dashboard of the project's results. The visual style is **neumorphism**, done accessibly. Do not stop after scaffolding: run it, test it in a real browser, measure it, fix what fails, and report honestly.

### 1. Hard rules (never violate)

1. **Read-only on training artifacts.** Do not retrain, and do not modify `runs/`, `Dataset/`, `reports/`, `figures/` or existing training code. Add new code only (for example `app/`, `ui/`, `dinomac/serve.py`). If shared code truly needs a fix, add a regression test and log it.
2. **Same pipeline as evaluation.** Import the project's own model-export, preprocessing and corruption code. Never re-implement them. A parity test must prove the app's scores equal the evaluation pipeline's scores.
3. **No fabricated numbers.** Every metric, chart and table in the UI is read from result files at runtime (`runs/eval/*/metrics.json`, `benchmark.json`, saved predictions, `figures/`). If something is missing, show 'not available', never a placeholder value.
4. **Honest wording.** Scores are uncalibrated estimates, not probabilities of truth. The model was trained on one dataset of about 256 px face images and may fail on other generators, non-face images or heavily edited photos. Never use the words 'proof', 'authentic' or 'guaranteed'. Every verdict view carries a short limitation line.
5. **Local and private.** Bind to `127.0.0.1`. No external network requests from the UI (no CDN, web fonts, analytics or telemetry). Uploaded images stay in memory, are not written to disk, and are never logged.
6. **No silent CPU fallback.** The server uses CUDA and fails loudly if it is unavailable. CPU runs only with an explicit `--device cpu` flag, and the UI then shows a visible 'CPU mode' badge.
7. **Neumorphism must not break accessibility.** Text contrast at least 4.5:1, interface components at least 3:1, visible focus rings, full keyboard operation, no meaning conveyed by shadow alone.
8. **Fix root causes.** No bare `except`, no weakened or skipped tests, no suppressed warnings. Log every error in `logs/ui_errors.md` (timestamp, phase, command, error, root cause, fix, verification) and re-run the failing step and the previous gate.
9. **Ask me a question only** for a missing secret, a missing tool, or a decision that blocks all progress; otherwise decide and record it in `UI_DECISIONS.md`.

### 2. Discover first (phase U0)

Read the repository and write what you find to `UI_RECON.md` before designing anything. Adapt the plan below to the real file names.

| Find | Where to look | Why |
| --- | --- | --- |
| Final checkpoints and frozen thresholds | `runs/f1_cls/`, `runs/f2_mac/` (best checkpoint, `frozen.json`) | The models to serve |
| Evaluation results | `runs/eval/*/metrics.json`, `runs/eval/benchmark.json`, saved per-condition predictions | Results dashboard, threshold analysis |
| Figures and their CSVs | `figures/fig01` to `fig18` | Gallery and charts |
| Project code to reuse | `dinomac/` (model export, preprocessing, corruptions, metrics) | Serving without train/serve skew |
| Sample images | `Dataset/Test/{Real,Fake}` | Demo samples |
| Backbone and training facts | `reports/REPORT.md`, `report.md`, manifest hash | Model info panel |

Environment: reuse `.venv`; add `fastapi`, `uvicorn[standard]`, `python-multipart`, `pillow` and freeze to `requirements.lock`. Frontend: Node 18+ with Vite, React and TypeScript, plain CSS variables (no UI kit). If Node is missing, tell me, or fall back to a no-build vanilla JS frontend and log the decision.

### 3. Product specification

**Models.** Serve F1 (CLS head, default: slightly higher accuracy at the strict setting and simpler) and F2 (MAC head). Preload both at startup; they are small. Export strips auxiliary heads, so inference uses the final head only.

**Verdict logic (three zones, two thresholds).**

| Threshold | Source | Meaning |
| --- | --- | --- |
| Strict | `frozen.json` (chosen on clean validation reals, at most 1% false alarms) | Score at or above it: **Likely fake** |
| Balanced | Computed once on validation scores only, maximizing TPR minus FPR (Youden's J), saved to `app/thresholds.json` with provenance | Between balanced and strict: **Uncertain, leans fake**; below balanced: **Likely real** |

Never choose a threshold from test labels. If validation scores are not saved, run the frozen checkpoint on the validation subset (read-only use of the model) and record that in `UI_DECISIONS.md`. Next to each zone, show what it meant on the test set at that threshold (false-alarm rate and share of fakes caught), computed from saved test predictions and labelled 'balanced was chosen on validation after the results were seen'. If predictions are not saved, omit the test numbers for the balanced zone and say so.

**Pages.**

| Tab | Contents |
| --- | --- |
| Detect | Drag-and-drop, paste (Ctrl+V) and file picker; 'try a sample' (4 real and 4 fake from the test split, fixed seed, shown with their known label only after prediction); model switch (F1 or F2); verdict card with circular gauge, score, both thresholds marked, zone, one-line meaning; input check panel; optional stress test and sensitivity map |
| Batch | Up to 20 images; table with thumbnail, name, verdict, score, time; sort and filter; summary counts; export CSV and JSON |
| Model and results | KPI cards for F1 and F2 (accuracy, AUC, fakes caught, false-alarm rate at the strict setting); robustness chart (AUC versus severity per corruption type, from metrics); acceptance table with PASS or FAIL chips and plain-language notes; lazy-loaded figure gallery with lightbox; model facts (backbone, LoRA blocks, samples seen, precision, short manifest hash); findings computed from data (for example 'F1 and F2 AUC differ by less than 0.001') |
| About and limits | How it works in three steps, limitations, privacy statement |

**Input check panel.** Show original size, the preprocessing applied (see 4), the 224 crop overlaid on the preview, and warnings: short side below 224 ('upscaled, less reliable'), very large ('heavily downscaled'), non-square ('center crop used'), alpha channel flattened, probably not a face (only if a cheap check exists; do not add a heavy face detector).

**Stress test (toggle).** Run the same image through the project's corruption grid (JPEG, blur, noise, downsample, mixed at three severities, so 15 conditions plus clean) in one batch of 16. Show a compact strip or bar chart of score per condition against both thresholds, and 'verdict unchanged in X of 15'. Use the project's own corruption code.

**Sensitivity map (optional toggle, off by default).** Occlusion over a 7 x 7 grid (49 gray-patch copies in one batch), shown as a heatmap overlay. Label it 'how the score reacts to hiding regions; not proof of where an image was altered'.

### 4. Serving specification

**Preprocessing for arbitrary uploads** (identical to evaluation for 256 px images): decode with Pillow under a pixel limit, apply `ImageOps.exif_transpose`, composite alpha on white, convert to RGB, resize so the short side is 256 (bicubic, antialiased; a no-op for 256 px images), center-crop 224, then the project's normalization. Report this in the response. State in the About tab that non-256 px images differ from training conditions.

**Precision.** Use what evaluation used (fp32). Autocast is allowed only if a parity test shows max absolute logit difference below 0.05.

**API.**

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Device, GPU name, models loaded, versions, warm-up status |
| `GET /api/model-info` | Per model: checkpoint hash, thresholds with provenance, training facts |
| `POST /api/predict` | Multipart `files[]` (1-20), `model`, `stress`, `saliency`; returns per image: score, zone, thresholds, preprocess info, warnings, timings, optional stress and saliency payloads |
| `GET /api/results` | Metrics, acceptance table, figure list, all read from files |
| `GET /api/figures/{name}` | Whitelisted figure files only; thumbnails generated once at startup |

Validation: JPEG, PNG and WebP only, by content not extension; at most 10 MB per file and a pixel cap (set Pillow's limit); reject animated files and corrupt files with clear JSON errors. Single uvicorn worker (the GPU model lives in-process). Run inference through one worker thread with a bounded queue of 8; answer 503 with `Retry-After` when full; 30 s timeout. LRU cache of 64 results keyed by (sha256 of bytes, model, options). Gzip responses. Restrict CORS to the app's own origin. Do not use `--reload` with CUDA.

### 5. Neumorphism design system

Soft, extruded surfaces on one base color. Build it as CSS custom properties, light and dark, following the system theme by default with a persisted manual toggle.

| Token | Light (starting values) | Dark (starting values) |
| --- | --- | --- |
| Base surface | `#e0e5ec` | `#2b2f36` |
| Light shadow | `#ffffff` | `#383d47` |
| Dark shadow | `#a3b1c6` | `#1e2126` |
| Text | `#2a3342` | `#e6e9ef` |
| Muted text | `#4d596b` | `#b4bccb` |
| Accent | indigo, tuned by the contrast script | same hue, lighter |
| Real / uncertain / fake | green, amber, red; tune each so text on the surface is at least 4.5:1 | same, lightened |

These are starting points: write `scripts/check_contrast.py` that computes the ratios for every text and component pair and fails below 4.5:1 (text) or 3:1 (components); adjust tokens until it passes.

| Element | Recipe |
| --- | --- |
| Raised card or button | Two shadows: dark offset down-right, light offset up-left, blur about 2 x offset |
| Pressed or active | Inset version of the same two shadows plus the accent as a thin line or tint |
| Dropzone | Inset well; on drag-over, accent outline and slight lift |
| Gauge | SVG dial with inset track, raised knob, both thresholds as ticks, zone colors as arcs |
| Switches and tabs | Raised when off or inactive, pressed when on or active, plus a text or icon change |
| Charts | Sit on a raised panel, but the plot area is flat and high-contrast for legibility |
| Radii and spacing | Radius 20-28 px, 8 px spacing scale, system font stack |

Affordance supplements (required because shadows alone are weak): a 1 px low-alpha border on interactive elements, accent color for the active state, 3 px focus ring with offset, `@media (forced-colors: active)` fallback using real borders, `prefers-reduced-motion` disables all transitions except opacity. Motion 150-200 ms. Responsive: two columns from 1100 px, one column below 700 px, touch targets at least 44 px.

Shadow performance rules: at most two shadow layers per element, never animate `box-shadow` (animate opacity or transform), `contain: paint` on cards, `content-visibility: auto` on off-screen sections, no `backdrop-filter`, no large blur filters.

### 6. Performance budget (targets to verify, then report measured values)

| Metric | Target | Measured by |
| --- | --- | --- |
| Warm single-image `/api/predict`, p95, GPU | at most 300 ms | `scripts/loadtest.py` |
| With stress test, p95 | at most 1.5 s | same |
| With sensitivity map, p95 | at most 3 s | same |
| Batch of 20 images | at most 6 s | same |
| Cold start to 'ready' (load plus warm-up) | at most 30 s | startup log |
| Initial JavaScript | at most 150 KB gzip; initial transfer at most 400 KB excluding images | build report |
| Lighthouse (desktop, production build) | Performance at least 90, Accessibility at least 95, Best Practices at least 90 | `npx lighthouse` |
| Cumulative layout shift | at most 0.1 | Lighthouse |
| VRAM and RAM over 200 requests | growth under 50 MB | loadtest sampling |

Optimization checklist (apply all, measure before and after): load and warm up once at startup (3 dummy forwards); `torch.inference_mode`; pinned-memory transfers; decode in a worker thread and use JPEG draft mode for huge files; downscale before heavy work; cache by hash; route-level code splitting so the Results tab and charts load lazily; hashed, immutable-cached static assets; thumbnails generated once as WebP; `loading='lazy'` and `decoding='async'` on images; object URLs for previews; SVG or tiny hand-rolled charts instead of a heavy chart library; tree-shaking; no unused fonts or icon packs.

### 7. Phases and gates

Work phase by phase, commit after each, and update `UI_PROGRESS.md`.

| Phase | Work | Gate |
| --- | --- | --- |
| U0 Recon | Section 2 | `UI_RECON.md` complete; checkpoints load |
| U1 Serving core | `dinomac/serve.py`: loading, preprocessing, scoring | Parity test green on 50 test images |
| U2 Thresholds | Balanced threshold from validation; provenance file | `thresholds.json` written, no test labels used |
| U3 API | Endpoints, validation, queue, cache | API tests green |
| U4 Design system | Tokens, components, contrast script, theme toggle | Contrast script passes; component gallery page screenshotted |
| U5 Detect page | Dropzone, verdict, gauge, input check, samples | Playwright upload test green |
| U6 Stress and sensitivity | Section 3 features | Tests green; latency within budget |
| U7 Batch | Table, filters, export | Test green; CSV and JSON validated |
| U8 Results tab | Dashboard from files, gallery | Values match the JSON files exactly (test) |
| U9 Optimize | Section 6 checklist, load test, Lighthouse | Budget met or deviations logged |
| U10 Browser QA | End-to-end, accessibility, responsive, theme screenshots | Zero serious axe violations; screenshots at 3 widths in both themes |
| U11 Docs | `UI_REPORT.md`, README section, `run_ui.ps1` | Fresh start from the script works |

Long commands run in the background with output in `logs/`; poll them.

### 8. Testing requirements

| Area | Must assert |
| --- | --- |
| Parity | App score equals the evaluation pipeline's score within 1e-4 (logit) on 50 test images, for F1 and F2 |
| Preprocessing | 256 px image is unchanged apart from the crop; EXIF rotation applied; alpha flattened; oversize and corrupt files rejected |
| Thresholds | Zones follow the two thresholds exactly; balanced threshold reproducible from validation scores; no test data touched |
| API | Health, valid predict, each rejection path (type, size, pixels, count), 503 when the queue is full, cache hit returns identical result, no image bytes in logs |
| Stress and sensitivity | 16 and 49 variants per image, deterministic, counts correct |
| Results | Dashboard numbers equal the source JSON; missing files show 'not available' |
| Load | 200 sequential and 20 concurrent requests: no errors, no VRAM growth, latency percentiles recorded |
| Browser (Playwright, headless) | Upload, paste, sample click, model switch, stress toggle, batch export, theme toggle, tab navigation by keyboard only |
| Accessibility | axe-core with zero serious or critical violations; contrast script passes; focus visible on every control; works at 200% zoom |
| Visual | Screenshots at 360, 768 and 1280 px in light and dark, saved to `ui/screenshots/`; inspect them (if your tools can view images) for clipped text, overlapping shadows and unreadable labels, and fix what you see |

### 9. Known pitfalls

| Symptom | Fix |
| --- | --- |
| Port already in use on Windows | Choose the next free port and print it |
| CUDA works in scripts but not under uvicorn | Single worker, no `--reload`, import the model inside the lifespan handler |
| Slow first request | Warm-up at startup; report readiness in `/api/health` |
| Upload of a large phone photo is slow | Pillow JPEG draft mode, then downscale early |
| Browser shows stale assets after rebuild | Hashed file names, `Cache-Control: immutable` only on hashed assets |
| Blurry or inconsistent shadows | Same offsets and blur everywhere, tokens only, no per-component custom shadows |
| Gauge or chart text unreadable in dark mode | Use token colors; re-run the contrast script |
| Playwright browsers missing | `npx playwright install chromium` |

### 10. Deliverables and definition of done

Deliverables: `app/` (backend), `ui/` (frontend), `scripts/` (loadtest, contrast check, screenshots), `run_ui.ps1` (starts the server and opens the browser), tests, `UI_RECON.md`, `UI_DECISIONS.md`, `UI_PROGRESS.md`, `UI_REPORT.md`, `logs/ui_errors.md`.

Done means all of these are true, each stated with evidence in your final message:

- Every phase gate passed and the full test suite, including browser tests, is green.
- Parity test proves the app matches evaluation scores.
- The performance table is filled with measured values; misses are explained, not hidden.
- Contrast, axe and Lighthouse results are recorded in `UI_REPORT.md`, with screenshots.
- The Results tab shows only numbers read from files, and the wording on every verdict screen stays within section 1, rule 4.
- No external network calls (verified in the browser's network panel or a test), no images stored or logged, `run_ui.ps1` works from a clean start.

When finished, reply with: what was built, how to start it, measured performance and accessibility numbers, every deviation, and anything you could not verify.
