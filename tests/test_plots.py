"""Figure checks (master prompt sections 6 and 7).

Two groups:

* ``test_validator_*`` -- unit tests of the figure validator itself on synthetic fixtures. They pass
  at any phase and prove the validator is strict (too small, missing CSV, NaN, ... all fail).
* ``test_required_figure_*`` -- the real gate. All 18 required figures must exist in ``figures/``,
  be larger than 10 KB, be at least 1400 x 900 pixels, and have a CSV beside them with no NaN.
  The prompt requires every figure at P10 and forbids skipped tests, so these tests are *expected to
  fail until phase 10* (some, such as figures 1-5, turn green earlier). Nothing is skipped or loosened.

File naming contract for ``dinomac/plots.py``: ``figures/<stem>.png`` and ``figures/<stem>.csv``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"
MIN_BYTES = 10 * 1024
MIN_WIDTH, MIN_HEIGHT = 1400, 900
DPI = 200

# id -> (stem, what it shows)
REQUIRED_FIGURES: dict[int, tuple[str, str]] = {
    1: ("fig01_data_audit", "class/split counts, duplicates removed, native size histogram"),
    2: ("fig02_sample_grid", "real and fake sample grid from train"),
    3: ("fig03_corruption_gallery", "one image under all 15 seen + 4 unseen conditions"),
    4: ("fig04_probe_throughput", "images/s and peak VRAM versus microbatch"),
    5: ("fig05_sustained_run", "images/s, GPU clock, temperature, power over time"),
    6: ("fig06_training_curves", "F1/F2 losses, lr, grad norm, validation AUC"),
    7: ("fig07_head_ablation", "H1-H6 macro corrupted AUC, mean and std over 3 seeds"),
    8: ("fig08_auc_vs_severity", "AUC versus severity per corruption type, M0/F1/F2, bootstrap bands"),
    9: ("fig09_auc_heatmap", "AUC heatmap: models x 20 conditions"),
    10: ("fig10_gap_summary", "clean-to-corrupted gap, mean and worst AUC (seen/unseen)"),
    11: ("fig11_roc_pr", "ROC and PR curves, clean and severe Mixed"),
    12: ("fig12_reliability", "reliability diagrams with ECE, clean and severe Mixed"),
    13: ("fig13_confusion", "confusion matrices at the frozen threshold, clean"),
    14: ("fig14_score_hist", "score histograms with threshold line, clean and severe Mixed"),
    15: ("fig15_bootstrap_f2_minus_f1", "paired bootstrap of F2 - F1 macro corrupted AUC"),
    16: ("fig16_cost_frontier", "latency and peak VRAM versus macro corrupted AUC"),
    17: ("fig17_leakage", "nearest-neighbour similarity histogram, AUC most-similar half vs rest"),
    18: ("fig18_wallclock", "wall-clock per stage, actual versus planned"),
}


def validate_figure(png: Path, csv: Path) -> list[str]:
    """Return a list of problems (empty list = the figure passes every check)."""
    problems: list[str] = []
    if not png.is_file():
        return [f"missing figure {png.name}"]
    size = png.stat().st_size
    if size <= MIN_BYTES:
        problems.append(f"{png.name}: {size} bytes, must be larger than {MIN_BYTES}")
    try:
        with Image.open(png) as im:
            im.verify()
        with Image.open(png) as im:
            width, height = im.size
            if im.format != "PNG":
                problems.append(f"{png.name}: format {im.format}, expected PNG")
    except (OSError, SyntaxError) as e:
        return problems + [f"{png.name}: not a readable image ({e})"]
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        problems.append(f"{png.name}: {width}x{height} px, need at least {MIN_WIDTH}x{MIN_HEIGHT}")
    if not csv.is_file():
        problems.append(f"missing CSV {csv.name}")
        return problems
    try:
        df = pd.read_csv(csv)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        return problems + [f"{csv.name}: unreadable CSV ({e})"]
    if df.empty:
        problems.append(f"{csv.name}: no rows")
    nan_cols = [c for c in df.columns if df[c].isna().any()]
    if nan_cols:
        problems.append(f"{csv.name}: NaN/empty cells in columns {nan_cols}")
    return problems


# --------------------------------------------------------------------------- #
# Validator unit tests (synthetic fixtures)
# --------------------------------------------------------------------------- #


def _save_figure(path: Path, width_in: float, height_in: float, dpi: int = DPI) -> None:
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi)
    ax.scatter(rng.normal(size=300), rng.normal(size=300), c=rng.uniform(size=300), cmap="viridis")
    ax.set(title="synthetic", xlabel="x (a.u.)", ylabel="y (a.u.)")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _good(tmp_path: Path, name="fig") -> tuple[Path, Path]:
    png, csv = tmp_path / f"{name}.png", tmp_path / f"{name}.csv"
    _save_figure(png, 8.0, 5.0)  # 1600 x 1000 px at 200 dpi
    pd.DataFrame({"x": [1.0, 2.0], "y": [0.5, 0.25]}).to_csv(csv, index=False)
    return png, csv


def test_validator_accepts_valid_figure(tmp_path):
    png, csv = _good(tmp_path)
    assert png.stat().st_size > MIN_BYTES
    assert validate_figure(png, csv) == []


def test_validator_rejects_missing_png_and_csv(tmp_path):
    png, csv = _good(tmp_path)
    csv.unlink()
    assert any("missing CSV" in p for p in validate_figure(png, csv))
    png.unlink()
    assert any("missing figure" in p for p in validate_figure(png, csv))


def test_validator_rejects_small_pixel_size(tmp_path):
    png, csv = _good(tmp_path)
    _save_figure(png, 6.0, 4.0)  # 1200 x 800 px
    assert any("px" in p for p in validate_figure(png, csv))
    _save_figure(png, 8.0, 4.0)  # 1600 x 800: height too small
    assert any("px" in p for p in validate_figure(png, csv))
    _save_figure(png, 7.0, 4.5)  # exactly 1400 x 900: passes
    assert validate_figure(png, csv) == []


def test_validator_rejects_tiny_file_and_corrupt_png(tmp_path):
    png, csv = _good(tmp_path)
    blank = Image.new("RGB", (1600, 1000), "white")
    blank.save(png)  # valid size, but a flat image compresses to well under 10 KB
    assert png.stat().st_size <= MIN_BYTES
    assert any("bytes" in p for p in validate_figure(png, csv))
    png.write_bytes(b"\x89PNG not really")
    assert any("not a readable image" in p for p in validate_figure(png, csv))


def test_validator_rejects_nan_empty_and_garbage_csv(tmp_path):
    png, csv = _good(tmp_path)
    pd.DataFrame({"x": [1.0, np.nan], "y": [0.5, 0.25]}).to_csv(csv, index=False)
    assert any("NaN" in p for p in validate_figure(png, csv))
    csv.write_text("a,b\n1,\n", encoding="utf-8")
    assert any("NaN" in p for p in validate_figure(png, csv))
    csv.write_text("a,b\n", encoding="utf-8")
    assert any("no rows" in p for p in validate_figure(png, csv))
    csv.write_text("", encoding="utf-8")
    assert any("unreadable" in p for p in validate_figure(png, csv))


def test_required_list_is_the_eighteen_figures_with_unique_names():
    assert sorted(REQUIRED_FIGURES) == list(range(1, 19))
    stems = [s for s, _ in REQUIRED_FIGURES.values()]
    assert len(set(stems)) == 18
    assert all(s.startswith(f"fig{i:02d}_") for i, (s, _) in REQUIRED_FIGURES.items())


# --------------------------------------------------------------------------- #
# The real gate: every required figure exists and passes (P10; no skips)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("fig_id", sorted(REQUIRED_FIGURES), ids=lambda i: REQUIRED_FIGURES[i][0])
def test_required_figure_exists_and_passes_checks(fig_id):
    stem, what = REQUIRED_FIGURES[fig_id]
    problems = validate_figure(FIGURES_DIR / f"{stem}.png", FIGURES_DIR / f"{stem}.csv")
    assert not problems, f"figure {fig_id} ({what}): " + "; ".join(problems)


def test_no_stray_unpaired_figures():
    """Every PNG in figures/ has its CSV (also for optional extra figures)."""
    pngs = sorted(FIGURES_DIR.glob("*.png"))
    unpaired = [p.name for p in pngs if not p.with_suffix(".csv").is_file()]
    assert not unpaired, f"PNG without CSV: {unpaired}"
