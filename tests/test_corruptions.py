"""Phase 2 gate: corruption library, severity ordering, determinism, label-free training sampler."""

from __future__ import annotations

import hashlib
import inspect
import io
import math
from collections import Counter

import numpy as np
import pytest
from conftest import textured_image
from PIL import Image

from dinomac import corruptions as C

SEEN = list(C.SEEN_CONDITIONS)
UNSEEN = list(C.UNSEEN_CONDITIONS)
ALL = SEEN + UNSEEN


# --------------------------------------------------------------------------- #
# The condition grid matches the specification exactly
# --------------------------------------------------------------------------- #


def test_condition_grid_matches_spec():
    assert set(SEEN) == {
        "jpeg_70", "jpeg_40", "jpeg_15", "blur_0.5", "blur_1", "blur_2",
        "noise_3", "noise_8", "noise_15", "down_0.75", "down_0.5", "down_0.25",
        "mixed_mild", "mixed_medium", "mixed_severe",
    }
    assert set(UNSEEN) == {"webp_30", "motion_9", "shot_30", "color_shift"}
    assert len(C.ALL_EVAL_CONDITIONS) == 19
    assert all(C.SEEN_CONDITIONS[n].seen for n in SEEN) and not any(C.UNSEEN_CONDITIONS[n].seen for n in UNSEEN)
    assert C.VAL_CORRUPTED_CONDITIONS == ("jpeg_40", "blur_1", "noise_8", "down_0.5")
    assert all(C.SEEN_CONDITIONS[n].severity == 2 for n in C.VAL_CORRUPTED_CONDITIONS)


def test_mixed_conditions_use_fixed_order_and_level_values():
    expect = {
        "mixed_mild": (("blur", 0.5), ("noise", 3.0), ("resample", 0.75), ("jpeg", 70)),
        "mixed_medium": (("blur", 1.0), ("noise", 8.0), ("resample", 0.5), ("jpeg", 40)),
        "mixed_severe": (("blur", 2.0), ("noise", 15.0), ("resample", 0.25), ("jpeg", 15)),
    }
    for name, ops in expect.items():
        assert C.SEEN_CONDITIONS[name].ops == ops
        assert [o for o, _ in ops] == list(C.OP_ORDER) == ["blur", "noise", "resample", "jpeg"]


def test_mixed_equals_manual_composition_in_fixed_order():
    img = textured_image(11)
    seed = 123
    rng = np.random.default_rng(seed)
    manual = C.apply_blur(img, 1.0)
    manual = C.apply_noise(manual, 8.0, rng)
    manual = C.apply_resample(manual, 0.5)
    manual = C.apply_jpeg(manual, 40)
    assert np.array_equal(C.apply_condition("mixed_medium", img, seed), manual)


# --------------------------------------------------------------------------- #
# Every family changes pixels, keeps shape and dtype, never mutates its input
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ALL)
def test_condition_changes_pixels_keeps_shape_and_dtype(name, images):
    for img in images:
        before = img.copy()
        out = C.apply_condition(name, img, C.condition_seed("h", name))
        assert out.shape == img.shape and out.dtype == np.uint8
        assert not np.array_equal(out, img), f"{name} left the image unchanged"
        assert np.array_equal(img, before), f"{name} modified its input"
        assert out is not img


def test_clean_condition_is_a_copy():
    img = textured_image(1)
    out = C.apply_condition("clean", img, 0)
    assert np.array_equal(out, img) and out is not img


def test_unknown_condition_and_bad_inputs_raise():
    img = textured_image(1)
    with pytest.raises(ValueError):
        C.apply_condition("sepia", img, 0)
    with pytest.raises(ValueError):
        C.apply_blur(img.astype(np.float32), 1.0)
    with pytest.raises(ValueError):
        C.apply_blur(img[:, :, :2], 1.0)
    with pytest.raises(ValueError):
        C.apply_jpeg(img, 0)
    with pytest.raises(ValueError):
        C.apply_resample(img, 1.5)


# --------------------------------------------------------------------------- #
# Severity ordering by PSNR (strictly decreasing with severity, every family, several images)
# --------------------------------------------------------------------------- #

FAMILIES = {
    "jpeg": ["jpeg_70", "jpeg_40", "jpeg_15"],
    "blur": ["blur_0.5", "blur_1", "blur_2"],
    "noise": ["noise_3", "noise_8", "noise_15"],
    "downsample": ["down_0.75", "down_0.5", "down_0.25"],
    "mixed": ["mixed_mild", "mixed_medium", "mixed_severe"],
}


@pytest.mark.parametrize("family", list(FAMILIES))
def test_psnr_decreases_with_severity(family, images):
    for img in images:
        psnrs = [C.psnr(img, C.apply_condition(n, img, C.condition_seed("img", n))) for n in FAMILIES[family]]
        assert all(math.isfinite(p) for p in psnrs)
        assert psnrs[0] > psnrs[1] > psnrs[2], f"{family}: PSNR not strictly decreasing: {psnrs}"
    # the grid names agree with the families used here
    assert {C.SEEN_CONDITIONS[n].family for n in FAMILIES[family]} == {family}


def test_psnr_reference_values():
    a = np.zeros((8, 8, 3), np.uint8)
    assert C.psnr(a, a) == math.inf
    b = a.copy()
    b[...] = 255
    assert C.psnr(a, b) == pytest.approx(0.0)
    c = np.full_like(a, 1)  # MSE = 1 -> 20*log10(255)
    assert C.psnr(a, c) == pytest.approx(20 * math.log10(255.0))
    with pytest.raises(ValueError):
        C.psnr(a, np.zeros((4, 4, 3), np.uint8))


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ALL)
def test_same_image_and_condition_gives_identical_bytes(name, images):
    img = images[0]
    seed = C.condition_seed("a-hash", name)
    first = C.apply_condition(name, img, seed)
    second = C.apply_condition(name, img.copy(), seed)
    assert first.tobytes() == second.tobytes()


def test_condition_seed_is_sha256_of_hash_and_condition():
    expected = int.from_bytes(hashlib.sha256(b"abc123|jpeg_40").digest()[:8], "big")
    assert C.condition_seed("abc123", "jpeg_40") == expected
    assert C.condition_seed("abc123", "jpeg_40") == C.condition_seed("abc123", "jpeg_40")
    assert C.condition_seed("abc123", "jpeg_40") != C.condition_seed("abc123", "jpeg_15")
    assert C.condition_seed("abc123", "jpeg_40") != C.condition_seed("abc124", "jpeg_40")
    assert 0 <= C.condition_seed("x", "y") < 2**64


@pytest.mark.parametrize("name", ["noise_8", "mixed_medium", "shot_30"])
def test_stochastic_conditions_depend_on_seed(name, images):
    a = C.apply_condition(name, images[0], 1)
    b = C.apply_condition(name, images[0], 2)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("name", ["jpeg_40", "blur_1", "down_0.5", "webp_30", "motion_9", "color_shift"])
def test_deterministic_conditions_ignore_seed(name, images):
    assert np.array_equal(C.apply_condition(name, images[0], 1), C.apply_condition(name, images[0], 2))


# --------------------------------------------------------------------------- #
# Operation semantics
# --------------------------------------------------------------------------- #


def test_noise_is_gaussian_on_0_255_scale_and_clipped():
    gray = np.full((256, 256, 3), 128, np.uint8)
    out = C.apply_noise(gray, 8.0, np.random.default_rng(0)).astype(np.float64)
    assert abs(out.mean() - 128.0) < 0.1
    assert out.std() == pytest.approx(8.0, abs=0.1)  # sigma in 0-255 units (+ 1/12 rounding variance)
    white = np.full((64, 64, 3), 255, np.uint8)
    noisy = C.apply_noise(white, 15.0, np.random.default_rng(0))
    assert noisy.max() == 255 and noisy.mean() < 255  # clipped at the top, never wraps around
    black = np.zeros((64, 64, 3), np.uint8)
    assert C.apply_noise(black, 15.0, np.random.default_rng(0)).min() == 0


def test_resample_is_bicubic_down_then_up():
    img = textured_image(4)
    expected = Image.fromarray(img).resize((128, 128), Image.Resampling.BICUBIC).resize(
        (256, 256), Image.Resampling.BICUBIC)
    assert np.array_equal(C.apply_resample(img, 0.5), np.asarray(expected))
    assert C.apply_resample(img, 0.5).shape == img.shape


def test_jpeg_matches_pillow_roundtrip():
    img = textured_image(5)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=40)
    buf.seek(0)
    assert np.array_equal(C.apply_jpeg(img, 40), np.asarray(Image.open(buf).convert("RGB")))


def test_motion_blur_is_horizontal_only_with_9_pixel_box():
    rows = np.zeros((32, 32, 3), np.uint8)
    rows[::2] = 255  # horizontal stripes: constant along x -> unchanged by horizontal blur
    assert np.array_equal(C.apply_motion_blur(rows, 9), rows)
    cols = np.zeros((32, 32, 3), np.uint8)
    cols[:, 16] = 90  # one bright column spreads over 9 pixels, each 90/9 = 10
    out = C.apply_motion_blur(cols, 9)
    assert (out[:, 12:21] == 10).all() and out[:, :12].max() == 0 and out[:, 21:].max() == 0
    assert C.UNSEEN_CONDITIONS["motion_9"].ops == (("motion_blur", 9),)


def test_shot_noise_preserves_mean_and_is_signal_dependent():
    # 40 and 120 stay well below the clipping point (counts > peak 30 are clipped at 255, which would
    # bias very bright pixels downwards: a property of the corruption, not of this mean test).
    img = np.concatenate([np.full((64, 64, 3), 40, np.uint8), np.full((64, 64, 3), 120, np.uint8)])
    out = C.apply_shot_noise(img, 30.0, np.random.default_rng(0)).astype(np.float64)
    dark, bright = out[:64], out[64:]
    assert abs(dark.mean() - 40) < 1.5 and abs(bright.mean() - 120) < 1.5
    assert bright.std() > dark.std()  # Poisson: variance grows with intensity


def test_color_shift_gamma_then_contrast():
    img = textured_image(6)
    out = C.apply_color_shift(img, 0.6, 0.7)
    lum_in = (img.astype(np.float64) @ [0.299, 0.587, 0.114]).std()
    lum_out = (out.astype(np.float64) @ [0.299, 0.587, 0.114]).std()
    assert lum_out < lum_in  # contrast x 0.7 lowers the luminance spread
    mid = np.full((8, 8, 3), 128, np.uint8)
    expected = round(((128 / 255) ** 0.6) * 255)  # gamma lifts mid-gray; contrast leaves a flat image
    assert np.all(C.apply_color_shift(mid, 0.6, 0.7) == expected)
    assert C.UNSEEN_CONDITIONS["color_shift"].ops == (("color_shift", (0.6, 0.7)),)


def test_webp_roundtrip_is_lossy():
    img = textured_image(8)
    out = C.apply_webp(img, 30)
    assert out.shape == img.shape and C.psnr(img, out) < 45


# --------------------------------------------------------------------------- #
# Training sampler: label-free, correct mixture, parameter ranges, seen families only
# --------------------------------------------------------------------------- #


def test_sampler_signature_has_no_label_argument():
    sig = inspect.signature(C.training_corruption_sampler)
    names = list(sig.parameters)
    assert names == ["image_uint8", "rng"], names
    assert not any(tok in n.lower() for n in names for tok in ("label", "target", "class", "y"))
    # and no other hidden inputs: a sampler is a function of (image, rng) only
    assert all(p.default is inspect.Parameter.empty for p in sig.parameters.values())


def test_sampler_output_depends_only_on_image_and_rng_state():
    img = textured_image(3)
    a, ops_a = C.training_corruption_sampler(img, np.random.default_rng(99))
    b, ops_b = C.training_corruption_sampler(img.copy(), np.random.default_rng(99))
    assert ops_a == ops_b and np.array_equal(a, b)


@pytest.fixture(scope="module")
def sampler_draws():
    img = textured_image(21, 96)
    rng = np.random.default_rng(2024)
    draws = []
    for _ in range(2400):
        out, ops = C.training_corruption_sampler(img, rng)
        assert out.shape == img.shape and out.dtype == np.uint8
        draws.append(ops)
    return draws


def _five_sigma(p: float, n: int) -> float:
    return 5.0 * math.sqrt(p * (1 - p) / n)  # statistical tolerance of a binomial proportion


def test_sampler_mixture_proportions(sampler_draws):
    n = len(sampler_draws)
    sizes = Counter(len(ops) for ops in sampler_draws)
    p_clean, p_one, p_mix = sizes[0] / n, sizes[1] / n, sum(v for k, v in sizes.items() if k >= 2) / n
    assert p_clean == pytest.approx(0.20, abs=_five_sigma(0.20, n))
    assert p_one == pytest.approx(0.50, abs=_five_sigma(0.50, n))
    assert p_mix == pytest.approx(0.30, abs=_five_sigma(0.30, n))
    n_mix = sum(sizes[k] for k in (2, 3, 4))
    assert set(sizes) <= {0, 1, 2, 3, 4}
    for k in (2, 3, 4):  # mixtures use 2-4 operations, uniformly
        assert sizes[k] / n_mix == pytest.approx(1 / 3, abs=_five_sigma(1 / 3, n_mix))


def test_sampler_operations_order_ranges_and_seen_families_only(sampler_draws):
    ranges = {"jpeg": (10, 90), "blur": (0.3, 2.5), "noise": (1.0, 20.0), "resample": (0.2, 0.9)}
    seen_ops = Counter()
    for ops in sampler_draws:
        names = [o for o, _ in ops]
        assert names == sorted(names, key=C.OP_ORDER.index), f"order violated: {names}"
        assert len(set(names)) == len(names)
        for op, val in ops:
            lo, hi = ranges[op]
            assert lo <= val <= hi, (op, val)
            seen_ops[op] += 1
    assert set(seen_ops) == set(C.OP_ORDER)  # all four training ops are used
    unseen_ops = {"webp", "motion_blur", "shot_noise", "color_shift"}
    assert not unseen_ops & set(seen_ops)
    assert set(C.TRAIN_OPS) == {"blur", "noise", "resample", "jpeg"}
    for op in unseen_ops:
        with pytest.raises(ValueError):
            C._sample_param(op, np.random.default_rng(0))


def test_sampler_parameters_cover_their_ranges(sampler_draws):
    values: dict[str, list[float]] = {k: [] for k in C.OP_ORDER}
    for ops in sampler_draws:
        for op, val in ops:
            values[op].append(val)
    assert min(values["jpeg"]) < 15 and max(values["jpeg"]) > 85
    assert min(values["blur"]) < 0.5 and max(values["blur"]) > 2.3
    assert min(values["noise"]) < 3 and max(values["noise"]) > 18
    assert min(values["resample"]) < 0.3 and max(values["resample"]) > 0.8
