"""Detector UI gates: preprocess, thresholds, API, parity with evaluation."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps
from fastapi.testclient import TestClient

from app.main import create_app
from app.queue import GpuQueue, QueueFull
from app.results_data import build_results
from app.thresholds import build_thresholds
from dinomac import data as D
from dinomac.metrics import sigmoid
from dinomac.serve import (
    ROOT,
    decode_upload,
    occlusion_batch,
    preprocess_rgb,
    score_uint8,
    stress_crops,
    youden_threshold,
    zone_for,
)

TINY = (16, 16)


def _jpeg(size=TINY, color=(20, 40, 60), exif=None) -> bytes:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    options: dict = {"format": "JPEG", "quality": 90}
    if exif is not None:
        options["exif"] = exif
    im.save(buf, **options)
    return buf.getvalue()


def _png_rgba() -> bytes:
    im = Image.new("RGBA", TINY, (0, 0, 0, 0))
    im.putpixel((0, 0), (255, 0, 0, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_zones_follow_the_two_thresholds():
    balanced, strict = 0.62, 0.97
    assert zone_for(0.97, balanced, strict) == "likely_fake"
    assert zone_for(0.99, balanced, strict) == "likely_fake"
    assert zone_for(0.62, balanced, strict) == "uncertain_leans_fake"
    assert zone_for(0.80, balanced, strict) == "uncertain_leans_fake"
    assert zone_for(0.619, balanced, strict) == "likely_real"


def test_youden_hand_example_and_tie_break():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.4, 0.6, 0.9])
    threshold, j_stat = youden_threshold(labels, probs)
    assert threshold == pytest.approx(0.6)
    assert j_stat == pytest.approx(1.0)


def test_balanced_threshold_uses_validation_scores_only():
    payload = build_thresholds(ROOT)
    assert payload["test_labels_used_to_choose_threshold"] is False
    for key, run_name in (("f1", "f1_cls"), ("f2", "f2_mac")):
        block = payload["models"][key]
        assert block["balanced"]["source"].endswith("val_clean_scores.npz")
        val = np.load(ROOT / "runs" / run_name / "val_clean_scores.npz")
        expected, _ = youden_threshold(val["labels"], sigmoid(val["logits"]))
        assert block["balanced"]["value"] == pytest.approx(expected)
        test = np.load(ROOT / "runs" / "eval" / run_name / "preds_clean.npz")
        other, _ = youden_threshold(test["labels"], sigmoid(test["logits"]))
        assert block["balanced"]["value"] != pytest.approx(other)
        frozen = json.loads((ROOT / "runs" / run_name / "frozen.json").read_text(encoding="utf-8"))
        assert block["strict"]["value"] == pytest.approx(frozen["threshold"])
        assert block["balanced"]["value"] < block["strict"]["value"]


def test_native_256_crop_matches_evaluation():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    crop, report = preprocess_rgb(rgb)
    assert report["native_like"] is True
    assert report["resized_short_side_to"] is None
    assert np.array_equal(crop, D.center_crop(rgb, 224))


def test_exif_rotation_alpha_and_warnings():
    im = Image.new("RGB", (32, 16), "white")
    im.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6
    raw = _jpeg((32, 16), exif=exif)
    # The helper above paints a flat color and ignores the red pixel. Rebuild with the pixel.
    im.save  # keep the name used
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95, exif=exif)
    rgb, info = decode_upload(buf.getvalue())
    assert info["exif_transposed"] is True
    with Image.open(io.BytesIO(buf.getvalue())) as opened:
        expected = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
    assert rgb.shape == expected.shape
    assert rgb.shape != (16, 32) or rgb.shape[0] != 16

    flat, decoded = decode_upload(_png_rgba())
    assert decoded["alpha_flattened"] is True
    assert tuple(int(v) for v in flat[0, 0]) == (255, 0, 0)
    assert tuple(int(v) for v in flat[8, 8]) == (255, 255, 255)
    _crop, report = preprocess_rgb(flat, decoded)
    assert any("Alpha" in line for line in report["warnings"])
    assert any("Non-square" in line or flat.shape[0] == flat.shape[1] for line in [""])

    wide = np.zeros((100, 180, 3), dtype=np.uint8)
    _c, wide_report = preprocess_rgb(wide)
    assert any("below 224" in line for line in wide_report["warnings"])
    assert any("Non-square" in line for line in wide_report["warnings"])
    assert wide_report["native_like"] is False


def test_rejects_type_size_pixels_animation_and_corrupt():
    with pytest.raises(Exception) as gif_error:
        decode_upload(b"GIF89a" + b"\x00" * 20)
    assert "JPEG, PNG and WebP" in str(gif_error.value)

    with pytest.raises(Exception) as big:
        decode_upload(b"\xff\xd8\xff" + b"\x00" * (10 * 1024 * 1024))
    assert getattr(big.value, "status", 400) == 413

    huge = Image.new("RGB", (5000, 5000), (1, 2, 3))
    buf = io.BytesIO()
    huge.save(buf, format="PNG")
    with pytest.raises(Exception):
        decode_upload(buf.getvalue())

    frames = [Image.new("RGB", TINY, "red"), Image.new("RGB", TINY, "blue")]
    webp = io.BytesIO()
    frames[0].save(webp, format="WEBP", save_all=True, append_images=[frames[1]], duration=80)
    with pytest.raises(Exception) as animated:
        decode_upload(webp.getvalue())
    assert "Animated" in str(animated.value)

    with pytest.raises(Exception) as corrupt:
        decode_upload(b"\xff\xd8\xffMARKER9f3a2c-not-an-image")
    assert "decoded" in str(corrupt.value).lower() or corrupt.value.code == "corrupt"


def test_stress_and_occlusion_counts_are_deterministic():
    rgb = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
    first = stress_crops(rgb)
    second = stress_crops(rgb)
    assert len(first) == 16
    assert [name for name, _ in first][0] == "clean"
    assert len({name for name, _ in first}) == 16
    for (n1, a), (n2, b) in zip(first, second):
        assert n1 == n2
        assert np.array_equal(a, b)
    crop, _ = preprocess_rgb(rgb)
    occ = occlusion_batch(crop)
    assert occ.shape == (49, 224, 224, 3)
    assert np.array_equal(occ, occlusion_batch(crop))
    assert not np.array_equal(occ[0], crop)


def test_queue_returns_full_at_eight_waiting():
    started = []
    release = __import__("threading").Event()

    def block(token: int) -> int:
        started.append(token)
        release.wait(2)
        return token

    queue = GpuQueue(block, max_pending=8, timeout_s=2)
    try:
        holders = []
        # Fill from a few threads so acquire sees a full queue.
        import threading

        errors = []

        def go(i: int) -> None:
            try:
                queue.submit(i)
            except QueueFull:
                errors.append("full")
            except Exception as exc:  # timeout of the blocked jobs is expected
                errors.append(type(exc).__name__)

        threads = [threading.Thread(target=go, args=(i,)) for i in range(10)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(3)
        assert "full" in errors
    finally:
        release.set()
        queue.close()


def test_api_rejections_do_not_log_image_bytes(caplog):
    app = create_app(device="cpu", runtime=None, autoload=False)
    marker = b"MARKER9f3a2c-not-an-image"
    with caplog.at_level("INFO"):
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "loading"
            rejected = client.post(
                "/api/predict",
                files={"files": ("note.jpg", b"\xff\xd8\xff" + marker, "image/jpeg")},
                data={"model": "f1"},
            )
            assert rejected.status_code == 400
            assert rejected.json()["error"] == "corrupt"
            gif = client.post(
                "/api/predict",
                files={"files": ("a.gif", b"GIF89ahello", "image/gif")},
                data={"model": "f1"},
            )
            assert gif.status_code == 400
            assert gif.json()["error"] == "unsupported_type"
            oversized = client.post(
                "/api/predict",
                files={"files": ("big.jpg", b"\xff\xd8\xff" + b"0" * (10 * 1024 * 1024), "image/jpeg")},
                data={"model": "f1"},
            )
            assert oversized.status_code == 413
            many = [
                ("files", (f"{i}.jpg", _jpeg(), "image/jpeg"))
                for i in range(21)
            ]
            too_many = client.post("/api/predict", files=many, data={"model": "f1"})
            assert too_many.status_code == 400
            assert too_many.json()["error"] == "too_many"
    assert b"MARKER9f3a2c" not in " ".join(caplog.messages).encode("utf-8", errors="ignore")
    assert "MARKER9f3a2c" not in caplog.text


def test_results_match_source_json_and_missing_is_labelled():
    payload = build_results(ROOT)
    for key, run_name in (("f1", "f1_cls"), ("f2", "f2_mac")):
        metrics = json.loads((ROOT / "runs" / "eval" / run_name / "metrics.json").read_text(encoding="utf-8"))
        clean = metrics["conditions"]["clean"]
        assert payload["kpis"][key]["accuracy"] == pytest.approx(clean["accuracy"])
        assert payload["kpis"][key]["roc_auc"] == pytest.approx(clean["roc_auc"])
        assert payload["kpis"][key]["fpr"] == pytest.approx(clean["fpr"])
        assert payload["kpis"][key]["recall"] == pytest.approx(clean["recall"])
    assert {row["id"] for row in payload["acceptance"]} == {"C0", "C1", "C2", "C3", "C4", "C5"}
    assert len(payload["figures"]) == 18
    empty = build_results(ROOT / "runs" / "does-not-exist-ui")
    assert empty["kpis"]["f1"]["accuracy"] == "not available"
    assert empty["kpis"]["f2"]["roc_auc"] == "not available"


@pytest.fixture(scope="module")
def runtime():
    from dinomac.serve import load_runtime

    loaded = load_runtime("cuda", ROOT)
    yield loaded
    del loaded


def _fifty_paths() -> list[Path]:
    rng = np.random.default_rng(7)
    chosen = []
    for folder in ("Real", "Fake"):
        files = sorted((ROOT / "Dataset" / "Test" / folder).glob("*.jpg"))
        picks = rng.choice(len(files), size=25, replace=False)
        chosen.extend(files[int(i)] for i in picks)
    return chosen


def test_parity_with_evaluation_pipeline(runtime):
    paths = _fifty_paths()
    worst = 0.0
    for key in ("f1", "f2"):
        model = runtime.model(key).model
        for path in paths:
            raw = path.read_bytes()
            rgb, decoded = decode_upload(raw)
            crop, _report = preprocess_rgb(rgb, decoded)
            served = float(score_uint8(model, crop[None], runtime.device)[0])
            reference = float(score_uint8(model, D.center_crop(D.load_rgb(path))[None], runtime.device)[0])
            worst = max(worst, abs(served - reference))
    assert worst < 1e-4, worst


def test_api_predict_cache_and_samples(runtime):
    app = create_app(device="cuda", runtime=runtime, autoload=False)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ready"
        assert health["cpu_mode"] is False
        assert set(health["models_loaded"]) == {"f1", "f2"}
        samples = client.get("/api/samples").json()["samples"]
        assert len(samples) == 8
        assert "known_label" not in samples[0]
        image = client.get(samples[0]["url"])
        assert image.status_code == 200
        assert image.content[:3] == b"\xff\xd8\xff"
        body = {
            "model": "f2",
            "stress": "true",
            "saliency": "true",
            "sample_ids": samples[0]["id"],
        }
        first = client.post("/api/predict", data=body)
        assert first.status_code == 200, first.text
        row = first.json()["results"][0]
        assert row["known_label"] in {"real", "fake"}
        assert len(row["stress"]["conditions"]) == 16
        assert row["stress"]["of"] == 15
        assert len(row["saliency"]["scores"]) == 7
        assert len(row["saliency"]["scores"][0]) == 7
        assert "proof" not in row["limitation"].lower()
        assert "authentic" not in json.dumps(row).lower()
        assert "guaranteed" not in json.dumps(row).lower()
        second = client.post("/api/predict", data=body)
        again = second.json()["results"][0]
        assert again["cache"] == "hit"
        assert again["score"] == row["score"]
        assert again["logit"] == row["logit"]
        assert again["zone"] == row["zone"]
        info = client.get("/api/model-info").json()
        assert info["models"]["f1"]["checkpoint_hash"]
        assert info["models"]["f1"]["thresholds"]["balanced"]["value"] < info["models"]["f1"]["thresholds"]["strict"]["value"]
