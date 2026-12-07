"""Phase 1 gate: dataset discovery, name parsing, hashing, dedup, subsets, manifest hash.

Unit tests build small synthetic datasets in ``tmp_path``. ``test_audit_artifacts_*`` check the real
products of ``python -m dinomac audit`` (``data/``) and therefore fail until phase 1 has been run.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from conftest import textured_image, write_image

from dinomac import data
from dinomac.data import (
    AmbiguousNameError,
    ConflictingLabelError,
    ImageRecord,
    UnknownNameError,
)

# --------------------------------------------------------------------------- #
# Name parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name,expected",
    [
        ("train", "train"), ("Train", "train"), ("TRAIN", "train"),
        ("valid", "val"), ("Valid", "val"), ("val", "val"), ("VAL", "val"),
        ("validation", "val"), ("Validation", "val"), ("test", "test"), ("TEST", "test"),
    ],
)
def test_split_names_case_insensitive(name, expected):
    assert data.parse_split_name(name) == expected


@pytest.mark.parametrize(
    "name,expected",
    [("real", "real"), ("Real", "real"), ("REAL", "real"), ("fake", "fake"), ("Fake", "fake"), ("FAKE", "fake")],
)
def test_class_names_case_insensitive(name, expected):
    assert data.parse_class_name(name) == expected


def test_label_convention_fake_is_one():
    assert data.class_to_label("Fake") == 1
    assert data.class_to_label("real") == 0
    assert data.LABELS == {"real": 0, "fake": 1}


@pytest.mark.parametrize("name", ["real_vs_fake", "Real-Fake", "fake real"])
def test_ambiguous_class_name_fails(name):
    with pytest.raises(AmbiguousNameError):
        data.parse_class_name(name)


@pytest.mark.parametrize("name", ["train_val", "Validation-Test", "test valid"])
def test_ambiguous_split_name_fails(name):
    with pytest.raises(AmbiguousNameError):
        data.parse_split_name(name)


@pytest.mark.parametrize("name", ["images", "cats", "", "123"])
def test_unknown_names_fail(name):
    with pytest.raises(UnknownNameError):
        data.parse_split_name(name)
    with pytest.raises(UnknownNameError):
        data.parse_class_name(name)


# --------------------------------------------------------------------------- #
# Discovery on synthetic layouts
# --------------------------------------------------------------------------- #


def _make_layout(root: Path, split_names=("Train", "Valid", "Test"), class_names=("Real", "Fake")) -> None:
    for s in split_names:
        for c in class_names:
            (root / s / c).mkdir(parents=True)


def test_discover_finds_split_root_below_requested_root(tmp_path):
    _make_layout(tmp_path / "real_vs_fake", ("train", "valid", "test"), ("real", "fake"))
    layout = data.discover_dataset(tmp_path)
    assert layout.split_root == (tmp_path / "real_vs_fake").resolve()
    assert layout.relocated
    assert set(layout.dirs) == {(s, c) for s in ("train", "val", "test") for c in ("real", "fake")}


def test_discover_direct_layout_and_mixed_case(tmp_path):
    _make_layout(tmp_path, ("Train", "Validation", "TEST"), ("REAL", "Fake"))
    layout = data.discover_dataset(tmp_path)
    assert not layout.relocated
    assert layout.dirs[("val", "fake")].name == "Fake"


def test_discover_duplicate_split_folders_fail(tmp_path):
    _make_layout(tmp_path, ("train", "valid", "val", "test"))
    with pytest.raises(AmbiguousNameError):
        data.discover_dataset(tmp_path)


def test_discover_missing_class_folder_fails(tmp_path):
    _make_layout(tmp_path)
    (tmp_path / "Train" / "Fake").rmdir()
    with pytest.raises(FileNotFoundError):
        data.discover_dataset(tmp_path)


def test_discover_missing_split_fails(tmp_path):
    _make_layout(tmp_path, ("Train", "Test"))
    with pytest.raises(FileNotFoundError):
        data.discover_dataset(tmp_path)


# --------------------------------------------------------------------------- #
# Hashing, manifest, dedup
# --------------------------------------------------------------------------- #


def test_pixel_hash_has_shape_prefix_and_is_stable():
    a = np.arange(2 * 8 * 3, dtype=np.uint8).reshape(2, 8, 3)
    b = a.reshape(4, 4, 3).copy()
    assert a.tobytes() == b.tobytes()
    assert data.pixel_sha256(a) != data.pixel_sha256(b)  # same bytes, different shape
    assert data.hashes_stable(data.pixel_sha256, a)
    with pytest.raises(ValueError):
        data.pixel_sha256(a.astype(np.float32))


def _synthetic_files(root: Path, n_per_group: int = 3, size: int = 256) -> dict[tuple[str, str], list[Path]]:
    """Distinct images in every (split, class) group of a ``train/valid/test`` x ``real/fake`` tree."""
    files: dict[tuple[str, str], list[Path]] = {}
    seed = 0
    for split in ("train", "valid", "test"):
        for cls in ("real", "fake"):
            group = []
            for i in range(n_per_group):
                seed += 1
                p = root / split / cls / f"img_{i}.png"
                write_image(p, textured_image(seed, size))
                group.append(p)
            files[(split, cls)] = group
    return files


def test_manifest_counts_hashes_and_roundtrip(tmp_path):
    files = _synthetic_files(tmp_path / "ds")
    layout = data.discover_dataset(tmp_path / "ds")
    records = data.build_manifest(layout, tmp_path / "manifest.csv", num_workers=1)
    assert len(records) == 18
    counts = data.count_by_split_class(records)
    assert counts == {s: {"real": 3, "fake": 3} for s in ("train", "val", "test")}
    assert all(r.width == r.height == 256 for r in records)
    assert len({r.hash for r in records}) == 18
    labels = {r.rel_path: r.label for r in records}
    assert labels["train/fake/img_0.png"] == 1 and labels["test/real/img_2.png"] == 0
    # hash equals an independent computation from the decoded pixels
    first = records[0]
    assert first.hash == data.pixel_sha256(data.load_rgb(first.path))
    reloaded = data.load_manifest(tmp_path / "manifest.csv")
    assert reloaded == data.canonical_order(records)
    assert data.manifest_hash(reloaded) == data.manifest_hash(records)
    assert len(files) == 6


def test_manifest_hash_stable_order_insensitive_and_sensitive_to_content(tmp_path):
    layout = data.discover_dataset(_build(tmp_path / "ds"))
    records = data.build_manifest(layout, None, num_workers=1)
    h = data.manifest_hash(records)
    assert h == data.manifest_hash(list(reversed(records)))
    assert h == data.manifest_hash(data.build_manifest(layout, None, num_workers=1))
    tampered = list(records)
    r0 = tampered[0]
    tampered[0] = ImageRecord(r0.path, r0.rel_path, r0.split, 1 - r0.label, r0.width, r0.height, r0.hash)
    assert data.manifest_hash(tampered) != h
    # independent of where the dataset lives on disk (uses rel_path, not the absolute path)
    moved = [ImageRecord("Z:/elsewhere/" + r.rel_path, r.rel_path, r.split, r.label, r.width, r.height, r.hash)
             for r in records]
    assert data.manifest_hash(moved) == h


def _build(root: Path) -> Path:
    _synthetic_files(root)
    return root


def test_unreadable_image_fails_loudly(tmp_path):
    root = _build(tmp_path / "ds")
    (root / "train" / "real" / "broken.png").write_bytes(b"not an image")
    layout = data.discover_dataset(root)
    with pytest.raises(data.UnreadableImagesError):
        data.build_manifest(layout, None, num_workers=1)


def _records_with_duplicate(tmp_path: Path, dup_label_conflict: bool = False):
    root = tmp_path / "ds"
    files = _synthetic_files(root)
    # copy a train real image into test/real (cross-split duplicate) and val/real (second one)
    src = files[("train", "real")][0]
    (root / "test" / "real" / "dup_of_train.png").write_bytes(src.read_bytes())
    (root / "train" / "real" / "dup_within_train.png").write_bytes(src.read_bytes())
    if dup_label_conflict:
        (root / "valid" / "fake" / "conflict.png").write_bytes(src.read_bytes())
    layout = data.discover_dataset(root)
    return data.build_manifest(layout, None, num_workers=1)


def test_dedup_priority_test_over_val_over_train_and_zero_overlap(tmp_path):
    records = _records_with_duplicate(tmp_path)
    kept, report = data.dedup_manifest(records)
    assert report["n_input"] == len(records) == 20
    assert report["n_excluded"] == 2 and report["n_kept"] == 18
    by_path = {e["rel_path"]: e for e in report["exclusions"]}
    assert set(by_path) == {"train/real/img_0.png", "train/real/dup_within_train.png"}
    assert all(e["kept_split"] == "test" and e["kept_rel_path"] == "test/real/dup_of_train.png"
               for e in by_path.values())
    assert report["exclusions_by_reason"] == {"duplicate_of_higher_priority_split": 2}
    # zero hash overlap across splits, every hash once
    per_split = {s: {r.hash for r in kept if r.split == s} for s in ("train", "val", "test")}
    assert not (per_split["train"] & per_split["val"] or per_split["train"] & per_split["test"]
                or per_split["val"] & per_split["test"])
    assert len({r.hash for r in kept}) == len(kept)
    assert report["cross_split_hash_overlap"] == 0


def test_dedup_within_split_keeps_lexicographically_first(tmp_path):
    root = _build(tmp_path / "ds")
    src = root / "valid" / "fake" / "img_1.png"
    (root / "valid" / "fake" / "aaa_copy.png").write_bytes(src.read_bytes())
    layout = data.discover_dataset(root)
    kept, report = data.dedup_manifest(data.build_manifest(layout, None, num_workers=1))
    assert report["exclusions"][0]["rel_path"] == "valid/fake/img_1.png"
    assert report["exclusions"][0]["reason"] == "duplicate_within_split"
    assert "valid/fake/aaa_copy.png" in {r.rel_path for r in kept}


def test_dedup_conflicting_labels_fail(tmp_path):
    records = _records_with_duplicate(tmp_path, dup_label_conflict=True)
    with pytest.raises(ConflictingLabelError) as exc:
        data.dedup_manifest(records)
    assert exc.value.report["n_conflicting_hashes"] == 1


# --------------------------------------------------------------------------- #
# Subsets
# --------------------------------------------------------------------------- #

SMALL_SIZES = dict(pool_size=200, feature_size=100, val_size=60, val_corrupted_size=30, test_size=40)


def _fake_records(n_train=300, n_val=100, n_test=60) -> list[ImageRecord]:
    recs = []
    counts = {"train": n_train, "val": n_val, "test": n_test}
    for split, n in counts.items():
        for label, cls in ((0, "real"), (1, "fake")):
            for i in range(n):
                rel = f"{split}/{cls}/{i:05d}.png"
                recs.append(ImageRecord(f"/x/{rel}", rel, split, label, 256, 256, f"{split}{cls}{i}"))
    return recs


def _balanced(recs):
    return sum(r.label for r in recs) * 2 == len(recs)


def test_subsets_balanced_in_right_split_and_nested():
    recs = data.canonical_order(_fake_records())
    sub = data.make_subsets(recs, seed=42, out_path=None, **SMALL_SIZES)
    idx = sub["subsets"]
    assert {k: len(v) for k, v in idx.items()} == {
        "pool": 200, "feature": 100, "val_s": 60, "val_s_corrupted": 30, "test_s": 40}
    for name, split in [("pool", "train"), ("feature", "train"), ("val_s", "val"),
                        ("val_s_corrupted", "val"), ("test_s", "test")]:
        chosen = [recs[i] for i in idx[name]]
        assert all(r.split == split for r in chosen), name
        assert _balanced(chosen), name
        assert len(set(idx[name])) == len(idx[name]), name
    assert set(idx["feature"]) <= set(idx["pool"])
    assert set(idx["val_s_corrupted"]) <= set(idx["val_s"])
    assert sub["class_balance"]["pool"] == {"real": 100, "fake": 100}


def test_subsets_reproducible_from_seed_and_vary_with_seed():
    recs = _fake_records()
    a = data.make_subsets(recs, seed=42, out_path=None, **SMALL_SIZES)
    b = data.make_subsets(list(reversed(recs)), seed=42, out_path=None, **SMALL_SIZES)  # input order irrelevant
    assert a["subsets"] == b["subsets"]
    assert a["manifest_hash"] == b["manifest_hash"]
    c = data.make_subsets(recs, seed=43, out_path=None, **SMALL_SIZES)
    assert c["subsets"]["pool"] != a["subsets"]["pool"]


def test_subsets_strict_sizes_and_test_uses_largest_balanced():
    recs = _fake_records(n_test=15)  # fewer than the 20 per class requested for test_s
    sub = data.make_subsets(recs, seed=42, out_path=None, **SMALL_SIZES)
    assert sub["actual"]["test_s"] == 30  # 15 per class: largest balanced size
    assert sub["requested"]["test_s"] == 40
    with pytest.raises(ValueError):
        data.make_subsets(_fake_records(n_train=50), seed=42, out_path=None, **SMALL_SIZES)  # pool too big
    with pytest.raises(ValueError):
        data.make_subsets(recs, seed=42, out_path=None, **{**SMALL_SIZES, "val_size": 61})  # odd size


def test_subsets_roundtrip_and_hash_binding(tmp_path):
    recs = _fake_records()
    path = tmp_path / "subsets.json"
    data.make_subsets(recs, seed=42, out_path=path, **SMALL_SIZES)
    loaded = data.load_subsets(path, recs)
    assert len(loaded["pool"]) == 200 and all(isinstance(r, ImageRecord) for r in loaded["pool"])
    with pytest.raises(ValueError):
        data.load_subsets(path, recs[:-2])  # manifest changed -> hash mismatch


# --------------------------------------------------------------------------- #
# Crop policy and dataset object
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("h,w,expected", [(256, 256, True), (224, 224, True), (288, 288, True),
                                          (289, 256, False), (223, 256, False), (512, 512, False)])
def test_native_like_policy(h, w, expected):
    assert data.is_native_like(h, w) is expected


def test_eval_crop_is_center_crop_without_resize():
    img = textured_image(7, 256)
    out = data.center_crop(img)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert np.array_equal(out, img[16:240, 16:240])  # pixels untouched: crop only


def test_non_native_image_is_resized_on_short_side_then_cropped():
    img = textured_image(7, 512)
    out = data.center_crop(img)
    assert out.shape == (224, 224, 3)
    assert not np.array_equal(out, img[144:368, 144:368])  # was resized, not cropped natively


def test_random_crop_is_native_crop_and_varies():
    img = textured_image(9, 256)
    crops = {tuple(data.random_crop(img, np.random.default_rng(s)).ravel()[:30]) for s in range(20)}
    assert len(crops) > 1
    rng = np.random.default_rng(0)
    c = data.random_crop(img, rng)
    assert any(np.array_equal(c, img[t:t + 224, l:l + 224]) for t in range(33) for l in range(33))


def test_image_dataset_is_picklable_label_aware_and_deterministic(tmp_path):
    from dinomac import corruptions as C

    paths, labels = [], []
    for i in range(4):
        p = tmp_path / f"{i}.png"
        write_image(p, textured_image(i, 256))
        paths.append(str(p))
        labels.append(i % 2)
    ds = data.ImageDataset(paths, labels, train=True, corruption=C.training_corruption_sampler, seed=5)
    clone = pickle.loads(pickle.dumps(ds))  # DataLoader workers on Windows need this
    a, la = ds[(2, 0)]
    b, lb = clone[(2, 0)]
    assert a.shape == (224, 224, 3) and a.dtype == np.uint8 and la == lb == 0
    assert np.array_equal(a, b)  # function of (seed, epoch, index) only
    assert not np.array_equal(ds[(2, 0)][0], ds[(2, 1)][0])  # a different epoch gives a different view
    ev = data.ImageDataset(paths, labels, train=False)
    assert np.array_equal(ev[1][0], data.center_crop(data.load_rgb(paths[1])))


def test_training_corruption_is_applied_to_the_native_image_before_the_crop(tmp_path):
    p = tmp_path / "a.png"
    write_image(p, textured_image(1, 256))
    seen_shapes = []

    def spy(img, rng):
        seen_shapes.append(img.shape)
        return img, ()

    ds = data.ImageDataset([str(p)], [0], train=True, corruption=spy)
    out, _ = ds[0]
    assert seen_shapes == [(256, 256, 3)] and out.shape == (224, 224, 3)


# --------------------------------------------------------------------------- #
# Real audit products (phase 1 gate; fail until `python -m dinomac audit` has run)
# --------------------------------------------------------------------------- #

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def audit_products():
    for name in ("manifest_dedup.csv", "audit.json", "subsets.json"):
        assert (DATA_DIR / name).is_file(), f"data/{name} missing: run `python -m dinomac audit` (phase 1)"
    kept = data.load_manifest(DATA_DIR / "manifest_dedup.csv")
    audit = json.loads((DATA_DIR / "audit.json").read_text(encoding="utf-8"))
    subsets = json.loads((DATA_DIR / "subsets.json").read_text(encoding="utf-8"))
    return kept, audit, subsets


def test_audit_counts_consistent(audit_products):
    kept, audit, _ = audit_products
    assert audit["status"] == "ok"
    dd = audit["dedup"]
    raw_total = sum(sum(c.values()) for c in audit["raw_counts"].values())
    assert dd["n_input"] == raw_total
    assert dd["n_kept"] == len(kept) == raw_total - dd["n_excluded"]
    assert dd["n_excluded"] == len(dd["exclusions"])
    assert dd["kept_counts"] == data.count_by_split_class(kept)
    assert dd["raw_counts"] == audit["raw_counts"]
    sizes = audit["native_size_distribution"]
    assert sum(sum(v.values()) for v in sizes.values()) == raw_total
    assert audit["dedup_manifest_hash"] == data.manifest_hash(kept)


def test_audit_zero_hash_overlap_across_splits(audit_products):
    kept, audit, _ = audit_products
    assert audit["dedup"]["cross_split_hash_overlap"] == 0
    assert audit["dedup"]["n_conflicting_hashes"] == 0
    split_of: dict[str, str] = {}
    for r in kept:
        assert split_of.setdefault(r.hash, r.split) == r.split, f"hash shared across splits: {r.rel_path}"
    assert len(split_of) == len(kept)  # no duplicate anywhere


def test_audit_subsets_balanced_bound_to_manifest_and_reproducible(audit_products):
    kept, audit, stored = audit_products
    assert stored["manifest_hash"] == data.manifest_hash(kept)
    recs = data.canonical_order(kept)
    for name, idx in stored["subsets"].items():
        chosen = [recs[i] for i in idx]
        assert _balanced(chosen), name
    again = data.make_subsets(kept, seed=stored["seed"], out_path=None, **{
        "pool_size": stored["requested"]["pool"], "feature_size": stored["requested"]["feature"],
        "val_size": stored["requested"]["val_s"], "val_corrupted_size": stored["requested"]["val_s_corrupted"],
        "test_size": stored["requested"]["test_s"]})
    assert again["subsets"] == stored["subsets"]
    # no test image is in the training pool and vice versa
    pool_hashes = {recs[i].hash for i in stored["subsets"]["pool"]}
    test_hashes = {recs[i].hash for i in stored["subsets"]["test_s"]}
    assert not pool_hashes & test_hashes
