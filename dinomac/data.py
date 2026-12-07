"""Data audit, subsets, datasets and materialized evaluation sets for DINO-MAC Lite.

Dataset layout (decided from the actual disk, see DECISIONS.md)::

    Dataset/{Train,Validation,Test}/{Real,Fake}

``discover_dataset`` finds the split root wherever it is (the root itself or up
to three levels below it) and logs the decision. Split and class folder names
are parsed case-insensitively; ambiguous or duplicate names raise.

Labels: Fake = 1, Real = 0. Canonical split names: ``train``, ``val``, ``test``.

Locations:
* manifests / audit / subsets: ``<project>/data``
* large materialized arrays: ``$DINOMAC_CACHE`` (default ``C:/MSA2_cache``)

Pixel hash: sha256 over ``b"{H}x{W}:" + decoded RGB uint8 bytes`` (the shape
prefix prevents collisions between different shapes with identical bytes).

NOTE (Windows): the multi-process helpers use ``spawn``; call them from a
module guarded by ``if __name__ == "__main__":``.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
from PIL import Image

from . import corruptions as C

try:  # progress bars are optional
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

log = logging.getLogger("dinomac.data")

# --------------------------------------------------------------------------- #
# Constants and paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CACHE = "C:/MSA2_cache"
CACHE_ENV = "DINOMAC_CACHE"

SEED = 42
CROP_SIZE = 224
LABELS = {"real": 0, "fake": 1}  # Fake = 1, Real = 0
SPLIT_ORDER = ("train", "val", "test")
SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}  # lower value wins when deduplicating
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})

# Subset sizes (balanced)
POOL_SIZE = 40_000
FEATURE_SIZE = 20_000
VAL_S_SIZE = 6_000
VAL_S_CORRUPTED_SIZE = 3_000
TEST_S_SIZE = 4_000

# Evaluation sets that are materialized: name -> (subset name, conditions)
EVAL_SETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "val_s_corrupted": ("val_s_corrupted", tuple(C.VAL_CORRUPTED_CONDITIONS)),
    "test_s": ("test_s", tuple(C.ALL_EVAL_CONDITIONS)),
}


def get_cache_dir() -> Path:
    """Large-array cache root: ``$DINOMAC_CACHE`` or ``C:/MSA2_cache``."""
    return Path(os.environ.get(CACHE_ENV, DEFAULT_CACHE))


def materialized_dir(cache_dir: Path | None = None) -> Path:
    return (Path(cache_dir) if cache_dir is not None else get_cache_dir()) / "materialized"


def _progress(it: Iterable, total: int | None, desc: str):
    if tqdm is None:
        return it
    return tqdm(it, total=total, desc=desc, unit="img", mininterval=2.0)


# --------------------------------------------------------------------------- #
# Name parsing
# --------------------------------------------------------------------------- #

class UnknownNameError(ValueError):
    """A folder name matches no known split/class."""


class AmbiguousNameError(ValueError):
    """A folder name (or set of folder names) maps to more than one split/class."""


class ConflictingLabelError(ValueError):
    """The same decoded pixels appear under different labels."""

    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report or {}


class UnreadableImagesError(RuntimeError):
    def __init__(self, failures: list[tuple[str, str]]):
        super().__init__(
            f"{len(failures)} unreadable image(s); first: {failures[0] if failures else None}"
        )
        self.failures = failures


_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "valid": "val",
    "val": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}
_CLASS_ALIASES = {"real": "real", "fake": "fake"}


def _canonical(name: str, aliases: dict[str, str], kind: str) -> str:
    tokens = [t for t in re.split(r"[^a-z]+", name.strip().lower()) if t]
    hits = {aliases[t] for t in tokens if t in aliases}
    if len(hits) == 1:
        return next(iter(hits))
    if len(hits) > 1:
        raise AmbiguousNameError(f"ambiguous {kind} name {name!r}: matches {sorted(hits)}")
    raise UnknownNameError(f"unrecognized {kind} name {name!r}")


def parse_split_name(name: str) -> str:
    """Map a folder name to ``train``/``val``/``test`` (case-insensitive, strict)."""
    return _canonical(name, _SPLIT_ALIASES, "split")


def parse_class_name(name: str) -> str:
    """Map a folder name to ``real``/``fake`` (case-insensitive, strict)."""
    return _canonical(name, _CLASS_ALIASES, "class")


def class_to_label(class_name: str) -> int:
    return LABELS[parse_class_name(class_name)]


# --------------------------------------------------------------------------- #
# Dataset discovery
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DatasetLayout:
    requested_root: Path
    split_root: Path
    dirs: dict  # (split, class_name) -> Path

    @property
    def relocated(self) -> bool:
        return self.split_root != self.requested_root

    def to_dict(self) -> dict:
        return {
            "requested_root": self.requested_root.as_posix(),
            "split_root": self.split_root.as_posix(),
            "relocated": self.relocated,
            "dirs": {f"{s}/{c}": p.as_posix() for (s, c), p in sorted(self.dirs.items())},
        }


def _subdirs(d: Path) -> list[Path]:
    with os.scandir(d) as it:
        return sorted((Path(e.path) for e in it if e.is_dir()), key=lambda p: p.name.lower())


def _scan_split_dirs(d: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for child in _subdirs(d):
        try:
            canon = parse_split_name(child.name)
        except UnknownNameError:
            continue
        if canon in found:
            raise AmbiguousNameError(
                f"two folders map to split {canon!r} in {d}: {found[canon].name!r}, {child.name!r}"
            )
        found[canon] = child
    return found


def _scan_class_dirs(split_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for child in _subdirs(split_dir):
        try:
            canon = parse_class_name(child.name)
        except UnknownNameError:
            log.warning("ignoring unrecognized folder %s", child)
            continue
        if canon in found:
            raise AmbiguousNameError(
                f"two folders map to class {canon!r} in {split_dir}: "
                f"{found[canon].name!r}, {child.name!r}"
            )
        found[canon] = child
    return found


def _is_known_name(name: str) -> bool:
    for parser in (parse_split_name, parse_class_name):
        try:
            parser(name)
            return True
        except (UnknownNameError, AmbiguousNameError):
            continue
    return False


def _find_split_root(root: Path, max_depth: int = 3) -> Path:
    required = set(SPLIT_ORDER)
    level = [root]
    for _depth in range(max_depth + 1):
        hits: list[Path] = []
        nxt: list[Path] = []
        for d in level:
            found = _scan_split_dirs(d)
            if required <= set(found):
                hits.append(d)
            else:
                nxt.extend(c for c in _subdirs(d) if not _is_known_name(c.name))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise AmbiguousNameError(
                "multiple candidate dataset roots at the same depth: "
                + ", ".join(h.as_posix() for h in hits)
            )
        level = nxt
    raise FileNotFoundError(
        f"no folder containing train/valid|validation/test sub-folders found under {root} "
        f"(searched {max_depth} levels deep)"
    )


def discover_dataset(root: str | os.PathLike) -> DatasetLayout:
    """Locate ``{train,valid|validation,test}/{real,fake}`` under ``root``.

    Logs the layout decision. Fails on ambiguous/duplicate names or missing folders.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")
    split_root = _find_split_root(root)
    dirs: dict[tuple[str, str], Path] = {}
    for split, split_dir in _scan_split_dirs(split_root).items():
        classes = _scan_class_dirs(split_dir)
        missing = set(LABELS) - set(classes)
        if missing:
            raise FileNotFoundError(f"{split_dir} is missing class folder(s): {sorted(missing)}")
        for cname, cdir in classes.items():
            dirs[(split, cname)] = cdir
    layout = DatasetLayout(root, split_root, dirs)
    log.info(
        "DATASET LAYOUT DECISION: requested root=%s, split root=%s (relocated=%s); folders: %s",
        layout.requested_root,
        layout.split_root,
        layout.relocated,
        {f"{s}/{c}": p.name for (s, c), p in sorted(layout.dirs.items())},
    )
    return layout


def iter_image_files(directory: Path) -> Iterator[Path]:
    """Yield image files below ``directory`` in deterministic (sorted) order."""
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames.sort()
        for fn in sorted(filenames):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTENSIONS:
                yield Path(dirpath) / fn


# --------------------------------------------------------------------------- #
# Hash helpers
# --------------------------------------------------------------------------- #

def pixel_sha256(rgb: np.ndarray) -> str:
    """sha256 of decoded RGB pixels (uint8 HWC), prefixed with the shape."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 [H,W,3], got {rgb.dtype} {rgb.shape}")
    h = hashlib.sha256()
    h.update(f"{rgb.shape[0]}x{rgb.shape[1]}:".encode("ascii"))
    h.update(np.ascontiguousarray(rgb).data)
    return h.hexdigest()


def file_sha256(path: str | os.PathLike, chunk_bytes: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_bytes)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def array_sha256(arr: np.ndarray, chunk_rows: int = 256) -> str:
    """sha256 of an array's raw C-order bytes (streams over axis 0; safe for memmaps)."""
    h = hashlib.sha256()
    for start in range(0, len(arr), chunk_rows):
        h.update(np.ascontiguousarray(arr[start : start + chunk_rows]).data)
    return h.hexdigest()


def hashes_stable(hash_fn: Callable[..., str], *args: Any, repeats: int = 2) -> bool:
    """True if ``hash_fn(*args)`` returns the same value on ``repeats`` calls."""
    values = {hash_fn(*args) for _ in range(max(2, repeats))}
    return len(values) == 1


def _json_dump_atomic(obj: Any, path: Path, **kwargs: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, **kwargs)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #

@dataclass(frozen=True, slots=True)
class ImageRecord:
    path: str  # absolute, posix separators
    rel_path: str  # relative to the requested dataset root, posix
    split: str  # train | val | test
    label: int  # fake=1, real=0
    width: int
    height: int
    hash: str  # pixel_sha256


MANIFEST_COLUMNS = ("path", "rel_path", "split", "label", "width", "height", "hash")


def _canonical_key(r: ImageRecord) -> tuple:
    return (SPLIT_ORDER.index(r.split), r.label, r.rel_path)


def canonical_order(records: Iterable[ImageRecord]) -> list[ImageRecord]:
    """Sort by (split, label, rel_path). Subset indices refer to this order."""
    return sorted(records, key=_canonical_key)


def manifest_hash(records: Iterable[ImageRecord]) -> str:
    """Order-insensitive, machine-independent hash of a manifest (uses ``rel_path``)."""
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: r.rel_path):
        h.update(f"{r.rel_path}\t{r.split}\t{r.label}\t{r.width}\t{r.height}\t{r.hash}\n".encode())
    return h.hexdigest()


def save_manifest(records: Iterable[ImageRecord], path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(MANIFEST_COLUMNS)
        for r in canonical_order(records):
            w.writerow([r.path, r.rel_path, r.split, r.label, r.width, r.height, r.hash])
    os.replace(tmp, path)
    return path


def load_manifest(path: str | os.PathLike) -> list[ImageRecord]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError(f"unexpected manifest columns: {reader.fieldnames}")
        return [
            ImageRecord(
                row["path"],
                row["rel_path"],
                row["split"],
                int(row["label"]),
                int(row["width"]),
                int(row["height"]),
                row["hash"],
            )
            for row in reader
        ]


def load_rgb(path: str | os.PathLike) -> np.ndarray:
    """Decode an image file to uint8 RGB [H, W, 3]."""
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def _hash_one(path_str: str) -> tuple[str, int, int, str] | tuple[str, str]:
    try:
        arr = load_rgb(path_str)
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        return (path_str, f"{type(e).__name__}: {e}")
    return (path_str, int(arr.shape[1]), int(arr.shape[0]), pixel_sha256(arr))


def _default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def build_manifest(
    layout: DatasetLayout,
    out_path: str | os.PathLike | None = DATA_DIR / "manifest.csv",
    num_workers: int | None = None,
    max_per_group: int | None = None,
) -> list[ImageRecord]:
    """Decode every image to RGB, hash pixels, and write ``manifest.csv``.

    ``max_per_group`` (debug only) keeps the first N files per (split, class).
    Raises ``UnreadableImagesError`` if any file cannot be decoded.
    """
    if max_per_group is not None:
        log.warning("max_per_group=%d set: manifest is a DEBUG subset", max_per_group)
    jobs: list[tuple[str, str, int]] = []  # (abs path, split, label)
    for (split, cname), cdir in sorted(layout.dirs.items()):
        files = iter_image_files(cdir)
        if max_per_group is not None:
            files = itertools.islice(files, max_per_group)
        for p in files:
            jobs.append((p.as_posix(), split, LABELS[cname]))
    if not jobs:
        raise FileNotFoundError(f"no image files found under {layout.split_root}")
    log.info("hashing %d images", len(jobs))

    workers = _default_workers() if num_workers is None else num_workers
    paths = [j[0] for j in jobs]
    if workers <= 1:
        results: Iterable = map(_hash_one, paths)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_hash_one, paths, chunksize=64)
    root = layout.requested_root
    records: list[ImageRecord] = []
    failures: list[tuple[str, str]] = []
    try:
        for (path_str, split, label), res in zip(jobs, _progress(results, len(jobs), "hash")):
            if len(res) == 2:
                failures.append((res[0], res[1]))
                continue
            _, w, h, digest = res
            rel = Path(path_str).relative_to(root).as_posix()
            records.append(ImageRecord(path_str, rel, split, label, w, h, digest))
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    if failures:
        raise UnreadableImagesError(failures)
    records = canonical_order(records)
    if out_path is not None:
        save_manifest(records, out_path)
        log.info("wrote manifest %s (%d rows)", out_path, len(records))
    return records


# --------------------------------------------------------------------------- #
# Dedup + audit
# --------------------------------------------------------------------------- #

def count_by_split_class(records: Iterable[ImageRecord]) -> dict[str, dict[str, int]]:
    out = {s: {"real": 0, "fake": 0} for s in SPLIT_ORDER}
    for r in records:
        out[r.split]["fake" if r.label == 1 else "real"] += 1
    return out


def size_distribution(records: Iterable[ImageRecord]) -> dict[str, dict[str, int]]:
    """Native size distribution per split: ``{"split": {"WxH": count}}``."""
    out: dict[str, Counter] = {s: Counter() for s in SPLIT_ORDER}
    for r in records:
        out[r.split][f"{r.width}x{r.height}"] += 1
    return {s: dict(c.most_common()) for s, c in out.items()}


def dedup_manifest(records: Sequence[ImageRecord]) -> tuple[list[ImageRecord], dict]:
    """Remove duplicate images by pixel hash. Priority: test > val > train.

    Within one split the lexicographically first ``rel_path`` is kept. Raises
    ``ConflictingLabelError`` (with ``.report``) if one hash carries two labels.
    Returns ``(kept_records_in_canonical_order, report)``.
    """
    groups: dict[str, list[ImageRecord]] = {}
    for r in records:
        groups.setdefault(r.hash, []).append(r)

    conflicts = []
    exclusions = []
    kept: list[ImageRecord] = []
    for digest, members in groups.items():
        labels = {m.label for m in members}
        if len(labels) > 1:
            conflicts.append(
                {
                    "hash": digest,
                    "members": [(m.rel_path, m.split, m.label) for m in sorted(members, key=lambda m: m.rel_path)],
                }
            )
            continue
        members = sorted(members, key=lambda m: (SPLIT_PRIORITY[m.split], m.rel_path))
        keeper = members[0]
        kept.append(keeper)
        for m in members[1:]:
            reason = "duplicate_within_split" if m.split == keeper.split else "duplicate_of_higher_priority_split"
            exclusions.append(
                {
                    "rel_path": m.rel_path,
                    "split": m.split,
                    "label": m.label,
                    "hash": digest,
                    "kept_rel_path": keeper.rel_path,
                    "kept_split": keeper.split,
                    "reason": reason,
                }
            )

    exclusions.sort(key=lambda e: e["rel_path"])
    report = {
        "n_input": len(records),
        "n_kept": len(kept),
        "n_excluded": len(exclusions),
        "n_conflicting_hashes": len(conflicts),
        "exclusions_by_reason": dict(Counter(e["reason"] for e in exclusions)),
        "exclusions_by_split": dict(Counter(e["split"] for e in exclusions)),
        "raw_counts": count_by_split_class(records),
        "exclusions": exclusions,
        "conflicts": conflicts,
    }
    if conflicts:
        raise ConflictingLabelError(
            f"{len(conflicts)} pixel hash(es) appear with conflicting labels "
            f"(first: {conflicts[0]['members'][:3]})",
            report,
        )
    kept = canonical_order(kept)
    report["kept_counts"] = count_by_split_class(kept)

    # Post-condition: zero hash overlap across splits.
    seen: dict[str, str] = {}
    for r in kept:
        if r.hash in seen:
            raise AssertionError(f"dedup left duplicate hash {r.hash} ({seen[r.hash]}, {r.split})")
        seen[r.hash] = r.split
    report["cross_split_hash_overlap"] = 0
    return kept, report


# --------------------------------------------------------------------------- #
# Subsets
# --------------------------------------------------------------------------- #

def _balanced_pick(
    candidates_by_label: dict[int, list[int]],
    n_total: int,
    rng: np.random.Generator,
    strict: bool,
    name: str,
) -> list[int]:
    if n_total % 2:
        raise ValueError(f"{name}: balanced size must be even, got {n_total}")
    per = n_total // 2
    avail = min(len(candidates_by_label[0]), len(candidates_by_label[1]))
    if avail < per:
        if strict:
            raise ValueError(f"{name}: need {per} per class, only {avail} available")
        log.warning("%s: requested %d per class, using largest balanced size %d", name, per, avail)
        per = avail
    chosen: list[int] = []
    for lab in (0, 1):
        pool = np.asarray(candidates_by_label[lab], dtype=np.int64)
        chosen.extend(rng.choice(pool, size=per, replace=False).tolist())
    return sorted(chosen)


def _by_label(indices: Iterable[int], recs: Sequence[ImageRecord]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {0: [], 1: []}
    for i in indices:
        out[recs[i].label].append(i)
    return out


def make_subsets(
    records: Sequence[ImageRecord],
    seed: int = SEED,
    out_path: str | os.PathLike | None = DATA_DIR / "subsets.json",
    pool_size: int = POOL_SIZE,
    feature_size: int = FEATURE_SIZE,
    val_size: int = VAL_S_SIZE,
    val_corrupted_size: int = VAL_S_CORRUPTED_SIZE,
    test_size: int = TEST_S_SIZE,
) -> dict:
    """Create the balanced subsets and save indices to ``subsets.json``.

    Indices refer to ``canonical_order(records)``; ``manifest_hash`` of the input
    is stored so loading can verify the manifest is unchanged.

    * pool (train, balanced), feature (subset of pool), val_s (val, balanced),
      val_s_corrupted (subset of val_s), test_s (test, balanced, largest available).
    """
    recs = canonical_order(records)
    train_idx = [i for i, r in enumerate(recs) if r.split == "train"]
    val_idx = [i for i, r in enumerate(recs) if r.split == "val"]
    test_idx = [i for i, r in enumerate(recs) if r.split == "test"]

    def rng_for(k: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([int(seed), k]))

    pool = _balanced_pick(_by_label(train_idx, recs), pool_size, rng_for(1), True, "pool")
    feature = _balanced_pick(_by_label(pool, recs), feature_size, rng_for(2), True, "feature")
    val_s = _balanced_pick(_by_label(val_idx, recs), val_size, rng_for(3), True, "val_s")
    val_c = _balanced_pick(_by_label(val_s, recs), val_corrupted_size, rng_for(4), True, "val_s_corrupted")
    test_s = _balanced_pick(_by_label(test_idx, recs), test_size, rng_for(5), False, "test_s")

    subsets = {
        "pool": pool,
        "feature": feature,
        "val_s": val_s,
        "val_s_corrupted": val_c,
        "test_s": test_s,
    }
    assert set(feature) <= set(pool) and set(val_c) <= set(val_s)
    expected_split = {"pool": "train", "feature": "train", "val_s": "val", "val_s_corrupted": "val", "test_s": "test"}
    for name, idx in subsets.items():
        assert all(recs[i].split == expected_split[name] for i in idx), name

    result = {
        "version": 1,
        "seed": int(seed),
        "manifest_hash": manifest_hash(recs),
        "index_order": "canonical_order: (split train<val<test, label, rel_path)",
        "requested": {
            "pool": pool_size,
            "feature": feature_size,
            "val_s": val_size,
            "val_s_corrupted": val_corrupted_size,
            "test_s": test_size,
        },
        "actual": {k: len(v) for k, v in subsets.items()},
        "class_balance": {
            k: {"real": sum(recs[i].label == 0 for i in v), "fake": sum(recs[i].label == 1 for i in v)}
            for k, v in subsets.items()
        },
        "subsets": subsets,
    }
    if out_path is not None:
        _json_dump_atomic(result, Path(out_path), separators=(",", ":"))
        log.info("wrote %s", out_path)
    return result


def load_subsets(
    path: str | os.PathLike,
    records: Sequence[ImageRecord],
    check_hash: bool = True,
) -> dict[str, list[ImageRecord]]:
    """Load ``subsets.json`` and resolve indices to records."""
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    recs = canonical_order(records)
    if check_hash and meta["manifest_hash"] != manifest_hash(recs):
        raise ValueError("subsets.json was built from a different manifest (hash mismatch)")
    return {name: [recs[i] for i in idx] for name, idx in meta["subsets"].items()}


# --------------------------------------------------------------------------- #
# Crop pipelines
# --------------------------------------------------------------------------- #

def is_native_like(height: int, width: int, size: int = CROP_SIZE) -> bool:
    """True if both sides are in [size, size+64] (i.e. ~256 for 224 crops): crop, no resize."""
    return size <= height <= size + 64 and size <= width <= size + 64


def _resize_short_side(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    short = min(h, w)
    if short == size:
        return img
    scale = size / short
    new_w, new_h = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
    return np.array(
        Image.fromarray(np.ascontiguousarray(img)).resize((new_w, new_h), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )


def _prepare(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    return img if is_native_like(h, w, size) else _resize_short_side(img, size)


def center_crop(img: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Eval pipeline: center ``size`` crop; short-side resize first unless native-like."""
    img = _prepare(img, size)
    h, w = img.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return np.ascontiguousarray(img[top : top + size, left : left + size])


def random_crop(img: np.ndarray, rng: np.random.Generator, size: int = CROP_SIZE) -> np.ndarray:
    """Train pipeline: random ``size`` crop; short-side resize first unless native-like."""
    img = _prepare(img, size)
    h, w = img.shape[:2]
    top = int(rng.integers(0, h - size + 1))
    left = int(rng.integers(0, w - size + 1))
    return np.ascontiguousarray(img[top : top + size, left : left + size])


# Aliases used by the spec wording.
eval_crop = center_crop
train_crop = random_crop


class ImageDataset:
    """Map-style dataset that holds only paths and labels (cheap to pickle).

    ``corruption`` must be a module-level callable ``(image, rng) -> (image, info)``
    (e.g. ``corruptions.training_corruption_sampler``); it never sees labels and is
    applied only in train mode, to the full native image before the crop.

    Randomness is a function of ``(seed, epoch, index)``. With persistent DataLoader
    workers, pass keys ``(index, epoch)`` (e.g. via a sampler) instead of mutating
    ``epoch``; plain integer keys use ``self.epoch``.
    Items are ``(uint8 [H, W, 3] ndarray, int label)``.
    """

    def __init__(
        self,
        paths: Sequence[str],
        labels: Sequence[int],
        train: bool = False,
        size: int = CROP_SIZE,
        corruption: Callable[[np.ndarray, np.random.Generator], tuple] | None = None,
        hflip: bool | None = None,
        seed: int = SEED,
    ):
        if len(paths) != len(labels):
            raise ValueError("paths and labels must have equal length")
        self.paths = tuple(str(p) for p in paths)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.train = bool(train)
        self.size = int(size)
        self.corruption = corruption
        self.hflip = self.train if hflip is None else bool(hflip)
        self.seed = int(seed)
        self.epoch = 0

    @classmethod
    def from_records(cls, records: Sequence[ImageRecord], **kwargs: Any) -> "ImageDataset":
        return cls([r.path for r in records], [r.label for r in records], **kwargs)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, key: int | tuple[int, int]) -> tuple[np.ndarray, int]:
        idx, epoch = key if isinstance(key, tuple) else (key, self.epoch)
        idx = int(idx)
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        img = load_rgb(self.paths[idx])
        if self.train:
            rng = np.random.default_rng([self.seed, int(epoch), idx])
            if self.corruption is not None:
                img = self.corruption(img, rng)[0]
            img = random_crop(img, rng, self.size)
            if self.hflip and rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
        else:
            img = center_crop(img, self.size)
        return img, int(self.labels[idx])


# --------------------------------------------------------------------------- #
# Materialized evaluation sets
# --------------------------------------------------------------------------- #

def render_eval_image(
    path: str | os.PathLike, image_hash: str, condition: str, size: int = CROP_SIZE
) -> np.ndarray:
    """Corrupt the full native image (seed from hash+condition), then center-crop."""
    native = load_rgb(path)
    corrupted = C.apply_condition(condition, native, C.condition_seed(image_hash, condition))
    return center_crop(corrupted, size)


def _render_chunk(args: tuple) -> np.ndarray:
    items, conditions, size = args  # items: [(path, hash), ...]
    out = np.empty((len(conditions), len(items), size, size, 3), dtype=np.uint8)
    for j, (path, digest) in enumerate(items):
        native = load_rgb(path)
        for c, cond in enumerate(conditions):
            corrupted = C.apply_condition(cond, native, C.condition_seed(digest, cond))
            out[c, j] = center_crop(corrupted, size)
    return out


def _iter_chunks(tasks: list[tuple], num_workers: int) -> Iterator[np.ndarray]:
    if num_workers <= 1:
        for t in tasks:
            yield _render_chunk(t)
        return
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        it = iter(tasks)
        pending: deque = deque(ex.submit(_render_chunk, t) for t in itertools.islice(it, num_workers * 2))
        while pending:
            result = pending.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(ex.submit(_render_chunk, nxt))
            yield result


def _order_hash(records: Sequence[ImageRecord]) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(f"{r.rel_path}\t{r.label}\t{r.hash}\n".encode())
    return h.hexdigest()


def _array_name(set_name: str, condition: str) -> str:
    return f"{set_name}__{condition}"


def _load_index(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"version": 1, "arrays": {}, "sets": {}}


def _array_valid(entry: dict | None, mat_dir: Path, order_hash: str, n: int, size: int) -> bool:
    if entry is None or entry.get("order_hash") != order_hash:
        return False
    f = mat_dir / entry["file"]
    expected_bytes = n * size * size * 3
    if not f.exists() or f.stat().st_size < expected_bytes:
        return False
    arr = np.load(f, mmap_mode="r")
    try:
        if tuple(arr.shape) != (n, size, size, 3) or arr.dtype != np.uint8:
            return False
        return array_sha256(arr) == entry["sha256"]
    finally:
        del arr


def materialize_eval_sets(
    subsets: dict[str, Sequence[ImageRecord]],
    manifest_sha: str,
    cache_dir: str | os.PathLike | None = None,
    sets: Sequence[str] | None = None,
    num_workers: int | None = None,
    chunk_images: int = 32,
    overwrite: bool = False,
    mirror_index_to: str | os.PathLike | None = DATA_DIR / "materialized" / "index.json",
    size: int = CROP_SIZE,
    min_free_margin_gb: float = 2.0,
) -> dict:
    """Write uint8 ``[N, size, size, 3]`` ``.npy`` memmaps for Val-S corrupted and Test-S.

    For each set, every image is decoded once and all pending conditions are written
    together. Per-image seeds are ``condition_seed(image_hash, condition)``. Array
    sha256 values go to ``<cache>/materialized/index.json`` (mirrored to
    ``data/materialized/index.json``). Existing valid arrays are reused; the run is
    resumable at array granularity.
    """
    mat_dir = materialized_dir(cache_dir)
    mat_dir.mkdir(parents=True, exist_ok=True)
    index_path = mat_dir / "index.json"
    index = _load_index(index_path)
    index.update({"version": 1, "manifest_hash": manifest_sha, "image_size": size})
    index.setdefault("arrays", {})
    index.setdefault("sets", {})
    workers = _default_workers() if num_workers is None else num_workers

    for set_name in (sets or list(EVAL_SETS)):
        subset_name, conditions = EVAL_SETS[set_name]
        records = list(subsets[subset_name])
        n = len(records)
        if n == 0:
            raise ValueError(f"subset {subset_name!r} is empty")
        order_hash = _order_hash(records)
        meta_file = f"{set_name}__meta.json"
        _json_dump_atomic(
            {
                "rel_paths": [r.rel_path for r in records],
                "labels": [r.label for r in records],
                "hashes": [r.hash for r in records],
            },
            mat_dir / meta_file,
            separators=(",", ":"),
        )
        index["sets"][set_name] = {
            "subset": subset_name,
            "n": n,
            "order_hash": order_hash,
            "meta_file": meta_file,
            "meta_sha256": file_sha256(mat_dir / meta_file),
            "conditions": list(conditions),
        }

        pending = []
        for cond in conditions:
            key = _array_name(set_name, cond)
            if not overwrite and _array_valid(index["arrays"].get(key), mat_dir, order_hash, n, size):
                log.info("reusing valid array %s", key)
            else:
                pending.append(cond)
        if not pending:
            continue

        need = len(pending) * n * size * size * 3
        free = shutil.disk_usage(mat_dir).free
        if free < need + min_free_margin_gb * (1 << 30):
            raise OSError(
                f"not enough disk space on {mat_dir.anchor or mat_dir}: need "
                f"{need / 2**30:.1f} GiB (+{min_free_margin_gb} GiB margin), free {free / 2**30:.1f} GiB"
            )
        log.info("materializing %s: %d images x %d conditions (%.1f GiB)", set_name, n, len(pending), need / 2**30)
        t0 = time.time()

        partials = {c: mat_dir / f"{_array_name(set_name, c)}.npy.partial" for c in pending}
        mms = {
            c: np.lib.format.open_memmap(partials[c], mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
            for c in pending
        }
        tasks = [
            ([(r.path, r.hash) for r in records[s : s + chunk_images]], tuple(pending), size)
            for s in range(0, n, chunk_images)
        ]
        start = 0
        try:
            for chunk in _progress(_iter_chunks(tasks, workers), len(tasks), set_name):
                m = chunk.shape[1]
                for ci, cond in enumerate(pending):
                    mms[cond][start : start + m] = chunk[ci]
                start += m
            if start != n:
                raise RuntimeError(f"{set_name}: wrote {start} of {n} images")
            for cond in pending:
                mms[cond].flush()
        finally:
            mms.clear()  # release memmaps so files can be renamed on Windows

        for cond in pending:
            key = _array_name(set_name, cond)
            final = mat_dir / f"{key}.npy"
            arr = np.load(partials[cond], mmap_mode="r")
            digest = array_sha256(arr)
            del arr
            os.replace(partials[cond], final)
            index["arrays"][key] = {
                "file": final.name,
                "set": set_name,
                "condition": cond,
                "n": n,
                "shape": [n, size, size, 3],
                "dtype": "uint8",
                "sha256": digest,
                "bytes": final.stat().st_size,
                "order_hash": order_hash,
            }
            _json_dump_atomic(index, index_path, indent=2, sort_keys=True)
        log.info("%s done in %.1fs", set_name, time.time() - t0)

    index["cache_dir"] = mat_dir.parent.as_posix()
    index["total_bytes"] = sum(a["bytes"] for a in index["arrays"].values())
    _json_dump_atomic(index, index_path, indent=2, sort_keys=True)
    if mirror_index_to is not None:
        _json_dump_atomic(index, Path(mirror_index_to), indent=2, sort_keys=True)
    log.info("materialized disk use: %.2f GiB in %s", index["total_bytes"] / 2**30, mat_dir)
    return index


def load_eval_array(set_name: str, condition: str, cache_dir: str | os.PathLike | None = None) -> np.ndarray:
    """Open a materialized array read-only as a memmap ``[N, 224, 224, 3]`` uint8."""
    return np.load(materialized_dir(cache_dir) / f"{_array_name(set_name, condition)}.npy", mmap_mode="r")


def verify_index(cache_dir: str | os.PathLike | None = None) -> list[str]:
    """Recompute sha256 of every indexed array; return keys that are missing or mismatched."""
    mat_dir = materialized_dir(cache_dir)
    index = _load_index(mat_dir / "index.json")
    bad = []
    for key, entry in sorted(index["arrays"].items()):
        f = mat_dir / entry["file"]
        if not f.exists():
            bad.append(key)
            continue
        arr = np.load(f, mmap_mode="r")
        ok = array_sha256(arr) == entry["sha256"]
        del arr
        if not ok:
            bad.append(key)
    return bad


def verify_sample_reproducible(
    subsets: dict[str, Sequence[ImageRecord]],
    set_name: str,
    condition: str,
    n_samples: int = 100,
    seed: int = 0,
    cache_dir: str | os.PathLike | None = None,
) -> list[int]:
    """Regenerate ``n_samples`` random images and compare bytes to the stored array.

    Returns the list of mismatching positions (empty means bit-exact reproduction).
    """
    subset_name, _ = EVAL_SETS[set_name]
    records = subsets[subset_name]
    arr = load_eval_array(set_name, condition, cache_dir)
    rng = np.random.default_rng(seed)
    picks = sorted(rng.choice(len(records), size=min(n_samples, len(records)), replace=False).tolist())
    mismatches = []
    for i in picks:
        r = records[i]
        fresh = render_eval_image(r.path, r.hash, condition, arr.shape[1])
        if not np.array_equal(fresh, arr[i]):
            mismatches.append(i)
    del arr
    return mismatches


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run_audit(
    root: str | os.PathLike,
    data_dir: str | os.PathLike = DATA_DIR,
    num_workers: int | None = None,
    max_per_group: int | None = None,
    seed: int = SEED,
    **subset_sizes: int,
) -> dict:
    """discover -> manifest -> dedup -> subsets; writes manifest.csv, manifest_dedup.csv,
    audit.json and subsets.json into ``data_dir``. Returns the audit dict."""
    data_dir = Path(data_dir)
    layout = discover_dataset(root)
    records = build_manifest(layout, data_dir / "manifest.csv", num_workers, max_per_group)

    audit: dict[str, Any] = {
        "layout": layout.to_dict(),
        "path_decision": (
            f"Split folders found under {layout.split_root.as_posix()} "
            f"(requested root {layout.requested_root.as_posix()})."
            if layout.relocated
            else "Split folders found directly under the dataset root."
        ),
        "label_map": LABELS,
        "split_names": "train, val (folder 'valid'/'validation'), test",
        "raw_counts": count_by_split_class(records),
        "native_size_distribution": size_distribution(records),
        "manifest_hash": manifest_hash(records),
        "debug_max_per_group": max_per_group,
    }
    n_native = sum(is_native_like(r.height, r.width) for r in records)
    audit["crop_policy"] = {
        "native_like_crop_only": n_native,
        "short_side_resize_then_crop": len(records) - n_native,
        "note": "any non-zero resize count is a deviation from 'crop, no resize' and must be logged",
    }
    audits_path = data_dir / "audit.json"
    try:
        kept, report = dedup_manifest(records)
    except ConflictingLabelError as e:
        audit["dedup"] = e.report
        audit["status"] = "failed: conflicting labels"
        _json_dump_atomic(audit, audits_path, indent=2)
        raise
    audit["dedup"] = report
    audit["status"] = "ok"
    save_manifest(kept, data_dir / "manifest_dedup.csv")
    audit["dedup_manifest_hash"] = manifest_hash(kept)
    subsets = make_subsets(kept, seed=seed, out_path=data_dir / "subsets.json", **subset_sizes)
    audit["subsets"] = {k: subsets[k] for k in ("seed", "requested", "actual", "class_balance")}
    _json_dump_atomic(audit, audits_path, indent=2)
    log.info("audit written to %s", audits_path)
    return audit
