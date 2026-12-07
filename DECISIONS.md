# DECISIONS

## 2026-11-28 — Dataset layout and materialization location

**Dataset layout.** The earlier `Dataset/real_vs_fake` copy (50k/50k train, 10k/10k
valid, 10k/10k test) was the wrong dataset and was replaced with the official
`Hemg/deepfake-and-real-images` split. The folders now sit directly in `Dataset/`:

```
Dataset/{Train,Validation,Test}/{Real,Fake}
```

Counts (190,335 `.jpg` files): Train 70,001 real / 70,001 fake, Validation 19,787 real /
19,641 fake, Test 5,413 real / 5,492 fake. `dataset_root` is `Dataset/`.
`dinomac.data.discover_dataset` finds the split root automatically (the root itself or up to
three levels below it), logs the decision (`DATASET LAYOUT DECISION: ...`) and records it in
`data/audit.json` under `layout` / `path_decision`. `Dataset/` is never modified.
No manifest, audit, or materialized arrays were built from the replaced copy.

Name parsing is case-insensitive and strict: `valid`, `val` and `validation` all map to the
canonical split `val`; `real`/`fake` map to classes. Two folders that map to the same
split/class, or one name matching several (e.g. `real_vs_fake`), raise `AmbiguousNameError`
instead of being guessed. Label convention: Fake = 1, Real = 0.

**Materialization location.** `D:` has only about 13.7 GB free, which is not enough for the
roughly 13 GB of Val-S-corrupted + Test-S arrays plus working space. Large arrays are therefore
written under `$DINOMAC_CACHE` (default `C:/MSA2_cache`, about 121 GB free), in
`<cache>/materialized/*.npy` with `index.json` (sha256 per array). Small artifacts stay in the
project: `data/manifest.csv`, `data/manifest_dedup.csv`, `data/audit.json`, `data/subsets.json`,
and a mirror of the index at `data/materialized/index.json`. `materialize_eval_sets` checks free
disk space before writing and fails rather than filling the drive.

**Other implementation choices (data / corruptions).**
- Pixel hash = sha256 over `"{H}x{W}:"` + decoded RGB bytes (shape prefix avoids collisions).
- Dedup keeps the copy in the highest-priority split (test > val > train); within a split the
  lexicographically first `rel_path`. Any hash with conflicting labels aborts (audit.json records it).
- Subset indices in `data/subsets.json` refer to the manifest sorted by (split, label, rel_path)
  and are bound to the dedup manifest hash.
- "Native ~256" means both sides in [224, 288]: random/center 224 crop without resize.
  Anything else: short-side bicubic resize to 224, then crop (counted in `audit.json`
  `crop_policy`; must be logged as a deviation if non-zero).
- "Severity 2" = the middle level of the seen grid (JPEG 40, blur 1, noise 8, downsample 0.5);
  Mixed mild/medium/severe combine blur/noise/downsample/JPEG at the level-1/2/3 values.
- Per-image corruption seed = first 8 bytes of sha256(`"{image_hash}|{condition}"`).
