"""Cache frozen test features for M0/E1 evaluation. Not used to choose checkpoints."""

from __future__ import annotations

import logging

from dinomac.config import load_config, resolve_path
from dinomac.data import canonical_order, load_manifest, load_subsets, manifest_hash
from dinomac.features import build_extraction_model, extract_and_cache


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config("configs/base.yaml")
    data_dir = resolve_path(cfg, "data_dir")
    records = load_manifest(data_dir / "manifest_dedup.csv")
    subsets = load_subsets(data_dir / "subsets.json", records)
    sha = manifest_hash(records)
    test_records = canonical_order([r for r in records if r.split == "test"])
    cache = cfg["cache_dir"]
    for kind, repo in (("small", cfg["backbone"]), ("base", cfg["base_backbone"])):
        logging.info("test features: %s %s", kind, repo)
        model = build_extraction_model(repo)
        extract_and_cache(
            model, subsets, manifest_sha=sha, test_records=test_records,
            sets=("test_clean", "test_s"), cache_dir=cache, eval_cache_dir=cache,
            precision="fp32", batch_size=64, num_workers=0, seed=int(cfg["seed"]),
        )
        del model


if __name__ == "__main__":
    main()
