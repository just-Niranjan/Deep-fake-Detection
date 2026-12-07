"""Command line entry: ``python -m dinomac {doctor,audit,materialize,probe,extract,tier0,train,evaluate,benchmark,report,all}``

Every sub-command is a thin wrapper that loads the config, sets up a per-phase log file
(``logs/<phase>_<timestamp>.log``), times the stage (``logs/stage_times.jsonl``, used by figure 18)
and calls into one module. Heavy modules are imported lazily, so ``--help`` works without torch.

Module contracts (the CLI calls exactly these; ``tests/`` pins the pure parts)::

    doctor.run_doctor(cfg, ...)                           -> exit code
    data.run_audit(root, data_dir, ...)                   -> audit dict            (exists)
    data.materialize_eval_sets(subsets, manifest_sha, ..) -> index dict            (exists)
    probe.run_probe(cfg)                                  -> probe dict; writes runs/probe/probe.json
                                                             and configs/generated/fast.yaml
    features.extract_features(cfg, which)                 -> dict; which in {"small","base","all"}
    features.run_tier0(cfg, only, seeds)                  -> dict; H1-H6 x seeds, M0, E1, leakage check
    engine.train(cfg, resume, smoke)                      -> dict; writes runs/<exp>/frozen.json
    engine.evaluate(cfg, models)                          -> dict; raises engine.FrozenMissingError
                                                             unless frozen.json exists for a model
    engine.benchmark(cfg, models)                         -> dict; latency + peak VRAM
    plots.make_figures(cfg, groups) / plots.make_all_figures(cfg) -> list of Path
    report.build_report(cfg)                              -> dict of written paths

A contract that is not implemented yet makes the command exit with status 3 and a clear message
(never a silent skip). Exit codes: 0 ok, 1 failed, 2 refused (e.g. missing frozen.json), 3 not implemented.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

# Environment contract (the __main__ shim re-executes with the same values if needed).
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from .config import (  # noqa: E402  (after the environment is set)
    EVAL_MODELS,
    PROJECT_ROOT,
    ConfigError,
    apply_generated,
    config_hash,
    frozen_path,
    load_config,
    resolve_path,
)

log = logging.getLogger("dinomac.cli")

COMMANDS = ("doctor", "audit", "materialize", "probe", "extract", "tier0", "train", "evaluate",
            "benchmark", "report", "all")

# Planned wall-clock minutes per stage (master prompt section 10, midpoints), for figure 18.
STAGE_PLAN_MIN: dict[str, float] = {
    "probe": 7.5,
    "materialize": 12.5,
    "extract": 15.0,
    "tier0": 15.0,  # extract + tier0 together are planned at 25-35 min (30)
    "train:f2_mac": 50.0,
    "train:f1_cls": 50.0,
    "evaluate": 17.5,
    "benchmark": 5.0,
    "report": 10.0,  # benchmark + bootstrap + plots + report are planned at 15 min together
}

# Which figure groups each stage may produce with --figures (see dinomac.plots).
STAGE_FIGURES: dict[str, list[str]] = {
    "audit": ["audit"],
    "materialize": ["corruptions"],
    "probe": ["probe"],
    "tier0": ["tier0", "leakage"],
    "train": ["training"],
    "evaluate": ["evaluation"],
    "benchmark": ["cost"],
}

# `all` pipeline, in order (phase gates P0-P10). Each entry is an argv for `main`.
ALL_STAGES: list[tuple[str, list[str]]] = [
    ("doctor", ["doctor"]),
    ("audit", ["audit", "--figures"]),
    ("materialize", ["materialize", "--figures"]),
    ("probe", ["probe", "--figures"]),
    ("extract", ["extract"]),
    ("tier0", ["tier0", "--figures"]),
    ("train:f2_mac", ["train", "--exp", "f2_mac", "--supervise", "--figures"]),
    ("train:f1_cls", ["train", "--exp", "f1_cls", "--supervise", "--figures"]),
    ("evaluate", ["evaluate", "--figures"]),
    ("benchmark", ["benchmark", "--figures"]),
    ("report", ["report"]),
]


class CliError(Exception):
    """A user-facing failure with an exit code (no traceback is printed)."""

    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


class NotImplementedYet(CliError):
    def __init__(self, what: str):
        super().__init__(f"not implemented yet: {what}", code=3)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _call(module: str, func: str) -> Callable[..., Any]:
    """Lazily import ``dinomac.<module>`` and fetch ``func``; exit code 3 if the contract is missing."""
    full = f"dinomac.{module}"
    try:
        mod = importlib.import_module(full)
    except ModuleNotFoundError as e:
        if e.name == full:
            raise NotImplementedYet(f"module {full} does not exist ({func} is needed)") from e
        raise
    try:
        return getattr(mod, func)
    except AttributeError as e:
        raise NotImplementedYet(f"{full}.{func}") from e


def _parse_overrides(items: Sequence[str]) -> dict:
    import yaml

    out: dict = {}
    for item in items:
        if "=" not in item:
            raise CliError(f"--set expects KEY=VALUE, got {item!r}", 2)
        key, raw = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def _load(args: argparse.Namespace, *, generated: bool = False) -> dict:
    exp = getattr(args, "exp", None)
    path = args.config
    if exp:
        cand = PROJECT_ROOT / "configs" / "tier1" / f"{exp}.yaml"
        path = str(cand) if cand.exists() else path
    try:
        cfg = load_config(path, _parse_overrides(args.set))
        return apply_generated(cfg) if generated else cfg
    except ConfigError as e:
        raise CliError(str(e), 2) from e


@contextlib.contextmanager
def _phase_logging(name: str, logs_dir: Path) -> Iterator[Path]:
    """Mirror log records to ``logs/<phase>_<timestamp>.log`` for the duration of a command."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = logs_dir / f"{name.replace(':', '_')}_{stamp}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield path
    finally:
        root.removeHandler(handler)
        handler.close()


def _record_stage(logs_dir: Path, stage: str, started: float, status: str) -> None:
    entry = {
        "stage": stage,
        "start": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "seconds": round(time.time() - started, 2),
        "planned_minutes": STAGE_PLAN_MIN.get(stage),
        "status": status,
    }
    with open(logs_dir / "stage_times.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")


def _log_untriaged_error(logs_dir: Path, phase: str, argv: Sequence[str], exc: BaseException, tb: str) -> None:
    """Append a stub to logs/errors.md. Root cause / fix / verification must be filled in by hand."""
    path = logs_dir / "errors.md"
    last = tb.strip().splitlines()[-1] if tb.strip() else repr(exc)
    entry = (
        f"\n## {datetime.now().isoformat(timespec='seconds')} -- {phase} -- UNTRIAGED\n\n"
        f"- **Command:** `python -m dinomac {' '.join(argv)}`\n"
        f"- **Error:** `{last}`\n"
        "- **Root cause:** _TODO_\n- **Fix:** _TODO_\n- **Verified by:** _TODO_\n\n"
        f"<details><summary>traceback</summary>\n\n```\n{tb.strip()}\n```\n\n</details>\n"
    )
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(entry)


def _figures(cfg: dict, stage: str) -> None:
    groups = STAGE_FIGURES[stage]
    paths = _call("plots", "make_figures")(cfg, groups)
    print(f"figures ({', '.join(groups)}): {len(paths)} written")


# --------------------------------------------------------------------------- #
# Sub-commands
# --------------------------------------------------------------------------- #

def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = _load(args)
    from .doctor import default_report_path, run_doctor

    return run_doctor(cfg, fallback=args.fallback, skip_models=args.skip_models,
                      out_json=default_report_path(cfg))


def cmd_audit(args: argparse.Namespace) -> int:
    from . import data

    cfg = _load(args)
    d = cfg["data"]
    audit = data.run_audit(
        resolve_path(cfg, "dataset_root"),
        data_dir=resolve_path(cfg, "data_dir"),
        num_workers=args.workers,
        max_per_group=args.max_per_group,
        seed=int(cfg["seed"]),
        pool_size=int(d["pool_size"]),
        feature_size=int(d["feature_size"]),
        val_size=int(d["val_s_size"]),
        val_corrupted_size=int(d["val_s_corrupted_size"]),
        test_size=int(d["test_s_size"]),
    )
    dd = audit["dedup"]
    print(f"layout: {audit['layout']['split_root']}")
    print(f"raw counts: {audit['raw_counts']}")
    print(f"dedup: kept {dd['n_kept']} of {dd['n_input']}, excluded {dd['n_excluded']} "
          f"{dd['exclusions_by_reason']}, cross-split hash overlap {dd['cross_split_hash_overlap']}")
    print(f"kept counts: {dd['kept_counts']}")
    print(f"crop policy: {audit['crop_policy']}")
    print(f"subsets: {audit['subsets']['actual']}")
    if audit["crop_policy"]["short_side_resize_then_crop"]:
        print("NOTE: some images need a resize before cropping -> log a deviation in DEVIATIONS.md")
    if args.figures:
        _figures(cfg, "audit")
    return 0


def cmd_materialize(args: argparse.Namespace) -> int:
    from . import corruptions as C
    from . import data

    cfg = _load(args)
    data_dir = resolve_path(cfg, "data_dir")
    cache = Path(cfg["cache_dir"])
    kept_path, subsets_path = data_dir / "manifest_dedup.csv", data_dir / "subsets.json"
    for p in (kept_path, subsets_path):
        if not p.exists():
            raise CliError(f"{p} is missing: run `python -m dinomac audit` first", 2)
    records = data.load_manifest(kept_path)
    try:
        subsets = data.load_subsets(subsets_path, records)
    except ValueError as e:
        raise CliError(f"{e}: re-run `audit`", 2) from e
    sha = data.manifest_hash(records)

    only = [args.only] if args.only else None
    t0 = time.time()
    index = data.materialize_eval_sets(
        subsets, sha, cache_dir=cache, sets=only, num_workers=args.workers, overwrite=args.overwrite,
        size=int(cfg["image_size"]),
    )
    print(f"materialized in {time.time() - t0:.0f}s: {len(index['arrays'])} arrays, "
          f"{index['total_bytes'] / 2**30:.2f} GiB in {data.materialized_dir(cache)}")

    # Determinism spot-check: regenerate 100 images per array and compare bytes.
    bad: list[str] = []
    for set_name in (only or list(data.EVAL_SETS)):
        _, conditions = data.EVAL_SETS[set_name]
        for cond in conditions:
            mism = data.verify_sample_reproducible(subsets, set_name, cond, n_samples=100, seed=0, cache_dir=cache)
            if mism:
                bad.append(f"{set_name}/{cond}: {len(mism)} of 100 differ (first positions {mism[:5]})")
    if args.verify_all:
        bad += [f"sha256 mismatch or missing file: {k}" for k in data.verify_index(cache)]
    if bad:
        raise CliError("materialization determinism check FAILED:\n  " + "\n  ".join(bad))
    print(f"determinism spot-check passed ({len(C.ALL_EVAL_CONDITIONS)} test conditions + "
          f"{len(C.VAL_CORRUPTED_CONDITIONS)} validation conditions, 100 images each)")
    if args.figures:
        _figures(cfg, "materialize")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    cfg = _load(args)
    result = _call("probe", "run_probe")(cfg)
    n_seen = result.get("n_seen") if isinstance(result, dict) else None
    print(f"probe done: N_seen={n_seen}")
    if n_seen is not None and n_seen < int(cfg["probe"]["min_n_seen"]):
        raise CliError(
            f"N_seen={n_seen} < {cfg['probe']['min_n_seen']}: apply the fallback ladder "
            "(master prompt section 11) and log a deviation before continuing", 1)
    if args.figures:
        _figures(cfg, "probe")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    cfg = _load(args)
    _call("features", "extract_features")(cfg, args.model)
    return 0


def cmd_tier0(args: argparse.Namespace) -> int:
    cfg = _load(args)
    _call("features", "run_tier0")(cfg, args.only, args.seeds)
    if args.figures:
        _figures(cfg, "tier0")
    return 0


def _train_once(args: argparse.Namespace) -> int:
    cfg = _load(args, generated=True)
    exp = cfg["exp"]
    if cfg.get("tier") != 1:
        raise CliError(f"{exp}: `train` needs a tier-1 config (configs/tier1/*.yaml)", 2)
    smoke = args.smoke
    if smoke:
        log.info("SMOKE run: 8000 samples through the full code path (P7), outputs go to runs/%s_smoke", exp)
    print(f"config hash {config_hash(cfg)[:12]}  exp={exp}  microbatch={cfg['train']['microbatch']}  "
          f"samples_seen={cfg['train']['samples_seen']}  precision={cfg['train']['precision']}")
    _call("engine", "train")(cfg, resume=args.resume, smoke=smoke)
    if args.figures:
        _figures(cfg, "train")
    return 0


def _supervise_train(args: argparse.Namespace, argv: Sequence[str]) -> int:
    """Run `train` in child processes; after a crash resume from the last checkpoint (max N times)."""
    cfg = _load(args)
    max_resumes = int(cfg["train"]["max_auto_resumes"])
    child = [a for a in argv if a not in ("--supervise", "--resume")]
    rc = 1
    for attempt in range(max_resumes + 1):
        cmd = [sys.executable, "-m", "dinomac", *child] + (["--resume"] if attempt or args.resume else [])
        print(f"[supervise] attempt {attempt + 1}/{max_resumes + 1}: {' '.join(cmd[2:])}", flush=True)
        rc = subprocess.call(cmd, cwd=PROJECT_ROOT, env={**os.environ, "DINOMAC_NO_REEXEC": "1"})
        if rc == 0:
            return 0
        if rc in (2, 3):  # refusals / not implemented are not crashes: resuming will not help
            return rc
        print(f"[supervise] training exited with code {rc}; log it in logs/errors.md", flush=True)
    return rc


def cmd_train(args: argparse.Namespace, argv: Sequence[str] = ()) -> int:
    if args.supervise:
        return _supervise_train(args, argv)
    return _train_once(args)


def cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = _load(args, generated=False)
    models = list(args.models)
    # Guard (also enforced inside engine.evaluate): test labels are never touched before freezing.
    missing = [m for m in models if not frozen_path(cfg, m).is_file()]
    if missing:
        raise CliError(
            "REFUSED: evaluation needs runs/<exp>/frozen.json (frozen checkpoint, threshold, manifest and "
            "config hashes) before the test split is touched. Missing: "
            + ", ".join(f"{m} ({frozen_path(cfg, m)})" for m in missing), 2)
    _call("engine", "evaluate")(cfg, models)
    if args.figures:
        _figures(cfg, "evaluate")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = _load(args)
    _call("engine", "benchmark")(cfg, list(args.models))
    if args.figures:
        _figures(cfg, "benchmark")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = _load(args)
    if not args.skip_figures:
        paths = _call("plots", "make_all_figures")(cfg)
        print(f"figures: {len(paths)} written")
    out = _call("report", "build_report")(cfg)
    print(f"report: {out}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    names = [n for n, _ in ALL_STAGES]
    start = names.index(args.start) if args.start else 0
    stop = names.index(args.stop) + 1 if args.stop else len(names)
    common = ["--config", args.config] + [x for s in args.set for x in ("--set", s)]
    total0 = time.time()
    for name, stage_argv in ALL_STAGES[start:stop]:
        print(f"\n=== all: {name} ===", flush=True)
        rc = main([*stage_argv, *common])
        if rc != 0:
            print(f"=== all: stage {name!r} failed with exit code {rc}; stopping (no stage is skipped) ===")
            return rc
    print(f"\nall stages finished in {(time.time() - total0) / 60:.1f} min")
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/base.yaml", help="YAML config (default: configs/base.yaml)")
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set data.pool_size=400 (repeatable)")

    p = argparse.ArgumentParser(prog="python -m dinomac", description="DINO-MAC Lite (Fast) pipeline")
    sub = p.add_subparsers(dest="command", required=True, metavar="{" + ",".join(COMMANDS) + "}")

    s = sub.add_parser("doctor", parents=[common], help="phase 0: environment gate (exit 0 on success)")
    s.add_argument("--fallback", action="store_true",
                   help="check the DINOv2-with-registers fallback models (documented deviation)")
    s.add_argument("--skip-models", action="store_true", help="skip model download/verify (gate NOT satisfied)")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("audit", parents=[common], help="phase 1: manifest, hashes, dedup, subsets")
    s.add_argument("--workers", type=int, default=None, help="hashing processes")
    s.add_argument("--max-per-group", type=int, default=None, help="DEBUG: first N files per split/class")
    s.add_argument("--figures", action="store_true", help="also write audit figures (1, 2)")
    s.set_defaults(func=cmd_audit)

    s = sub.add_parser("materialize", parents=[common], help="phase 3: Val-S corrupted and Test-S arrays")
    s.add_argument("--only", choices=["val_s_corrupted", "test_s"], default=None)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--overwrite", action="store_true", help="rebuild arrays even if valid")
    s.add_argument("--verify-all", action="store_true", help="also recompute every array sha256")
    s.add_argument("--figures", action="store_true", help="also write the corruption gallery (3)")
    s.set_defaults(func=cmd_materialize)

    s = sub.add_parser("probe", parents=[common], help="phase 5: precision parity, throughput, N_seen")
    s.add_argument("--figures", action="store_true", help="also write probe figures (4, 5)")
    s.set_defaults(func=cmd_probe)

    s = sub.add_parser("extract", parents=[common], help="phase 6a: cache frozen features")
    s.add_argument("--model", choices=["small", "base", "all"], default="all")
    s.set_defaults(func=cmd_extract)

    s = sub.add_parser("tier0", parents=[common], help="phase 6b: H1-H6 x seeds, M0, E1, leakage check")
    s.add_argument("--only", nargs="+", default=None, metavar="EXP", help="subset of H1-H6 (e.g. h2_mac_final)")
    s.add_argument("--seeds", nargs="+", type=int, default=None)
    s.add_argument("--figures", action="store_true", help="also write Tier 0 figures (7, 17)")
    s.set_defaults(func=cmd_tier0)

    s = sub.add_parser("train", parents=[common], help="phase 7/8: Tier 1 training (F1 or F2)")
    s.add_argument("--exp", choices=["f1_cls", "f2_mac"], help="shorthand for --config configs/tier1/<exp>.yaml")
    s.add_argument("--smoke", action="store_true", help="P7: 8,000 samples through the full code path")
    s.add_argument("--resume", action="store_true", help="resume from the last checkpoint")
    s.add_argument("--supervise", action="store_true",
                   help="run in a child process and auto-resume after a crash (max train.max_auto_resumes)")
    s.add_argument("--figures", action="store_true", help="also write training curves (6)")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("evaluate", parents=[common],
                       help="phase 9: test evaluation; refuses without runs/<exp>/frozen.json")
    s.add_argument("--models", nargs="+", choices=list(EVAL_MODELS), default=list(EVAL_MODELS))
    s.add_argument("--figures", action="store_true", help="also write evaluation figures (8-15)")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("benchmark", parents=[common], help="phase 9: batch-1 latency and peak VRAM")
    s.add_argument("--models", nargs="+", choices=list(EVAL_MODELS), default=list(EVAL_MODELS))
    s.add_argument("--figures", action="store_true", help="also write cost frontier (16, 18)")
    s.set_defaults(func=cmd_benchmark)

    s = sub.add_parser("report", parents=[common], help="phase 10: figures and REPORT.md/.html from result files")
    s.add_argument("--skip-figures", action="store_true")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("all", parents=[common], help="run every phase in order, stop at the first failure")
    names = [n for n, _ in ALL_STAGES]
    s.add_argument("--start", choices=names, default=None, help="first stage to run")
    s.add_argument("--stop", choices=names, default=None, help="last stage to run")
    s.set_defaults(func=cmd_all)
    return p


def _stage_name(args: argparse.Namespace) -> str:
    if args.command == "train":
        return f"train:{args.exp or Path(args.config).stem}"
    return args.command


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr, force=not logging.getLogger().handlers)
    stage = _stage_name(args)
    logs_dir = Path(os.environ.get("DINOMAC_LOGS_DIR", PROJECT_ROOT / "logs"))  # override: tests only
    started = time.time()
    status = "failed"
    try:
        with _phase_logging(stage, logs_dir) as log_path:
            log.info("command: python -m dinomac %s (log: %s)", " ".join(argv), log_path)
            try:
                rc = args.func(args, argv) if args.command == "train" else args.func(args)
                status = "ok" if rc == 0 else f"exit {rc}"
                return rc
            except CliError as e:
                status = f"exit {e.code}"
                print(f"ERROR: {e}", file=sys.stderr)
                return e.code
            except Exception as e:  # noqa: BLE001 - top level: record, then report with a traceback
                tb = traceback.format_exc()
                try:
                    from .engine import FrozenMissingError  # refusal, not a crash

                    if isinstance(e, FrozenMissingError):
                        status = "exit 2"
                        print(f"REFUSED: {e}", file=sys.stderr)
                        return 2
                except ImportError:
                    pass
                log.error("unhandled error:\n%s", tb)
                _log_untriaged_error(logs_dir, stage, argv, e, tb)
                print(f"ERROR: {type(e).__name__}: {e}\n(traceback in the phase log; stub appended to "
                      "logs/errors.md -- fill in root cause, fix and verification)", file=sys.stderr)
                return 1
    finally:
        if args.command != "all":
            _record_stage(logs_dir, stage, started, status)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
