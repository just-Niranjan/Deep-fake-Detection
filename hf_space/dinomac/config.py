"""YAML config loading for DINO-MAC Lite.

* ``_base_: <relative path>`` inheritance (recursive, dicts are deep-merged, other values replaced).
* ``${VAR:-default}`` / ``${VAR}`` expansion from the environment in string values.
* ``config_hash`` is a stable sha256 of the fully resolved config (written to ``frozen.json``).
* ``apply_generated`` fills ``null`` budget fields of ``train`` from ``configs/generated/fast.yaml``
  (written by the probe). It never overrides a value that is already set.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Invalid or unresolvable configuration."""


def _expand(value: Any) -> Any:
    if isinstance(value, str):

        def sub(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise ConfigError(f"environment variable {name} is not set and has no default")

        return _ENV_RE.sub(sub, value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` updated with ``override`` (dicts merged recursively, rest replaced)."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _load_raw(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ConfigError("circular _base_ chain: " + " -> ".join(p.as_posix() for p in (*seen, path)))
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    base_ref = data.pop("_base_", None)
    if base_ref is None:
        return data
    return deep_merge(_load_raw(path.parent / base_ref, (*seen, path)), data)


def load_config(path: str | os.PathLike, overrides: dict | None = None) -> dict:
    """Load, inherit, env-expand and (optionally) override a config file."""
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / p
    cfg = _expand(_load_raw(p))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg.setdefault("exp", p.stem)
    return cfg


def config_hash(cfg: dict) -> str:
    """Stable sha256 over the resolved config (key-sorted JSON)."""
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def resolve_path(cfg: dict, key: str) -> Path:
    """``cfg[key]`` as an absolute path (relative paths are relative to the project root)."""
    p = Path(cfg[key])
    return p if p.is_absolute() else PROJECT_ROOT / p


# Experiment id -> folder below ``runs/``. Every experiment folder is immutable once written.
EXPERIMENT_DIRS: dict[str, str] = {
    "m0": "tier0/m0",
    "e1": "tier0/e1",
    "f1_cls": "f1_cls",
    "f2_mac": "f2_mac",
}
EVAL_MODELS: tuple[str, ...] = ("m0", "e1", "f1_cls", "f2_mac")


def experiment_dir(cfg: dict, model: str) -> Path:
    """``runs/<exp dir>`` for ``model`` (one of ``EXPERIMENT_DIRS``)."""
    if model not in EXPERIMENT_DIRS:
        raise ConfigError(f"unknown experiment {model!r}; valid: {', '.join(EXPERIMENT_DIRS)}")
    return resolve_path(cfg, "runs_dir") / EXPERIMENT_DIRS[model]


def frozen_path(cfg: dict, model: str) -> Path:
    """Location of ``frozen.json`` (checkpoint hash, threshold, manifest hash, seed, config hash)."""
    return experiment_dir(cfg, model) / "frozen.json"


def apply_generated(cfg: dict, generated_path: str | os.PathLike | None = None) -> dict:
    """Fill ``null`` values of ``cfg['train']`` from the probe output; error if still missing."""
    gen_path = Path(generated_path) if generated_path else resolve_path(cfg, "generated_config")
    if not gen_path.is_file():
        raise ConfigError(
            f"{gen_path} does not exist: run `python -m dinomac probe` (phase 5) first"
        )
    with open(gen_path, "r", encoding="utf-8") as f:
        gen = (yaml.safe_load(f) or {}).get("train", {})
    out = copy.deepcopy(cfg)
    for key, val in gen.items():
        if out["train"].get(key) is None:
            out["train"][key] = val
    missing = [k for k in ("microbatch", "samples_seen", "precision", "num_workers") if out["train"].get(k) is None]
    if missing:
        raise ConfigError(f"train.{', train.'.join(missing)} unresolved after reading {gen_path}")
    return out


def dump_config(cfg: dict, path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=True, default_flow_style=False)
    return path
