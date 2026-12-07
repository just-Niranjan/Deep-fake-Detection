"""``python -m dinomac doctor`` -- phase 0 environment gate.

Exits 0 only if every *required* check passes. There is deliberately no CPU fallback:
a machine without a working CUDA GPU fails the gate.

Checks
------
1. versions: python, torch (+CUDA build), transformers (>= 4.56, DINOv3 class present), huggingface_hub
2. GPU: name, compute capability, driver, free VRAM
3. resources: free RAM; free disk (>= ``doctor.min_free_disk_gb`` on the cache drive, with the
   project drive and the C: drive reported; if the cache drive is too small an alternative is named)
4. tiny CUDA forward + backward (fp32, SDPA)
5. bf16: support flag + a bf16 autocast forward/backward that is finite and close to fp32
6. Hugging Face access (token, network, gated-repo access to the DINOv3 repos)
7. Small and Base download + verification (file sizes vs Hub metadata, offline load, one forward pass)

On the first success ``requirements.lock`` is written (``pip freeze``) if it does not exist yet.
A machine-readable report goes to ``logs/doctor.json``.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .config import PROJECT_ROOT, resolve_path

log = logging.getLogger("dinomac.doctor")

MIN_TRANSFORMERS = "4.56"
MIN_HF_CACHE_GB = 2.0
MIN_PROJECT_GB = 2.0
GB = 1024**3


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True  # a failed non-required check is only a warning
    data: dict = field(default_factory=dict)

    @property
    def tag(self) -> str:
        return "[ OK ]" if self.ok else ("[FAIL]" if self.required else "[WARN]")


def _gb(n: float) -> str:
    return f"{n / GB:.1f} GB"


def _anchor(path: Path) -> Path:
    """Drive/mount of ``path`` (nearest existing ancestor, since the folder may not exist yet)."""
    p = path.resolve() if path.exists() else path.absolute()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def _free(path: Path) -> int:
    return shutil.disk_usage(_anchor(path)).free


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #

def check_python_env() -> list[Check]:
    utf8 = bool(sys.flags.utf8_mode)
    backend = os.environ.get("MPLBACKEND", "")
    return [
        Check("python", sys.version_info[:2] >= (3, 10) and sys.version_info[:2] <= (3, 12),
              f"{platform.python_version()} on {platform.platform()} (need 3.10-3.12)"),
        Check("venv", sys.prefix != getattr(sys, "base_prefix", sys.prefix),
              f"prefix={sys.prefix}", required=False),
        Check("PYTHONUTF8", utf8, f"utf8_mode={utf8} (set PYTHONUTF8=1)"),
        Check("MPLBACKEND", backend.lower() == "agg", f"MPLBACKEND={backend!r} (set to Agg)"),
    ]


def _version_ge(found: str, minimum: str) -> bool:
    from packaging.version import Version

    return Version(found.split("+")[0]) >= Version(minimum)


def check_versions() -> tuple[list[Check], object | None]:
    """Return the checks and the imported ``torch`` module (None if unusable)."""
    checks: list[Check] = []
    try:
        import torch
    except ImportError as e:
        return [Check("torch", False, f"cannot import torch: {e}. Install the CUDA build, e.g. "
                      "pip install torch --index-url https://download.pytorch.org/whl/cu126")], None
    cuda_build = torch.version.cuda
    checks.append(Check("torch", cuda_build is not None,
                        f"torch {torch.__version__}, built for CUDA {cuda_build}",
                        data={"torch": torch.__version__, "cuda_build": cuda_build}))
    try:
        import transformers

        tv = transformers.__version__
        has_cls = hasattr(transformers, "DINOv3ViTModel")
        checks.append(Check("transformers", _version_ge(tv, MIN_TRANSFORMERS) and has_cls,
                            f"transformers {tv} (need >= {MIN_TRANSFORMERS}; DINOv3ViTModel present={has_cls})",
                            data={"transformers": tv}))
    except ImportError as e:
        checks.append(Check("transformers", False, f"cannot import transformers: {e}"))
    try:
        import huggingface_hub

        checks.append(Check("huggingface_hub", True, f"huggingface_hub {huggingface_hub.__version__}"))
    except ImportError as e:
        checks.append(Check("huggingface_hub", False, f"cannot import huggingface_hub: {e}"))
    for mod in ("numpy", "pandas", "sklearn", "PIL", "yaml", "matplotlib", "psutil", "safetensors", "pyarrow", "tqdm"):
        try:
            m = __import__(mod)
            checks.append(Check(f"pkg:{mod}", True, f"{mod} {getattr(m, '__version__', '?')}", required=False))
        except ImportError as e:
            checks.append(Check(f"pkg:{mod}", False, f"missing: {e} (pip install -r requirements.txt)"))
    return checks, torch


def check_gpu(torch, cfg: dict) -> list[Check]:
    if not torch.cuda.is_available():
        return [Check("cuda", False,
                      "torch.cuda.is_available() is False. No CPU fallback is allowed: install the CUDA "
                      "build of torch matching `nvidia-smi` and check the driver.")]
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    free_b, total_b = torch.cuda.mem_get_info(idx)
    min_vram = float(cfg["doctor"]["min_free_vram_gb"])
    checks = [
        Check("gpu", True, f"{props.name}, compute capability {props.major}.{props.minor}, "
              f"{_gb(total_b)} total, CUDA runtime {torch.version.cuda}, cudnn {torch.backends.cudnn.version()}",
              data={"name": props.name, "capability": [props.major, props.minor],
                    "total_vram_bytes": total_b}),
        Check("free VRAM", free_b / GB >= min_vram,
              f"{_gb(free_b)} free of {_gb(total_b)} (need >= {min_vram:g} GB; close other GPU apps)",
              data={"free_vram_bytes": free_b}),
    ]
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,power.limit,clocks.max.sm", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip()
        checks.append(Check("nvidia-smi", True, f"driver, power limit, max SM clock: {out}", required=False))
    except (FileNotFoundError, subprocess.SubprocessError) as e:
        checks.append(Check("nvidia-smi", False, f"nvidia-smi unavailable ({e}); the probe needs it", required=False))
    return checks


def check_resources(cfg: dict) -> list[Check]:
    import psutil

    checks: list[Check] = []
    vm = psutil.virtual_memory()
    min_ram = float(cfg["doctor"]["min_free_ram_gb"])
    checks.append(Check("RAM", vm.available / GB >= min_ram,
                        f"{_gb(vm.available)} available of {_gb(vm.total)} (need >= {min_ram:g} GB free)",
                        data={"available_bytes": vm.available, "total_bytes": vm.total}))

    need = float(cfg["doctor"]["min_free_disk_gb"]) * GB
    project = PROJECT_ROOT
    cache = Path(cfg["cache_dir"])
    c_drive = Path("C:/") if os.name == "nt" else Path("/")
    try:
        from huggingface_hub import constants as hf_const

        hf_cache = Path(hf_const.HF_HUB_CACHE)
    except ImportError:
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"

    free = {"project": _free(project), "cache": _free(cache), "hf_cache": _free(hf_cache), "C:": _free(c_drive)}
    summary = (f"project {project.drive or project} {_gb(free['project'])}, cache {cache} {_gb(free['cache'])}, "
               f"HF cache {_gb(free['hf_cache'])}, C: {_gb(free['C:'])}")
    if free["cache"] >= need:
        checks.append(Check("disk (cache)", True, f"{_gb(free['cache'])} free for DINOMAC_CACHE={cache} "
                            f"(need >= {_gb(need)}); {summary}", data={k: v for k, v in free.items()}))
    else:
        hint = ""
        if free["C:"] >= need and _anchor(cache) != _anchor(c_drive):
            hint = " C: has enough space: set DINOMAC_CACHE=C:/MSA2_cache."
        checks.append(Check("disk (cache)", False, f"only {_gb(free['cache'])} free for DINOMAC_CACHE={cache} "
                            f"(need >= {_gb(need)}).{hint} {summary}", data=dict(free)))
    checks.append(Check("disk (project)", free["project"] >= MIN_PROJECT_GB * GB,
                        f"{_gb(free['project'])} free on the project drive (need >= {MIN_PROJECT_GB:g} GB for "
                        "manifests, runs, figures; large arrays go to the cache)"))
    checks.append(Check("disk (HF cache)", free["hf_cache"] >= MIN_HF_CACHE_GB * GB,
                        f"{_gb(free['hf_cache'])} free for model downloads at {hf_cache} "
                        f"(need >= {MIN_HF_CACHE_GB:g} GB; set HF_HOME to move it)"))
    return checks


def check_cuda_forward_backward(torch) -> list[Check]:
    """Tiny model, fp32 + SDPA, forward and backward on the GPU; everything must stay on CUDA."""
    if not torch.cuda.is_available():
        return [Check("cuda fwd+bwd", False, "CUDA unavailable")]
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device("cuda")
    torch.manual_seed(0)
    t0 = time.perf_counter()
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)
    x = torch.randn(32, 64, device=dev)
    y = (torch.rand(32, device=dev) > 0.5).float()
    loss = F.binary_cross_entropy_with_logits(model(x).squeeze(-1), y)
    loss.backward()
    q = torch.randn(2, 4, 16, 32, device=dev, requires_grad=True)
    sdpa = F.scaled_dot_product_attention(q, q, q)
    sdpa.sum().backward()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    grads = [p.grad for p in model.parameters()]
    ok = (
        bool(torch.isfinite(loss).item())
        and all(g is not None and g.is_cuda and bool(torch.isfinite(g).all()) for g in grads)
        and q.grad is not None and bool(torch.isfinite(q.grad).all())
    )
    return [Check("cuda fwd+bwd", ok, f"loss={loss.item():.4f}, finite grads on {dev}, SDPA ok, {ms:.0f} ms")]


def check_bf16(torch) -> list[Check]:
    if not torch.cuda.is_available():
        return [Check("bf16", False, "CUDA unavailable")]
    import torch.nn as nn

    supported = bool(torch.cuda.is_bf16_supported())
    if not supported:
        return [Check("bf16", False, "torch.cuda.is_bf16_supported() is False (Ampere or newer required)")]
    dev = torch.device("cuda")
    torch.manual_seed(0)
    lin = nn.Linear(256, 256).to(dev)
    x = torch.randn(64, 256, device=dev)
    ref = lin(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = lin(x)
        loss = out.float().pow(2).mean()
    loss.backward()
    rel = float((out.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6))
    ok = bool(torch.isfinite(out).all()) and rel < 5e-2 and all(
        p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in lin.parameters()
    )
    return [Check("bf16", ok, f"supported; autocast fwd+bwd finite, max rel. error vs fp32 = {rel:.2e} "
                  "(the model-level parity check is done by `probe`)")]


def _hf_errors() -> tuple[type[BaseException], ...]:
    import requests
    from huggingface_hub import errors as hf_errors

    return (hf_errors.HfHubHTTPError, hf_errors.LocalEntryNotFoundError, hf_errors.OfflineModeIsEnabled,
            requests.exceptions.RequestException, OSError)


def check_hf_access(repos: list[str]) -> list[Check]:
    try:
        import huggingface_hub as hub
        from huggingface_hub import errors as hf_errors
    except ImportError as e:
        return [Check("HF access", False, f"huggingface_hub missing: {e}")]
    checks: list[Check] = []
    token = hub.get_token()
    if token is None:
        checks.append(Check("HF token", False, "no token found. Run `huggingface-cli login` (or `hf auth login`) "
                            "after accepting the DINOv3 license on the model page."))
    else:
        try:
            who = hub.HfApi().whoami(token=token)
            checks.append(Check("HF token", True, f"logged in as {who.get('name', '?')}"))
        except _hf_errors() as e:
            checks.append(Check("HF token", False, f"whoami failed: {type(e).__name__}: {e}"))
    for repo in repos:
        try:
            path = hub.hf_hub_download(repo, "config.json")
            checks.append(Check(f"HF access {repo}", True, f"config.json downloaded ({path})"))
        except hf_errors.GatedRepoError as e:
            checks.append(Check(f"HF access {repo}", False,
                                f"gated repo, access denied: {e}. Accept the license on the model page and "
                                "login; only then use --fallback (documented deviation)."))
        except hf_errors.RepositoryNotFoundError as e:
            checks.append(Check(f"HF access {repo}", False, f"repo id not found on the Hub: {e}"))
        except _hf_errors() as e:
            checks.append(Check(f"HF access {repo}", False, f"{type(e).__name__}: {e}"))
    return checks


def _expected_sizes(repo: str) -> dict[str, int]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True)
    return {s.rfilename: s.size for s in (info.siblings or []) if s.size is not None}


def check_model(torch, repo: str, label: str) -> list[Check]:
    """Download ``repo``, verify file sizes against Hub metadata, load offline on CUDA, run a forward."""
    from huggingface_hub import snapshot_download

    checks: list[Check] = []
    t0 = time.perf_counter()
    try:
        local = Path(snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
    except _hf_errors() as e:
        return [Check(f"{label} download", False, f"{repo}: {type(e).__name__}: {e}")]
    weights = sorted(local.glob("*.safetensors"))
    if not weights:
        return [Check(f"{label} download", False, f"{repo}: no *.safetensors in {local}")]
    try:
        expected = _expected_sizes(repo)
    except _hf_errors() as e:
        expected = {}
        checks.append(Check(f"{label} size metadata", False, f"could not fetch Hub file sizes: {e}", required=False))
    bad = [w.name for w in weights if w.name in expected and w.stat().st_size != expected[w.name]]
    missing_meta = [w.name for w in weights if w.name not in expected]
    checks.append(Check(
        f"{label} download", not bad,
        f"{repo}: {len(weights)} weight file(s), {_gb(sum(w.stat().st_size for w in weights))}, in {local}; "
        + (f"SIZE MISMATCH {bad}" if bad else "sizes match the Hub" if not missing_meta else
           f"no Hub size for {missing_meta}"),
        data={"repo": repo, "path": str(local)},
    ))
    if bad:
        return checks

    from .model import load_backbone

    backbone = None
    try:
        backbone = load_backbone(repo, device="cuda", drop_path_rate=0.0, allow_fallback=False,
                                 local_files_only=True).eval()
        cfg_m = backbone.config
        patch = cfg_m.patch_size if isinstance(cfg_m.patch_size, int) else cfg_m.patch_size[0]
        n_reg = int(getattr(cfg_m, "num_register_tokens", 0))
        expected_tokens = 1 + n_reg + (224 // patch) ** 2
        with torch.no_grad():
            out = backbone(pixel_values=torch.randn(2, 3, 224, 224, device="cuda")).last_hidden_state
        shape_ok = tuple(out.shape) == (2, expected_tokens, cfg_m.hidden_size)
        finite = bool(torch.isfinite(out).all())
        checks.append(Check(
            f"{label} forward", shape_ok and finite and n_reg == 4,
            f"{repo}: d={cfg_m.hidden_size}, blocks={cfg_m.num_hidden_layers}, registers={n_reg}, patch={patch}, "
            f"tokens={out.shape[1]} (expected {expected_tokens}), finite={finite}, {time.perf_counter() - t0:.0f}s",
            data={"hidden_size": cfg_m.hidden_size, "layers": cfg_m.num_hidden_layers,
                  "registers": n_reg, "tokens": int(out.shape[1])},
        ))
    except (RuntimeError, ValueError, OSError, TypeError) as e:
        checks.append(Check(f"{label} forward", False, f"{repo}: {type(e).__name__}: {e}"))
    finally:
        del backbone
        torch.cuda.empty_cache()
    return checks


def freeze_requirements(path: Path) -> str:
    """Write ``pip freeze`` to ``requirements.lock`` if missing. Returns a status string."""
    if path.exists():
        return f"{path.name} already exists (not overwritten)"
    out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                         timeout=120, check=True).stdout
    path.write_text(out, encoding="utf-8", newline="\n")
    return f"wrote {path.name} ({len(out.splitlines())} packages)"


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def run_doctor(cfg: dict, *, fallback: bool = False, skip_models: bool = False,
               out_json: Path | None = None, freeze: bool = True) -> int:
    """Run every check, print a report, return the process exit code (0 = all required checks pass)."""
    checks: list[Check] = []
    checks += check_python_env()
    ver_checks, torch = check_versions()
    checks += ver_checks
    if torch is not None:
        checks += check_gpu(torch, cfg)
    checks += check_resources(cfg)
    if torch is not None:
        checks += check_cuda_forward_backward(torch)
        checks += check_bf16(torch)

    small, base = cfg["backbone"], cfg["base_backbone"]
    if fallback:
        small, base = cfg["fallback_backbones"][0], cfg["fallback_backbones"][1]
        print("NOTE: --fallback checks the DINOv2-with-registers models. Using them is a DEVIATION: log it "
              "in DEVIATIONS.md and change every claim and title in the report.")
    stages: list[tuple[str, Callable[[], list[Check]]]] = [("hf", lambda: check_hf_access([small, base]))]
    if torch is not None and torch.cuda.is_available() and not skip_models:
        stages.append(("small", lambda: check_model(torch, small, "Small")))
        stages.append(("base", lambda: check_model(torch, base, "Base")))
    elif skip_models:
        checks.append(Check("model download", False, "skipped by --skip-models: gate NOT satisfied"))
    for _, fn in stages:
        checks += fn()

    width = max(len(c.name) for c in checks)
    print("\nDINO-MAC doctor")
    print("-" * 78)
    for c in checks:
        print(f"{c.tag} {c.name:<{width}}  {c.detail}")
    failed = [c for c in checks if not c.ok and c.required]
    warned = [c for c in checks if not c.ok and not c.required]
    print("-" * 78)
    if failed:
        print(f"FAILED: {len(failed)} required check(s): " + ", ".join(c.name for c in failed))
    else:
        print("ALL REQUIRED CHECKS PASSED" + (f" ({len(warned)} warning(s))" if warned else ""))
        if freeze:
            try:
                print(freeze_requirements(PROJECT_ROOT / "requirements.lock"))
            except (subprocess.SubprocessError, OSError) as e:
                print(f"WARNING: could not write requirements.lock: {e}")

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "passed": not failed,
                        "fallback": fallback, "checks": [asdict(c) for c in checks]}, indent=2, default=str),
            encoding="utf-8", newline="\n")
    return 1 if failed else 0


def default_report_path(cfg: dict) -> Path:
    return resolve_path(cfg, "logs_dir") / "doctor.json"
