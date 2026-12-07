"""Phase 0 gate: the machine can really run the project.

There is no CPU fallback and nothing here is skipped: a machine without a working CUDA GPU, without
bf16, without the DINOv3 weights in the local Hugging Face cache, or without the required packages
fails this file. Run ``python -m dinomac doctor`` first; it downloads the models and freezes versions.

Run with ``PYTHONUTF8=1`` (``python -m dinomac`` and ``run_all.ps1`` set it for you).
"""

from __future__ import annotations

import ast
import importlib
import importlib.metadata as md
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

from dinomac.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "base.yaml")
GB = 1024**3


def test_python_version_in_supported_range():
    assert (3, 10) <= sys.version_info[:2] <= (3, 12), sys.version


def test_utf8_mode_and_matplotlib_backend():
    assert sys.flags.utf8_mode == 1, "start Python with PYTHONUTF8=1 (cp1252 UnicodeEncodeError otherwise)"
    import matplotlib

    assert os.environ.get("MPLBACKEND", "").lower() == "agg"
    assert matplotlib.get_backend().lower() == "agg"


def test_required_packages_import_and_peft_is_not_required():
    for name in ("numpy", "pandas", "sklearn", "PIL", "tqdm", "yaml", "matplotlib", "seaborn", "pytest",
                 "psutil", "huggingface_hub", "safetensors", "pyarrow", "transformers"):
        importlib.import_module(name)
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "peft" not in reqs  # LoRA is implemented explicitly (dinomac/lora.py)


def test_transformers_version_and_dinov3_classes():
    import transformers
    from packaging.version import Version

    assert Version(transformers.__version__.split("+")[0]) >= Version("4.56"), transformers.__version__
    from transformers import DINOv3ViTConfig, DINOv3ViTModel  # noqa: F401  (missing class = too old)


def test_torch_is_a_cuda_build_and_cuda_is_available():
    assert torch.version.cuda is not None, f"CPU-only torch build {torch.__version__}"
    assert torch.cuda.is_available(), "CUDA not available: no CPU fallback is allowed"
    name = torch.cuda.get_device_name(0)
    assert "RTX" in name or "NVIDIA" in name or "GeForce" in name, name


def test_gpu_is_ampere_or_newer_and_bf16_works():
    major, _ = torch.cuda.get_device_capability(0)
    assert major >= 8, "bf16 and TF32 need Ampere (compute capability >= 8.0)"
    assert torch.cuda.is_bf16_supported()
    a = torch.randn(64, 64, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        b = a @ a
    assert b.dtype == torch.bfloat16 and torch.isfinite(b).all()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32


def test_tiny_cuda_forward_backward():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).cuda()
    x = torch.randn(16, 32, device="cuda")
    y = (torch.rand(16, device="cuda") > 0.5).float()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(-1), y)
    loss.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(loss) and loss.is_cuda
    assert all(p.grad is not None and p.grad.is_cuda and torch.isfinite(p.grad).all() for p in model.parameters())


def test_sdpa_attention_runs_on_cuda():
    q = torch.randn(2, 4, 16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    out.float().sum().backward()
    assert out.is_cuda and torch.isfinite(q.grad).all()


def test_free_vram_ram_and_disk():
    import psutil

    free_vram, total_vram = torch.cuda.mem_get_info()
    assert free_vram / GB >= CFG["doctor"]["min_free_vram_gb"], f"{free_vram / GB:.1f} GB VRAM free"
    assert total_vram / GB > 5.0  # RTX 3050 laptop, 6 GB
    assert psutil.virtual_memory().available / GB >= CFG["doctor"]["min_free_ram_gb"]
    cache = Path(CFG["cache_dir"])
    anchor = cache
    while not anchor.exists() and anchor != anchor.parent:
        anchor = anchor.parent
    free = shutil.disk_usage(anchor).free / GB
    assert free >= CFG["doctor"]["min_free_disk_gb"], (
        f"only {free:.1f} GB free for DINOMAC_CACHE={cache} (D: is small: use C:/MSA2_cache)")


@pytest.mark.parametrize("key", ["backbone", "base_backbone"])
def test_dinov3_weights_are_in_the_local_cache_and_load_offline(key):
    """`doctor` downloads both models; here they must load with local_files_only (no network)."""
    from dinomac.model import load_backbone

    repo = CFG[key]
    backbone = load_backbone(repo, device="cuda", drop_path_rate=0.0, allow_fallback=False,
                             local_files_only=True).eval()
    assert backbone.dinomac_repo_id == repo
    cfg = backbone.config
    assert cfg.num_register_tokens == 4 and cfg.patch_size == 16 and cfg.num_hidden_layers == 12
    assert cfg.hidden_size == (384 if key == "backbone" else 768)
    with torch.no_grad():
        out = backbone(pixel_values=torch.randn(2, 3, 224, 224, device="cuda")).last_hidden_state
    assert out.shape == (2, 1 + 4 + 196, cfg.hidden_size) and torch.isfinite(out).all()
    del backbone
    torch.cuda.empty_cache()


def test_versions_are_frozen_to_requirements_lock():
    lock = ROOT / "requirements.lock"
    assert lock.is_file(), "run `python -m dinomac doctor` once: it writes requirements.lock"
    lines = {ln.split("==")[0].lower().replace("_", "-"): ln for ln in lock.read_text(encoding="utf-8").splitlines()
             if "==" in ln}
    for pkg in ("torch", "transformers", "numpy", "huggingface-hub", "safetensors"):
        assert pkg in lines, f"{pkg} missing from requirements.lock"
    assert md.version("torch").split("+")[0] in lines["torch"]
    assert md.version("transformers") in lines["transformers"]


def test_dataset_root_exists_and_is_not_modified_layout():
    root = ROOT / CFG["dataset_root"]
    assert root.is_dir(), f"{root} not found"
    assert not (ROOT / "Dataset" / "D2").exists(), "Dataset/D2 must not exist (see prompt section 4.1)"


# ---- hard rules enforced on the source tree ---------------------------------------------------


def _source_files() -> list[Path]:
    return sorted((ROOT / "dinomac").glob("*.py"))


def test_source_hygiene_no_bare_except_warning_suppression_peft_or_torch_compile():
    problems: list[str] = []
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            where = f"{path.name}:{getattr(node, 'lineno', '?')}"
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                problems.append(f"{where}: bare except")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any(m.split(".")[0] == "peft" for m in mods):
                    problems.append(f"{where}: imports peft")
            if isinstance(node, ast.Call):
                fn = ast.unparse(node.func)
                if fn == "torch.compile":
                    problems.append(f"{where}: torch.compile")
                if fn in ("warnings.filterwarnings", "warnings.simplefilter") and any(
                    isinstance(a, ast.Constant) and a.value == "ignore" for a in node.args
                ):
                    problems.append(f"{where}: warning suppression")
    assert not problems, "\n".join(problems)


def test_no_silent_cpu_fallback_in_source():
    """Library code must not pick CPU when CUDA is missing (``... if cuda.is_available() else "cpu"``).

    Placing a large *data* tensor in host RAM because it does not fit in VRAM is not a compute fallback
    and is not flagged: only lines that mix ``is_available`` with ``cpu`` are.
    """
    import re

    # `X if torch.cuda.is_available() else "cpu"` (also with torch.device(...)), and the inverse form
    pattern = re.compile(r"is_available\(\)\s*else\s*(torch\.device\()?\s*[\"']cpu[\"']"
                         r"|[\"']cpu[\"']\s*if\s*not\s+torch\.cuda\.is_available\(\)")
    offenders = []
    for path in _source_files():
        for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and not line.lstrip().startswith("#"):
                offenders.append(f"{path.name}:{no}: {line.strip()}")
    assert not offenders, offenders
