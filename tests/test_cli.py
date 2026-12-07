"""CLI, configuration and fairness-of-configuration tests (no GPU, no network)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from dinomac import cli
from dinomac import config as cfgmod

ROOT = Path(__file__).resolve().parents[1]
TIER0 = sorted((ROOT / "configs" / "tier0").glob("*.yaml"))


# --------------------------------------------------------------------------- #
# Argument parser
# --------------------------------------------------------------------------- #


def test_all_eleven_commands_are_registered():
    assert cli.COMMANDS == ("doctor", "audit", "materialize", "probe", "extract", "tier0", "train",
                            "evaluate", "benchmark", "report", "all")
    parser = cli.build_parser()
    for cmd in cli.COMMANDS:
        argv = [cmd]
        args = parser.parse_args(argv)
        assert args.command == cmd and callable(args.func)
    assert parser.parse_args(["train", "--exp", "f2_mac", "--smoke", "--resume", "--supervise"]).smoke
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--exp", "f3"])
    with pytest.raises(SystemExit):
        parser.parse_args(["nonsense"])


def test_python_dash_m_help_works_without_gpu_or_models():
    out = subprocess.run([sys.executable, "-m", "dinomac", "--help"], capture_output=True, text=True,
                         cwd=ROOT, timeout=120)
    assert out.returncode == 0, out.stderr
    for cmd in cli.COMMANDS:
        assert cmd in out.stdout


def test_main_module_exists():
    from dinomac import __main__  # noqa: F401  (importing must not run the CLI)

    assert (ROOT / "dinomac" / "__main__.py").is_file()


def test_set_overrides_parse_yaml_values_and_nesting():
    ov = cli._parse_overrides(["data.pool_size=400", "train.precision=bf16", "tier0.seeds=[1,2]", "x.y.z=true"])
    assert ov == {"data": {"pool_size": 400}, "train": {"precision": "bf16"}, "tier0": {"seeds": [1, 2]},
                  "x": {"y": {"z": True}}}
    with pytest.raises(cli.CliError):
        cli._parse_overrides(["no_equals_sign"])


def test_missing_module_or_function_is_exit_code_3_not_a_silent_skip():
    with pytest.raises(cli.NotImplementedYet) as e:
        cli._call("definitely_not_a_module", "f")
    assert e.value.code == 3
    with pytest.raises(cli.NotImplementedYet):
        cli._call("config", "definitely_not_a_function")
    assert cli._call("config", "load_config") is cfgmod.load_config


def test_evaluate_refuses_without_frozen_json(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("DINOMAC_LOGS_DIR", str(tmp_path / "logs"))  # keep project logs/ clean
    rc = cli.main(["evaluate", "--set", f"runs_dir={(tmp_path / 'runs').as_posix()}", "--models", "f1_cls", "f2_mac"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err and "frozen.json" in err and "f1_cls" in err
    stage_log = (tmp_path / "logs" / "stage_times.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(stage_log[-1])["stage"] == "evaluate" and json.loads(stage_log[-1])["status"] == "exit 2"


def test_all_pipeline_stages_are_commands_in_gate_order():
    names = [n for n, _ in cli.ALL_STAGES]
    assert names == ["doctor", "audit", "materialize", "probe", "extract", "tier0", "train:f2_mac",
                     "train:f1_cls", "evaluate", "benchmark", "report"]
    assert all(argv[0] in cli.COMMANDS for _, argv in cli.ALL_STAGES)
    assert set(cli.STAGE_PLAN_MIN) <= set(names)
    assert {"probe", "materialize", "tier0", "train:f2_mac", "train:f1_cls", "evaluate"} <= set(cli.STAGE_PLAN_MIN)
    f2_idx, f1_idx = names.index("train:f2_mac"), names.index("train:f1_cls")
    assert f2_idx < f1_idx < names.index("evaluate")  # F2 first, evaluation only after both are frozen


# --------------------------------------------------------------------------- #
# Config loading
# --------------------------------------------------------------------------- #


def test_base_config_matches_the_specification():
    c = cfgmod.load_config(ROOT / "configs" / "base.yaml")
    assert c["dataset_root"] == "Dataset"  # split folders sit directly in Dataset/ (flattened by the user)
    assert c["image_size"] == 224 and c["seed"] == 42
    assert c["backbone"] == "facebook/dinov3-vits16-pretrain-lvd1689m"
    assert c["base_backbone"] == "facebook/dinov3-vitb16-pretrain-lvd1689m"
    assert c["model"]["lora"] == {"rank": 8, "alpha": 16, "start_block": 6, "dropout": 0.0}
    assert c["model"]["drop_path"] == 0.1 and c["model"]["head_dropout"] == 0.2
    t = c["train"]
    assert (t["lr_lora"], t["lr_head"], t["weight_decay"], t["warmup_frac"], t["grad_clip"]) == (2e-4, 1e-3, 0.01, 0.05, 1.0)
    assert t["effective_batch"] == 64 and t["schedule"] == "cosine" and t["tf32"] is True
    assert t["prefetch_factor"] == 4 and t["n_validations"] == 4 and t["target_minutes"] == 45
    assert c["loss"]["supcon_weight"] == pytest.approx(1 / 16) and c["loss"]["aux_weight"] == 0.25
    assert c["loss"]["supcon_temperature"] == 0.1 and c["loss"]["pos_weight"] == 1.0
    d = c["data"]
    assert (d["pool_size"], d["feature_size"], d["val_s_size"], d["val_s_corrupted_size"], d["test_s_size"]) == (
        40000, 20000, 6000, 3000, 4000)
    assert c["eval"]["max_val_fpr"] == 0.01 and c["eval"]["bootstrap_resamples"] == 1000
    assert c["tier0"]["seeds"] == [42, 43, 44] and c["tier0"]["batch_size"] == 512 and c["tier0"]["lr"] == 1e-3
    assert c["probe"]["min_n_seen"] == 40000 and c["probe"]["n_seen_multiple"] == 256
    assert c["doctor"]["min_free_disk_gb"] == 20
    assert c["env"] == {"PYTHONUTF8": "1", "MPLBACKEND": "Agg"}


def test_cache_dir_comes_from_env_or_defaults(monkeypatch):
    monkeypatch.delenv("DINOMAC_CACHE", raising=False)
    assert cfgmod.load_config(ROOT / "configs" / "base.yaml")["cache_dir"] == "C:/MSA2_cache"
    monkeypatch.setenv("DINOMAC_CACHE", "E:/somewhere/else")
    assert cfgmod.load_config(ROOT / "configs" / "base.yaml")["cache_dir"] == "E:/somewhere/else"
    assert cfgmod.load_config(ROOT / "configs" / "base.yaml")["cache_dir"] == "E:/somewhere/else"


def test_env_expansion_inheritance_and_cycles(tmp_path, monkeypatch):
    monkeypatch.setenv("FOO_DIR", "abc")
    (tmp_path / "a.yaml").write_text("x: {p: 1, q: 2}\ny: ${FOO_DIR}/z\nlst: [1, 2]\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("_base_: a.yaml\nx: {q: 3}\nlst: [9]\n", encoding="utf-8")
    c = cfgmod.load_config(tmp_path / "b.yaml")
    assert c["x"] == {"p": 1, "q": 3} and c["y"] == "abc/z" and c["lst"] == [9]
    (tmp_path / "loop1.yaml").write_text("_base_: loop2.yaml\n", encoding="utf-8")
    (tmp_path / "loop2.yaml").write_text("_base_: loop1.yaml\n", encoding="utf-8")
    with pytest.raises(cfgmod.ConfigError, match="circular"):
        cfgmod.load_config(tmp_path / "loop1.yaml")
    (tmp_path / "unset.yaml").write_text("v: ${DINOMAC_TEST_UNSET_VAR}\n", encoding="utf-8")
    monkeypatch.delenv("DINOMAC_TEST_UNSET_VAR", raising=False)
    with pytest.raises(cfgmod.ConfigError, match="not set"):
        cfgmod.load_config(tmp_path / "unset.yaml")
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.load_config(tmp_path / "missing.yaml")


def test_config_hash_is_stable_and_sensitive():
    a = cfgmod.load_config(ROOT / "configs" / "tier1" / "f2_mac.yaml")
    b = cfgmod.load_config(ROOT / "configs" / "tier1" / "f2_mac.yaml")
    assert cfgmod.config_hash(a) == cfgmod.config_hash(b) and len(cfgmod.config_hash(a)) == 64
    assert cfgmod.config_hash(a) != cfgmod.config_hash(cfgmod.load_config(ROOT / "configs" / "tier1" / "f1_cls.yaml"))
    c = cfgmod.deep_merge(a, {"train": {"lr_head": 2e-3}})
    assert cfgmod.config_hash(c) != cfgmod.config_hash(a)
    assert a["train"]["lr_head"] == 1e-3  # deep_merge does not mutate its input


def test_apply_generated_fills_only_nulls_and_requires_probe_output(tmp_path):
    base = cfgmod.load_config(ROOT / "configs" / "base.yaml")
    with pytest.raises(cfgmod.ConfigError, match="probe"):
        cfgmod.apply_generated(base, tmp_path / "nope.yaml")
    gen = tmp_path / "fast.yaml"
    gen.write_text(yaml.safe_dump({"train": {"microbatch": 16, "samples_seen": 51200, "precision": "bf16",
                                             "num_workers": 6, "lr_head": 5.0}}), encoding="utf-8")
    out = cfgmod.apply_generated(base, gen)
    assert (out["train"]["microbatch"], out["train"]["samples_seen"], out["train"]["precision"],
            out["train"]["num_workers"]) == (16, 51200, "bf16", 6)
    assert out["train"]["lr_head"] == 1e-3  # a value that is already set is never overridden
    assert base["train"]["microbatch"] is None
    partial = tmp_path / "partial.yaml"
    partial.write_text(yaml.safe_dump({"train": {"microbatch": 16}}), encoding="utf-8")
    with pytest.raises(cfgmod.ConfigError, match="unresolved"):
        cfgmod.apply_generated(base, partial)


def test_frozen_path_layout():
    c = cfgmod.load_config(ROOT / "configs" / "base.yaml")
    assert cfgmod.frozen_path(c, "f2_mac") == ROOT / "runs" / "f2_mac" / "frozen.json"
    assert cfgmod.frozen_path(c, "m0") == ROOT / "runs" / "tier0" / "m0" / "frozen.json"
    assert set(cfgmod.EVAL_MODELS) == {"m0", "e1", "f1_cls", "f2_mac"}
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.frozen_path(c, "f3")


# --------------------------------------------------------------------------- #
# F1 versus F2 fairness (hard rule 5) and Tier 0 configs
# --------------------------------------------------------------------------- #


def _tier1(name: str) -> dict:
    return cfgmod.load_config(ROOT / "configs" / "tier1" / f"{name}.yaml")


def test_f1_f2_differ_only_in_head_and_loss():
    f1, f2 = _tier1("f1_cls"), _tier1("f2_mac")
    differing = {k for k in set(f1) | set(f2) if f1.get(k) != f2.get(k)}
    assert differing == {"exp", "model", "loss"}, differing
    for key in ("train", "data", "eval", "seed", "image_size", "backbone", "dataset_root", "generated_config"):
        assert f1[key] == f2[key], key
    m1, m2 = f1["model"], f2["model"]
    assert {k for k in m1 if m1[k] != m2[k]} == {"head_type", "n_aux_heads"}
    assert m1["lora"] == m2["lora"] and m1["drop_path"] == m2["drop_path"]
    assert m1["head_type"] == "cls" and m1["n_aux_heads"] == 0
    assert m2["head_type"] == "mac" and m2["n_aux_heads"] == 3
    assert f1["loss"]["use_supcon"] is False and f1["loss"]["use_aux"] is False
    assert f2["loss"]["use_supcon"] is True and f2["loss"]["use_aux"] is True
    assert {k for k in f1["loss"] if f1["loss"][k] != f2["loss"][k]} == {"use_supcon", "use_aux"}
    assert f1["train"]["corruption_seed"] == f2["train"]["corruption_seed"] == 42


def test_tier1_budget_comes_from_the_probe_for_both_models():
    for name in ("f1_cls", "f2_mac"):
        t = _tier1(name)["train"]
        assert t["samples_seen"] is None and t["microbatch"] is None  # filled from configs/generated/fast.yaml
        assert t["effective_batch"] == 64 and t["tf32"] is True


def test_tier0_configs_h1_to_h6():
    names = [p.stem for p in TIER0]
    assert names == ["h1_cls_final", "h2_mac_final", "h3_mac_4layer", "h4_mac_supcon", "h5_dropout0", "h6_clean_only"]
    cfgs = {p.stem: cfgmod.load_config(p) for p in TIER0}
    assert all(c["tier"] == 0 and c["exp"] == n for n, c in cfgs.items())
    h = {n: (c["tier0_head"], c["loss"], c["views"]) for n, c in cfgs.items()}
    assert h["h1_cls_final"][0]["type"] == "cls" and h["h1_cls_final"][0]["supervised_layers"] == 1
    assert h["h2_mac_final"][0]["type"] == "mac" and h["h2_mac_final"][0]["supervised_layers"] == 1
    assert h["h3_mac_4layer"][0]["supervised_layers"] == 4 and not h["h3_mac_4layer"][1]["use_supcon"]
    assert h["h4_mac_supcon"][1]["use_supcon"] and h["h4_mac_supcon"][1]["use_aux"]
    assert h["h5_dropout0"][0]["dropout"] == 0.0 and h["h4_mac_supcon"][0]["dropout"] == 0.2
    assert h["h6_clean_only"][2] == ["clean"] and len(h["h4_mac_supcon"][2]) == 3
    for c in cfgs.values():
        assert c["tier0"]["batch_size"] == 512 and c["tier0"]["lr"] == 1e-3 and c["tier0"]["seeds"] == [42, 43, 44]
    assert set(cfgs["h2_mac_final"]["tier0"]["m0_candidates"]) <= set(cfgs)


def test_all_yaml_configs_parse_as_plain_yaml():
    for p in sorted((ROOT / "configs").rglob("*.yaml")):
        assert isinstance(yaml.safe_load(p.read_text(encoding="utf-8")), dict), p


# --------------------------------------------------------------------------- #
# Doctor pieces that do not need a GPU
# --------------------------------------------------------------------------- #


def test_doctor_disk_check_flags_a_too_small_cache_drive_and_names_the_fix(monkeypatch, tmp_path):
    from dinomac import doctor

    cfg = cfgmod.load_config(ROOT / "configs" / "base.yaml")
    cfg["cache_dir"] = (tmp_path / "cache").as_posix()
    monkeypatch.setattr(doctor, "_free", lambda p: 5 * doctor.GB)
    checks = {c.name: c for c in doctor.check_resources(cfg)}
    assert not checks["disk (cache)"].ok and "only 5.0 GB" in checks["disk (cache)"].detail
    monkeypatch.setattr(doctor, "_free", lambda p: 50 * doctor.GB)
    checks = {c.name: c for c in doctor.check_resources(cfg)}
    assert checks["disk (cache)"].ok and checks["disk (project)"].ok


def test_doctor_report_is_json_serializable(tmp_path):
    from dinomac.doctor import Check

    c = Check("x", True, "ok", data={"a": 1})
    assert c.tag == "[ OK ]" and Check("y", False, "bad").tag == "[FAIL]" and Check("z", False, "w", required=False).tag == "[WARN]"
    json.dumps({"checks": [c.__dict__]})
