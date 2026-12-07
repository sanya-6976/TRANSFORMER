from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tasks.tokenizer.bpe_tokenizer import BPETokenizer
from tasks.training.hardware_safety import (
    HardwareSafetyMonitor,
    HardwareSafetyStopError,
    HardwareSafetyThresholds,
)
from tasks.training.run_phase17_experiment import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_REGISTRY_PATH,
    build_model,
    build_optimizer,
    build_scheduler,
    cosine_warmup_multiplier,
    evaluate_detailed,
    get_experiment_spec,
    load_experiment_registry,
    main,
    parse_args,
    run_experiment,
    validate_experiment_spec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _ok_gpu():
    return {
        "gpu_temp_c": 52.0,
        "vram_used_mib": 1200.0,
        "vram_total_mib": 6141.0,
        "gpu_thermal_throttling": False,
    }


def _ok_cpu():
    return {"cpu_temp_c": 55.0, "cpu_sensor_name": "mock_tz"}


def _ok_ram():
    return {"ram_used_pct": 48.0, "ram_avail_gib": 8.2}


def _ok_disk(_path):
    return 120.0


def test_registry_loads_and_validates_all_experiments():
    registry = load_experiment_registry(DEFAULT_REGISTRY_PATH)
    assert len(registry["experiments"]) >= 10
    for exp in registry["experiments"]:
        spec, _ = get_experiment_spec(exp["experiment_id"], DEFAULT_REGISTRY_PATH)
        assert spec["experiment_id"] == exp["experiment_id"]
        assert spec["optimizer"]["betas"] == [0.9, 0.999]
        assert spec["optimizer"]["param_groups"] == "single_group_baseline"


def test_validate_experiment_spec_rejects_invalid_configs():
    spec, _ = get_experiment_spec("P17-PILOT-B32-CONST3E4", DEFAULT_REGISTRY_PATH)

    bad_batch = json.loads(json.dumps(spec))
    bad_batch["micro_batch_size"] = 7
    with pytest.raises(ValueError, match="effective_batch_size"):
        validate_experiment_spec(bad_batch)

    bad_dir = json.loads(json.dumps(spec))
    bad_dir["checkpoint_dir"] = "checkpoints/shakespeare_continuation"
    with pytest.raises(ValueError, match="checkpoints/phase17"):
        validate_experiment_spec(bad_dir)

    bad_arch = json.loads(json.dumps(spec))
    bad_arch["architecture"]["num_layers"] = 8
    with pytest.raises(ValueError, match="locked baseline"):
        validate_experiment_spec(bad_arch)

    bad_lr = json.loads(json.dumps(spec))
    bad_lr["learning_rate"] = 0.0
    with pytest.raises(ValueError, match="learning_rate"):
        validate_experiment_spec(bad_lr)

    with pytest.raises(KeyError, match="Unknown experiment_id"):
        get_experiment_spec("NONEXISTENT-ID", DEFAULT_REGISTRY_PATH)


def test_cli_parser_and_list_experiments(capsys):
    args = parse_args(["--experiment-id", "P17-B32", "--validate-only", "--device", "cpu"])
    assert args.experiment_id == "P17-B32"
    assert args.validate_only is True
    assert args.resume is False
    assert args.device == "cpu"

    exit_code = main(["--list-experiments"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "P17-PILOT-B32-CONST3E4" in out
    assert "P17-B64" in out

    with pytest.raises(ValueError, match="--experiment-id is required"):
        main([])


def test_optimizer_and_scheduler_builders_match_spec():
    spec_const, _ = get_experiment_spec("P17-PILOT-B32-CONST3E4")
    spec_cos, _ = get_experiment_spec("P17-PILOT-B32-COS3E4")

    model = build_model(spec_const, torch.device("cpu"))
    opt = build_optimizer(model, spec_const)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["betas"] == (0.9, 0.999)
    assert opt.param_groups[0]["weight_decay"] == 0.01
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert build_scheduler(opt, spec_const) is None

    sched = build_scheduler(opt, spec_cos)
    assert sched is not None
    # Verify warmup step 0 -> warmup end -> cosine floor without restarting
    mult = cosine_warmup_multiplier(
        total_updates=spec_cos["max_updates"],
        warmup_updates=spec_cos["warmup"]["updates"],
        min_lr_ratio=0.1,
    )
    assert mult(0) == pytest.approx(1 / 28)
    assert mult(27) == pytest.approx(1.0)
    assert mult(560) == pytest.approx(0.1)


def test_evaluate_detailed_separates_content_and_whitespace(tmp_path):
    tok = BPETokenizer(num_merges=0).train("ab cd ef\n")
    arch = {
        "vocab_size": tok.vocab_size,
        "block_size": 8,
        "embedding_dim": 8,
        "num_heads": 2,
        "num_layers": 1,
        "expansion_factor": 2,
        "dropout": 0.0,
        "tie_weights": True,
        "unique_parameters": None,
    }
    from tasks.model.gpt_model import GPTModel

    model = GPTModel(
        vocab_size=arch["vocab_size"],
        max_seq_len=arch["block_size"],
        embedding_dim=arch["embedding_dim"],
        num_heads=arch["num_heads"],
        num_layers=arch["num_layers"],
        expansion_factor=arch["expansion_factor"],
        dropout=0.0,
        tie_weights=True,
    )
    val_ids = torch.tensor(tok.encode("ab cd ef\n" * 6), dtype=torch.long)
    metrics = evaluate_detailed(
        model=model,
        val_data=val_ids,
        tokenizer=tok,
        block_size=8,
        device=torch.device("cpu"),
        batch_size=4,
    )
    assert metrics["evaluated_targets"] == len(val_ids) - 1
    assert metrics["content_targets"] + metrics["whitespace_targets"] == metrics["evaluated_targets"]
    assert metrics["val_cross_entropy"] > 0
    assert metrics["content_cross_entropy"] > 0
    assert 0.0 <= metrics["content_top1_accuracy"] <= 1.0
    assert 0.0 <= metrics["whitespace_top1_accuracy"] <= 1.0


def test_dry_run_validate_only_performs_zero_updates_and_creates_no_checkpoints():
    spec, registry = get_experiment_spec("P17-PILOT-B32-CONST3E4", DEFAULT_REGISTRY_PATH)
    ckpt_dir = PROJECT_ROOT / spec["checkpoint_dir"]
    out_dir = PROJECT_ROOT / spec["output_dir"]
    monitor = HardwareSafetyMonitor(
        thresholds=HardwareSafetyThresholds(),
        require_gpu=True,
        gpu_probe=_ok_gpu,
        cpu_probe=_ok_cpu,
        ram_probe=_ok_ram,
        disk_probe=_ok_disk,
    )

    result = run_experiment(
        spec,
        registry=registry,
        dry_run=True,
        device_override="cpu",
        safety_monitor=monitor,
        manifest_path=DEFAULT_MANIFEST_PATH,
    )
    assert result["mode"] == "dry_run_validate_only"
    assert result["updates_executed"] == 0
    assert result["checkpoints_created"] == 0
    assert result["unique_parameters"] == 1_271_481
    assert result["train_tokens"] == 570_467
    assert result["validation_tokens"] == 65_721
    assert result["protected_files_verified"] == 9
    assert not ckpt_dir.exists()
    assert not out_dir.exists()

    # Deterministic repeat dry-run produces bit-identical initial weights hash
    result_repeat = run_experiment(
        spec,
        registry=registry,
        dry_run=True,
        device_override="cpu",
        safety_monitor=monitor,
        manifest_path=DEFAULT_MANIFEST_PATH,
    )
    assert result_repeat["initial_weights_sha256"] == result["initial_weights_sha256"]


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"gpu_probe": lambda: {**_ok_gpu(), "gpu_temp_c": 85.0}}, "GPU temperature 85.0C"),
        ({"cpu_probe": lambda: {"cpu_temp_c": 90.0, "cpu_sensor_name": "tz"}}, "CPU temperature 90.0C"),
        ({"ram_probe": lambda: {"ram_used_pct": 90.0, "ram_avail_gib": 1.2}}, "System RAM 90.0%"),
        ({"gpu_probe": lambda: {**_ok_gpu(), "vram_used_mib": 5600.0, "vram_total_mib": 6141.0}}, "VRAM usage"),
        ({"disk_probe": lambda _p: 9.5}, "Available disk 9.50 GiB"),
        ({"gpu_probe": lambda: {**_ok_gpu(), "gpu_thermal_throttling": True}}, "thermal throttling active"),
        ({"cpu_probe": lambda: (_ for _ in ()).throw(RuntimeError("sensor gone"))}, "CPU thermal monitoring unavailable"),
        ({"gpu_probe": lambda: (_ for _ in ()).throw(RuntimeError("nvidia-smi missing"))}, "GPU monitoring unavailable"),
    ],
)
def test_hardware_safety_monitor_enforces_all_stop_conditions(
    overrides,
    expected_fragment,
):
    kwargs = {
        "thresholds": HardwareSafetyThresholds(),
        "require_gpu": True,
        "gpu_probe": _ok_gpu,
        "cpu_probe": _ok_cpu,
        "ram_probe": _ok_ram,
        "disk_probe": _ok_disk,
        **overrides,
    }
    monitor = HardwareSafetyMonitor(**kwargs)
    with pytest.raises(HardwareSafetyStopError, match=expected_fragment):
        monitor.check(disk_path=".", force_poll=True)


def test_hardware_safety_monitor_emits_target_warnings_before_stop():
    monitor = HardwareSafetyMonitor(
        thresholds=HardwareSafetyThresholds(),
        require_gpu=True,
        gpu_probe=lambda: {
            "gpu_temp_c": 81.0,
            "vram_used_mib": 5000.0,
            "vram_total_mib": 6141.0,
            "gpu_thermal_throttling": False,
        },
        cpu_probe=lambda: {"cpu_temp_c": 86.0, "cpu_sensor_name": "tz"},
        ram_probe=lambda: {"ram_used_pct": 78.0, "ram_avail_gib": 3.5},
        disk_probe=lambda _p: 15.0,
    )
    snap = monitor.check(disk_path=".", force_poll=True)
    assert snap.stop_reasons == []
    assert len(snap.warnings) == 5
