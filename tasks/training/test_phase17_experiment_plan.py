from __future__ import annotations

import json
import math
from pathlib import Path

from tasks.model.gpt_model import GPTModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT_ROOT / "outputs" / "phase17" / "experiment_registry.json"
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "phase17" / "baseline_manifest.json"


def _load_registry():
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _single_cycle_cosine_multiplier(total_updates, warmup_updates, min_ratio=0.1):
    """Reference Phase 17.3 scheduler math avoiding Phase 14 zero-division."""
    if total_updates <= 0:
        raise ValueError("total_updates must be positive")
    if warmup_updates < 0:
        raise ValueError("warmup_updates cannot be negative")

    def multiplier(step):
        if warmup_updates > 0 and step < warmup_updates:
            return (step + 1) / warmup_updates
        if total_updates <= warmup_updates:
            return 1.0
        progress = min(
            1.0,
            (step - warmup_updates) / (total_updates - warmup_updates),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return multiplier


def test_registry_schema_and_isolation_paths():
    registry = _load_registry()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assert registry["dataset_specification"]["train_tokens"] == manifest["dataset_counts"]["train_tokens"]
    assert registry["dataset_specification"]["validation_tokens"] == manifest["dataset_counts"]["validation_tokens"]
    assert len(registry["tracked_evaluation_metrics"]) == 8

    required_fields = {
        "experiment_id",
        "purpose",
        "architecture",
        "effective_batch_size",
        "micro_batch_size",
        "accumulation_steps",
        "learning_rate",
        "optimizer",
        "weight_decay",
        "scheduler",
        "warmup",
        "epoch_target",
        "seed",
        "evaluation",
        "output_dir",
        "checkpoint_dir",
        "acceptance_criteria",
        "command",
    }

    seen_ids = set()
    seen_out = set()
    seen_ckpt = set()
    for exp in registry["experiments"]:
        missing = required_fields - set(exp)
        assert not missing, f"{exp.get('experiment_id')} missing {missing}"
        assert exp["experiment_id"] not in seen_ids
        seen_ids.add(exp["experiment_id"])

        assert exp["micro_batch_size"] * exp["accumulation_steps"] == exp["effective_batch_size"]
        assert exp["tokens_per_update"] == exp["effective_batch_size"] * exp["architecture"]["block_size"]
        assert exp["max_updates"] * exp["tokens_per_update"] == exp["total_training_tokens"]

        out_dir = exp["output_dir"]
        ckpt_dir = exp["checkpoint_dir"]
        assert out_dir.startswith("outputs/phase17/")
        assert ckpt_dir.startswith("checkpoints/phase17/")
        assert out_dir not in seen_out
        assert ckpt_dir not in seen_ckpt
        seen_out.add(out_dir)
        seen_ckpt.add(ckpt_dir)

        arch = exp["architecture"]
        base = manifest["baseline_model_config"]
        for key in ("num_layers", "num_heads", "embedding_dim", "expansion_factor", "block_size", "vocab_size", "tie_weights", "unique_parameters"):
            assert arch[key] == base[key]
        if not exp.get("separate_ablation_flag"):
            assert arch["dropout"] == 0.0


def test_b32_and_b64_have_exact_equal_token_exposure_and_eval_cadence():
    by_id = {exp["experiment_id"]: exp for exp in _load_registry()["experiments"]}
    b32 = by_id["P17-B32"]
    b64 = by_id["P17-B64"]

    assert b32["effective_batch_size"] == 32
    assert b64["effective_batch_size"] == 64
    assert b32["tokens_per_update"] == 2048
    assert b64["tokens_per_update"] == 4096

    # Equal total training token exposure across 20 epochs & 15-epoch milestone
    assert b32["total_training_tokens"] == b64["total_training_tokens"] == 11_411_456
    assert b32["max_updates"] == 2 * b64["max_updates"] == 5572
    assert b32["stage_checkpoints_updates"]["15_epochs"] * 2048 == b64["stage_checkpoints_updates"]["15_epochs"] * 4096 == 8_560_640

    # Equal evaluation cadence in tokens (286,720 tokens = ~0.5 epochs)
    eval_tok_b32 = b32["evaluation"]["full_val_interval_updates"] * b32["tokens_per_update"]
    eval_tok_b64 = b64["evaluation"]["full_val_interval_updates"] * b64["tokens_per_update"]
    assert eval_tok_b32 == eval_tok_b64 == 286_720
    assert b32["evaluation"]["expected_eval_events"] == b64["evaluation"]["expected_eval_events"] == 41

    # Equal warmup token exposure (~570k tokens = 1 epoch)
    assert b32["warmup"]["updates"] * 2048 == 571_392
    assert b64["warmup"]["updates"] * 4096 == 569_344

    # Fair-comparison control: matched hyperparameters except batch size / schedule scaling steps
    assert b32["learning_rate"] == b64["learning_rate"]
    assert b32["seed"] == b64["seed"] == 42
    assert b32["weight_decay"] == b64["weight_decay"] == 0.01
    assert b32["optimizer"]["betas"] == b64["optimizer"]["betas"] == [0.9, 0.999]
    assert b32["optimizer"]["param_groups"] == b64["optimizer"]["param_groups"] == "single_group_baseline"
    assert b32["micro_batch_size"] == 8
    assert b64["micro_batch_size"] == 8

    safety = _load_registry()["hardware_safety"]["stop_conditions"]
    assert safety["gpu_temp_c_stop"] == 85.0
    assert safety["cpu_temp_c_stop"] == 90.0
    assert safety["ram_pct_stop"] == 90.0
    assert safety["vram_pct_stop"] == 90.0
    assert safety["disk_free_gib_stop"] == 10.0
    assert safety["stop_on_monitoring_unavailable"] is True


def test_weight_decay_parameter_partitioning_matches_baseline_gpt_model():
    model = GPTModel(
        vocab_size=569,
        max_seq_len=64,
        embedding_dim=128,
        num_heads=4,
        num_layers=6,
        expansion_factor=4,
        dropout=0.0,
        tie_weights=True,
    )
    unique = list({id(p): (name, p) for name, p in model.named_parameters()}.values())
    decay_params = [p for _, p in unique if p.ndim >= 2]
    no_decay_params = [p for _, p in unique if p.ndim < 2]

    assert len(unique) == 77
    assert sum(p.numel() for _, p in unique) == 1_271_481
    assert len(decay_params) == 26
    assert sum(p.numel() for p in decay_params) == 1_260_672
    assert len(no_decay_params) == 51
    assert sum(p.numel() for p in no_decay_params) == 10_809


def test_single_cycle_cosine_scheduler_math_is_safe_on_edge_cases():
    # Must not divide by zero when total_updates == warmup_updates (e.g. 1 update)
    fn_one = _single_cycle_cosine_multiplier(total_updates=1, warmup_updates=1, min_ratio=0.1)
    assert fn_one(0) == 1.0

    # Standard 20-epoch P17-B64 schedule
    fn = _single_cycle_cosine_multiplier(total_updates=2786, warmup_updates=139, min_ratio=0.1)
    assert fn(0) == 1 / 139
    assert fn(138) == 1.0
    assert fn(139) == 1.0
    assert abs(fn(2786) - 0.1) < 1e-12
