"""Isolated, hardware-guarded experiment runner for Phase 17."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from tasks.data.batch_loader import get_batch
from tasks.model.gpt_model import GPTModel
from tasks.model.language_model_loss import LanguageModelLoss
from tasks.tokenizer.bpe_tokenizer import BPETokenizer
from tasks.training.checkpoint import (
    PROJECT_ROOT,
    load_checkpoint,
    save_checkpoint,
)
from tasks.training.grad_diagnostics import GradientStats, clip_and_measure
from tasks.training.hardware_safety import (
    HardwareSafetyMonitor,
    HardwareSafetyStopError,
    HardwareSafetyThresholds,
)
from tasks.training.plot_loss import plot_loss
from tasks.training.reliable_eval import evaluate_sliding_window
from tasks.training.reproducibility import seed_everything

DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "outputs" / "phase17" / "experiment_registry.json"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "outputs" / "phase17" / "baseline_manifest.json"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"

REQUIRED_EXPERIMENT_KEYS = {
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
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_protected_artifacts(manifest_path=DEFAULT_MANIFEST_PATH):
    """Verify all baseline protected artifacts match Phase 17.1 hashes."""
    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(f"Baseline manifest not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    for name, info in manifest.get("protected_files", {}).items():
        path = PROJECT_ROOT / info["path"]
        if not path.exists():
            raise FileNotFoundError(f"Protected artifact missing ({name}): {path}")
        actual_hash = sha256_file(path)
        if actual_hash != info["sha256"] or path.stat().st_size != info["bytes"]:
            raise RuntimeError(
                f"Protected artifact '{name}' failed integrity check at {path}"
            )
    return len(manifest.get("protected_files", {}))


def load_experiment_registry(registry_path=DEFAULT_REGISTRY_PATH):
    path = Path(registry_path)
    if not path.exists():
        raise FileNotFoundError(f"Experiment registry not found: {path}")
    registry = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(registry, dict):
        raise TypeError("Registry root must be a dictionary")
    if not isinstance(registry.get("experiments"), list):
        raise TypeError("Registry must contain an 'experiments' list")
    return registry


def validate_experiment_spec(spec, manifest_path=DEFAULT_MANIFEST_PATH):
    """Validate one experiment specification against Phase 17 isolation rules."""
    if not isinstance(spec, dict):
        raise TypeError("Experiment specification must be a dictionary")

    missing = REQUIRED_EXPERIMENT_KEYS - set(spec)
    if missing:
        raise ValueError(
            "Experiment specification missing required keys: "
            + ", ".join(sorted(missing))
        )

    eff = spec["effective_batch_size"]
    micro = spec["micro_batch_size"]
    accum = spec["accumulation_steps"]
    if eff <= 0 or micro <= 0 or accum <= 0:
        raise ValueError("Batch size and accumulation counts must be positive")
    if micro * accum != eff:
        raise ValueError(
            f"micro_batch_size ({micro}) * accumulation_steps ({accum}) "
            f"must equal effective_batch_size ({eff})"
        )

    arch = spec["architecture"]
    if spec["tokens_per_update"] != eff * arch["block_size"]:
        raise ValueError("tokens_per_update does not match effective_batch_size * block_size")
    if spec["max_updates"] <= 0:
        raise ValueError("max_updates must be positive")
    if spec["max_updates"] * spec["tokens_per_update"] != spec["total_training_tokens"]:
        raise ValueError("total_training_tokens must equal max_updates * tokens_per_update")
    if float(spec["learning_rate"]) <= 0:
        raise ValueError("learning_rate must be positive")
    if float(spec["weight_decay"]) < 0:
        raise ValueError("weight_decay cannot be negative")
    if float(spec["max_grad_norm"]) <= 0:
        raise ValueError("max_grad_norm must be positive")
    betas = spec["optimizer"].get("betas", [])
    if len(betas) != 2 or not all(0.0 < float(b) < 1.0 for b in betas):
        raise ValueError("optimizer.betas must contain two values in (0, 1)")

    out_dir = str(spec["output_dir"]).replace("\\", "/")
    ckpt_dir = str(spec["checkpoint_dir"]).replace("\\", "/")
    if not out_dir.startswith("outputs/phase17/"):
        raise ValueError(f"output_dir must stay isolated under outputs/phase17/: {out_dir}")
    if not ckpt_dir.startswith("checkpoints/phase17/"):
        raise ValueError(
            f"checkpoint_dir must stay isolated under checkpoints/phase17/: {ckpt_dir}"
        )

    manifest_file = Path(manifest_path)
    if manifest_file.exists():
        base = json.loads(manifest_file.read_text(encoding="utf-8"))["baseline_model_config"]
        for key in (
            "num_layers",
            "num_heads",
            "embedding_dim",
            "expansion_factor",
            "block_size",
            "vocab_size",
            "tie_weights",
            "unique_parameters",
        ):
            if arch[key] != base[key]:
                raise ValueError(
                    f"Architecture key '{key}' ({arch[key]}) violates locked baseline ({base[key]})"
                )
        if not spec.get("separate_ablation_flag") and arch["dropout"] != base["dropout"]:
            raise ValueError(
                "Primary experiments must keep baseline dropout=0.0 unless separate_ablation_flag=True"
            )

    return spec


def get_experiment_spec(experiment_id, registry_path=DEFAULT_REGISTRY_PATH):
    registry = load_experiment_registry(registry_path)
    for exp in registry["experiments"]:
        if exp["experiment_id"] == experiment_id:
            validated = validate_experiment_spec(exp)
            return validated, registry
    available = [exp["experiment_id"] for exp in registry["experiments"]]
    raise KeyError(
        f"Unknown experiment_id {experiment_id!r}. Available: {available}"
    )


def build_model(spec, device):
    arch = spec["architecture"]
    model = GPTModel(
        vocab_size=arch["vocab_size"],
        max_seq_len=arch["block_size"],
        embedding_dim=arch["embedding_dim"],
        num_heads=arch["num_heads"],
        num_layers=arch["num_layers"],
        expansion_factor=arch["expansion_factor"],
        dropout=arch["dropout"],
        tie_weights=arch["tie_weights"],
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    if param_count != arch["unique_parameters"]:
        raise RuntimeError(
            f"Constructed model parameter count {param_count} != expected {arch['unique_parameters']}"
        )
    return model


def build_optimizer(model, spec):
    opt_cfg = spec["optimizer"]
    opt_type = opt_cfg["type"]
    if opt_type != "AdamW":
        raise ValueError(f"Unsupported optimizer type: {opt_type}")

    lr = float(spec["learning_rate"])
    betas = tuple(float(b) for b in opt_cfg["betas"])
    eps = float(opt_cfg["eps"])
    weight_decay = float(spec["weight_decay"])
    group_mode = opt_cfg.get("param_groups", "single_group_baseline")

    if group_mode == "single_group_baseline":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
    if group_mode == "decoupled_2d_decay_0d_1d_zero":
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            eps=eps,
        )
    raise ValueError(f"Unsupported optimizer param_groups mode: {group_mode}")


def cosine_warmup_multiplier(total_updates, warmup_updates, min_lr_ratio=0.1):
    """Single-cycle linear warmup + cosine decay multiplier safe for all update counts."""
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
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return multiplier


def build_scheduler(optimizer, spec):
    sched_cfg = spec["scheduler"]
    sched_type = sched_cfg["type"]
    if sched_type == "constant":
        return None
    if sched_type == "cosine_with_linear_warmup":
        warmup_updates = int(spec["warmup"]["updates"])
        min_ratio = float(sched_cfg.get("min_lr_ratio", 0.1))
        fn = cosine_warmup_multiplier(
            total_updates=int(spec["max_updates"]),
            warmup_updates=warmup_updates,
            min_lr_ratio=min_ratio,
        )
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=fn)
    raise ValueError(f"Unsupported scheduler type: {sched_type}")


def evaluate_detailed(model, val_data, tokenizer, block_size, device, batch_size=256):
    """Compute separated overall and whitespace vs content validation metrics."""
    res = evaluate_sliding_window(
        model=model,
        data=val_data,
        block_size=block_size,
        device=device,
        batch_size=batch_size,
        collect_token_nll=True,
        collect_correct=True,
    )
    targets = val_data[1:].cpu()
    token_nll = res["token_nll"]
    token_correct = res["token_correct"]

    ws_ids = [
        tid
        for tok, tid in tokenizer.token_to_id.items()
        if isinstance(tok, str) and tok.isspace()
    ]
    ws_mask = torch.zeros_like(targets, dtype=torch.bool)
    for wid in ws_ids:
        ws_mask |= targets == wid
    content_mask = ~ws_mask

    content_count = int(content_mask.sum().item())
    ws_count = int(ws_mask.sum().item())
    if content_count == 0 or ws_count == 0:
        raise RuntimeError("Validation split must contain both content and whitespace tokens")

    content_ce = float(token_nll[content_mask].double().mean().item())
    content_acc = float(token_correct[content_mask].float().mean().item())
    ws_acc = float(token_correct[ws_mask].float().mean().item())

    return {
        "val_cross_entropy": float(res["cross_entropy"]),
        "val_perplexity": float(res["perplexity"]),
        "content_cross_entropy": content_ce,
        "content_perplexity": math.exp(content_ce),
        "content_top1_accuracy": content_acc,
        "whitespace_top1_accuracy": ws_acc,
        "evaluated_targets": int(res["evaluated_targets"]),
        "content_targets": content_count,
        "whitespace_targets": ws_count,
    }


def _checkpoint_config_payload(spec, env_device):
    return {
        **spec["architecture"],
        "tokenizer_path": str(TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "experiment": {
            "experiment_id": spec["experiment_id"],
            "stage": spec.get("stage"),
            "effective_batch_size": spec["effective_batch_size"],
            "micro_batch_size": spec["micro_batch_size"],
            "accumulation_steps": spec["accumulation_steps"],
            "learning_rate": spec["learning_rate"],
            "weight_decay": spec["weight_decay"],
            "max_grad_norm": spec["max_grad_norm"],
            "max_updates": spec["max_updates"],
            "seed": spec["seed"],
            "device": str(env_device),
            "optimizer": spec["optimizer"],
            "scheduler": spec["scheduler"],
            "warmup": spec["warmup"],
            "architecture": dict(spec["architecture"]),
        },
    }


def _resolve_device(device_override=None):
    if device_override is not None:
        dev = torch.device(device_override)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return dev
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Phase 17 GPU experiments require '.venv-gpu' with CUDA."
        )
    return torch.device("cuda:0")


def run_experiment(
    spec,
    registry=None,
    *,
    dry_run=False,
    resume=False,
    device_override=None,
    safety_monitor=None,
    manifest_path=DEFAULT_MANIFEST_PATH,
    train_path=TRAIN_PATH,
    val_path=VAL_PATH,
    tokenizer_path=TOKENIZER_PATH,
):
    """Validate configuration or execute guarded GPU training for one experiment."""
    validated_spec = validate_experiment_spec(spec, manifest_path=manifest_path)
    protected_count = verify_protected_artifacts(manifest_path=manifest_path)
    device = _resolve_device(device_override)

    ckpt_dir = PROJECT_ROOT / validated_spec["checkpoint_dir"]
    out_dir = PROJECT_ROOT / validated_spec["output_dir"]
    latest_ckpt = ckpt_dir / "latest_checkpoint.pt"
    best_ckpt = ckpt_dir / "best_checkpoint.pt"

    if not dry_run and not resume:
        for path in (latest_ckpt, best_ckpt):
            if path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing checkpoint without --resume: {path}"
                )

    if not torch.cuda.is_initialized():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(seed=int(validated_spec["seed"]), deterministic=True)

    thresholds = HardwareSafetyThresholds.from_registry_dict(
        (registry or {}).get("hardware_safety")
    )
    monitor = safety_monitor or HardwareSafetyMonitor(
        thresholds=thresholds,
        require_gpu=(device.type == "cuda"),
    )
    preflight_snapshot = monitor.check(disk_path=PROJECT_ROOT, force_poll=True)

    tokenizer = BPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != validated_spec["architecture"]["vocab_size"]:
        raise ValueError(
            f"Tokenizer vocab_size {tokenizer.vocab_size} != expected {validated_spec['architecture']['vocab_size']}"
        )

    train_text = Path(train_path).read_text(encoding="utf-8")
    val_text = Path(val_path).read_text(encoding="utf-8")
    train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)

    model = build_model(validated_spec, device)
    optimizer = build_optimizer(model, validated_spec)
    scheduler = build_scheduler(optimizer, validated_spec)

    if dry_run:
        param_devices = sorted({str(p.device) for p in model.parameters()})
        initial_state_hash = hashlib.sha256(
            b"".join(
                p.detach().cpu().contiguous().numpy().tobytes()
                for p in model.parameters()
            )
        ).hexdigest()
        return {
            "mode": "dry_run_validate_only",
            "experiment_id": validated_spec["experiment_id"],
            "device": str(device),
            "param_devices": param_devices,
            "unique_parameters": sum(p.numel() for p in model.parameters()),
            "train_tokens": len(train_data),
            "validation_tokens": len(val_data),
            "updates_executed": 0,
            "checkpoints_created": 0,
            "protected_files_verified": protected_count,
            "initial_weights_sha256": initial_state_hash,
            "preflight_telemetry": preflight_snapshot.to_dict(),
        }

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_payload = _checkpoint_config_payload(validated_spec, device)

    start_update = 0
    history = []
    best_val_loss = float("inf")
    if resume:
        restored = load_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler,
        )
        start_update = int(restored["step"]) + 1
        history = list(restored.get("history") or [])
        best_val_loss = min(
            (float(r["val_loss"]) for r in history if "val_loss" in r),
            default=float("inf"),
        )

    micro_bs = int(validated_spec["micro_batch_size"])
    accum_steps = int(validated_spec["accumulation_steps"])
    block_size = int(validated_spec["architecture"]["block_size"])
    max_updates = int(validated_spec["max_updates"])
    max_grad_norm = float(validated_spec["max_grad_norm"])
    eval_cfg = validated_spec["evaluation"]
    eval_interval = int(eval_cfg["full_val_interval_updates"])
    eval_batch_size = int(eval_cfg["eval_batch_size"])
    loss_fn = LanguageModelLoss()
    grad_stats = GradientStats(
        max_norm=max_grad_norm,
        accumulation_steps=accum_steps,
        micro_batch_size=micro_bs,
        block_size=block_size,
    )
    jsonl_path = out_dir / "metrics_history.jsonl"
    loss_plot_path = out_dir / "training_loss.png"

    completed_updates = start_update
    stop_reason = "completed_target_updates"
    started_at = time.perf_counter()

    def _run_eval_and_save(step_idx, recent_train_loss):
        nonlocal best_val_loss
        metrics = evaluate_detailed(
            model=model,
            val_data=val_data,
            tokenizer=tokenizer,
            block_size=block_size,
            device=device,
            batch_size=eval_batch_size,
        )
        elapsed_s = time.perf_counter() - started_at
        tokens_seen = (step_idx + 1) * int(validated_spec["tokens_per_update"])
        record = {
            "step": step_idx,
            "train_loss": float(recent_train_loss),
            "val_loss": float(metrics["val_cross_entropy"]),
            "tokens_seen": tokens_seen,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_seconds": round(elapsed_s, 3),
            **metrics,
            "grad_stats_so_far": grad_stats.summary(),
        }
        history.append(record)
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            step=step_idx,
            history=history,
            path=latest_ckpt,
            config=config_payload,
            scheduler=scheduler,
        )
        if metrics["val_cross_entropy"] < best_val_loss:
            best_val_loss = float(metrics["val_cross_entropy"])
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=step_idx,
                history=history,
                path=best_ckpt,
                config=config_payload,
                scheduler=scheduler,
            )
        plot_loss(history=history, save_path=loss_plot_path)
        return record

    try:
        for update_idx in range(start_update, max_updates):
            monitor.check(disk_path=ckpt_dir, force_poll=False)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(accum_steps):
                x, y = get_batch(
                    data=train_data,
                    batch_size=micro_bs,
                    block_size=block_size,
                    device=device,
                )
                logits = model(x)
                raw_loss = loss_fn(logits, y)
                accum_loss += float(raw_loss.item())
                (raw_loss / accum_steps).backward()

            clip_stat = clip_and_measure(model, max_norm=max_grad_norm)
            grad_stats.record(clip_stat)
            if not clip_stat["finite"]:
                raise FloatingPointError("Non-finite gradients detected before optimizer step")

            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            completed_updates = update_idx + 1

            is_eval = (update_idx % eval_interval == 0) or (update_idx == max_updates - 1)
            if is_eval:
                monitor.check(disk_path=ckpt_dir, force_poll=True)
                _run_eval_and_save(update_idx, accum_loss / accum_steps)

    except (HardwareSafetyStopError, torch.cuda.OutOfMemoryError, KeyboardInterrupt) as exc:
        stop_reason = f"{type(exc).__name__}: {exc}"
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if completed_updates > start_update:
            try:
                disk_ok = (
                    monitor.disk_probe(ckpt_dir) >= thresholds.disk_free_gib_stop
                )
            except (OSError, RuntimeError, ValueError):
                disk_ok = False
            if disk_ok:
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    step=completed_updates - 1,
                    history=history,
                    path=latest_ckpt,
                    config=config_payload,
                    scheduler=scheduler,
                )

    total_wall_s = time.perf_counter() - started_at
    total_tokens_done = (completed_updates - start_update) * int(
        validated_spec["tokens_per_update"]
    )
    summary = {
        "experiment_id": validated_spec["experiment_id"],
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "stop_reason": stop_reason,
        "completed_updates": completed_updates,
        "target_updates": max_updates,
        "tokens_processed_this_run": total_tokens_done,
        "wall_seconds": round(total_wall_s, 3),
        "throughput_tokens_per_sec": (
            round(total_tokens_done / total_wall_s, 2) if total_wall_s > 0 else 0.0
        ),
        "best_val_loss": best_val_loss,
        "grad_stats": grad_stats.summary(),
        "latest_telemetry": (
            monitor.latest_snapshot.to_dict()
            if monitor.latest_snapshot is not None
            else None
        ),
        "latest_checkpoint": str(latest_ckpt),
        "best_checkpoint": str(best_ckpt),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Phase 17 guarded experiment runner."
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Path to outputs/phase17/experiment_registry.json",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
        help="Experiment ID from experiment_registry.json",
    )
    parser.add_argument(
        "--list-experiments",
        action="store_true",
        help="List all experiment IDs in the registry and exit.",
    )
    parser.add_argument(
        "--validate-only",
        "--dry-run",
        dest="validate_only",
        action="store_true",
        help="Validate config, hardware telemetry, and model/optimizer/scheduler init with ZERO updates or checkpoints.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted experiment from its latest_checkpoint.pt.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override (e.g., cuda:0 or cpu for dry-run tests).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.list_experiments:
        reg = load_experiment_registry(args.registry)
        for exp in reg["experiments"]:
            print(f"{exp['experiment_id']}\t{exp.get('stage', '')}")
        return 0

    if not args.experiment_id:
        raise ValueError("--experiment-id is required unless --list-experiments is set")

    spec, registry = get_experiment_spec(args.experiment_id, args.registry)
    result = run_experiment(
        spec,
        registry=registry,
        dry_run=args.validate_only,
        resume=args.resume,
        device_override=args.device,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
