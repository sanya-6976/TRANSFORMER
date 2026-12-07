import argparse
import hashlib
import json
import math
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.evaluate_generation_quality import (
    MAX_NEW_TOKENS,
    PROMPTS,
    RANDOM_SEEDS,
    STRATEGIES,
    run_experiment,
)
from tasks.model.generation import generate
from tasks.model.gpt_model import GPTModel
from tasks.training.checkpoint import load_checkpoint
from tasks.training.evaluate_full_dataset import evaluate_full_dataset
from tasks.training.reproducibility import seed_everything
from tasks.training.trainer import train_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = PROJECT_ROOT / "experiments" / "phase13" / "v1_baseline"
BASELINE_METRICS_PATH = BASELINE_DIR / "metrics.json"
BASELINE_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "shakespeare_continuation"
    / "best_checkpoint.pt"
)
CANDIDATE_ROOT = (
    PROJECT_ROOT / "experiments" / "phase13" / "candidate_runs"
)
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"

SEED = 42
EVAL_INTERVAL = 500
EVAL_ITERS = 10
WARMUP_FRACTION = 0.05
MIN_LR_RATIO = 0.1
CPU_THREADS = 10

SOURCE_FILES = (
    Path(__file__),
    PROJECT_ROOT / "tasks" / "training" / "trainer.py",
    PROJECT_ROOT / "tasks" / "training" / "checkpoint.py",
    PROJECT_ROOT / "tasks" / "training" / "reproducibility.py",
    PROJECT_ROOT / "tasks" / "training" / "evaluate_full_dataset.py",
    PROJECT_ROOT / "tasks" / "model" / "evaluate_generation_quality.py",
    PROJECT_ROOT / "tasks" / "model" / "generation.py",
    PROJECT_ROOT / "tasks" / "model" / "gpt_model.py",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_fingerprint():
    files = {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in SOURCE_FILES
    }
    fingerprint = hashlib.sha256(
        json.dumps(files, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {"sha256": fingerprint, "files": files}


def verify_baseline_artifacts():
    baseline = json.loads(
        BASELINE_METRICS_PATH.read_text(encoding="utf-8")
    )
    expected_hashes = {
        "checkpoint": baseline["model"]["checkpoint_sha256"],
        "tokenizer": baseline["tokenizer_and_data"]["tokenizer"]["sha256"],
        "train_split": baseline["tokenizer_and_data"]["train_split"]["sha256"],
        "validation_split": baseline["tokenizer_and_data"][
            "validation_split"
        ]["sha256"],
    }
    paths = {
        "checkpoint": BASELINE_CHECKPOINT_PATH,
        "tokenizer": TOKENIZER_PATH,
        "train_split": TRAIN_PATH,
        "validation_split": VAL_PATH,
    }
    actual_hashes = {
        name: sha256_file(path).upper()
        for name, path in paths.items()
    }
    mismatches = {
        name: {
            "expected": expected_hashes[name],
            "actual": actual_hashes[name],
        }
        for name in expected_hashes
        if actual_hashes[name] != expected_hashes[name].upper()
    }
    if mismatches:
        raise RuntimeError(
            "Baseline artifacts differ from their Phase 13.1 hashes: "
            f"{mismatches}"
        )
    return baseline, actual_hashes


def cosine_learning_rate_multiplier(updates):
    if updates <= 0:
        raise ValueError("updates must be positive")
    warmup_steps = max(1, round(updates * WARMUP_FRACTION))

    def multiplier(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(
            1.0,
            (step - warmup_steps) / (updates - warmup_steps),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine

    return multiplier


def create_lr_scheduler(optimizer, schedule, updates):
    if schedule == "constant":
        return None
    if schedule != "cosine":
        raise ValueError(f"Unknown learning-rate schedule: {schedule}")
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=cosine_learning_rate_multiplier(updates),
    )


def candidate_id(updates, schedule, seed):
    if updates not in {500, 1500}:
        raise ValueError("updates must be one of the approved values: 500, 1500")
    if schedule not in {"constant", "cosine"}:
        raise ValueError("schedule must be 'constant' or 'cosine'")
    if seed != SEED:
        raise ValueError(f"Only the approved seed {SEED} is supported")
    return f"continuation-{updates}-{schedule}-seed{seed}"


def write_json_exclusive(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
        file.write("\n")


def optimizer_configuration(state):
    group = state["param_groups"][0]
    return {
        key: group[key]
        for key in (
            "lr",
            "betas",
            "eps",
            "weight_decay",
            "amsgrad",
            "maximize",
        )
    }


def build_optimizer(model, config):
    return torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        betas=tuple(config["betas"]),
        eps=config["eps"],
        weight_decay=config["weight_decay"],
        amsgrad=config["amsgrad"],
        maximize=config["maximize"],
    )


def model_fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate_generation(model, tokenizer, config):
    results = []
    for prompt_name, prompt in PROMPTS.items():
        for strategy in STRATEGIES:
            for seed in RANDOM_SEEDS:
                result = run_experiment(
                    model=model,
                    tokenizer=tokenizer,
                    device=torch.device("cpu"),
                    config=config,
                    prompt=prompt,
                    strategy_settings=strategy,
                    seed=seed,
                )
                result["prompt_name"] = prompt_name
                result["prompt"] = prompt
                results.append(result)

    summaries = {}
    for strategy in STRATEGIES:
        name = strategy["name"]
        strategy_results = [
            result for result in results if result["strategy"] == name
        ]
        summaries[name] = {
            metric: sum(
                result["metrics"][metric] for result in strategy_results
            )
            / len(strategy_results)
            for metric in (
                "unique_token_ratio",
                "repeated_trigram_ratio",
                "newline_ratio",
            )
        }
    return {
        "prompts": PROMPTS,
        "seeds": RANDOM_SEEDS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "results": results,
        "strategy_averages": summaries,
        "metric_note": (
            "Surface diversity and repetition metrics are diagnostic; "
            "they do not establish semantic quality."
        ),
    }


def benchmark_inference(model, tokenizer, block_size):
    prompt_ids = tokenizer.encode("ROMEO:")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    latencies = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(3):
                generate(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=40,
                    block_size=block_size,
                    strategy="greedy",
                )
            for _ in range(15):
                start = time.perf_counter()
                generate(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=40,
                    block_size=block_size,
                    strategy="greedy",
                )
                latencies.append(time.perf_counter() - start)
    finally:
        model.train(was_training)

    median_latency = statistics.median(latencies)
    return {
        "device": "cpu",
        "prompt": "ROMEO:",
        "prompt_token_count": len(prompt_ids),
        "new_tokens_per_trial": 40,
        "warmup_trials": 3,
        "timed_trials": len(latencies),
        "median_latency_seconds": median_latency,
        "p90_latency_seconds": float(
            np.percentile(latencies, 90, method="higher")
        ),
        "median_tokens_per_second": 40 / median_latency,
        "trial_latencies_seconds": latencies,
    }


def run_candidate(updates, schedule, seed=SEED):
    run_id = candidate_id(updates, schedule, seed)
    output_dir = CANDIDATE_ROOT / run_id
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to reuse candidate directory: {output_dir}"
        )

    baseline, artifact_hashes = verify_baseline_artifacts()
    if torch.cuda.is_available():
        raise RuntimeError(
            "Phase 13.3 screening is fixed to CPU; CUDA was detected."
        )

    CANDIDATE_ROOT.mkdir(parents=True, exist_ok=True)
    environment = seed_everything(seed=seed, deterministic=True)
    torch.set_num_threads(CPU_THREADS)
    device = torch.device("cpu")

    train_data, val_data, tokenizer = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        tokenizer_path=TOKENIZER_PATH,
    )
    checkpoint = torch.load(
        BASELINE_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    baseline_config = checkpoint["config"]
    if tokenizer.vocab_size != baseline_config["vocab_size"]:
        raise ValueError("Tokenizer vocabulary does not match checkpoint")

    model = GPTModel(
        vocab_size=baseline_config["vocab_size"],
        max_seq_len=baseline_config["block_size"],
        embedding_dim=baseline_config["embedding_dim"],
        num_heads=baseline_config["num_heads"],
        num_layers=baseline_config["num_layers"],
        expansion_factor=baseline_config["expansion_factor"],
        dropout=baseline_config["dropout"],
        tie_weights=baseline_config["tie_weights"],
    ).to(device)
    optimizer_config = optimizer_configuration(
        checkpoint["optimizer_state_dict"]
    )
    optimizer = build_optimizer(model, optimizer_config)
    del checkpoint

    restored = load_checkpoint(
        path=BASELINE_CHECKPOINT_PATH,
        model=model,
        optimizer=optimizer,
        device=device,
    )
    if restored["step"] != baseline["model"]["checkpoint_step"]:
        raise ValueError("Selected baseline checkpoint step changed")
    if restored["scheduler_state_restored"]:
        raise ValueError(
            "Baseline unexpectedly contains scheduler state; "
            "the candidate schedule would not start from its intended state."
        )

    previous_history = restored["history"]
    if not previous_history:
        raise ValueError("Baseline checkpoint has no training history")
    previous_best_loss = min(
        record["val_loss"] for record in previous_history
    )
    start_step = restored["step"] + 1
    max_steps = start_step + updates
    scheduler = create_lr_scheduler(optimizer, schedule, updates)

    metadata = {
        "phase": "13.3",
        "candidate_id": run_id,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "initialization": {
            "type": "continued from selected best checkpoint",
            "checkpoint": str(
                BASELINE_CHECKPOINT_PATH.relative_to(PROJECT_ROOT)
            ),
            "checkpoint_sha256": artifact_hashes["checkpoint"],
            "checkpoint_step": restored["step"],
            "initial_model_state_sha256": model_fingerprint(model),
            "optimizer_state_restored": True,
            "legacy_checkpoint_rng_state_restored": (
                restored["rng_state_restored"]
            ),
            "rng_note": (
                "The source checkpoint has no RNG state. Each candidate "
                "uses the same seed-controlled process setup; this is a "
                "matched start, not exact continuation of the historical "
                "random stream."
            ),
        },
        "experiment": {
            "factor": "additional training updates and learning-rate schedule",
            "additional_updates": updates,
            "global_start_step": start_step,
            "global_final_step": max_steps - 1,
            "schedule": schedule,
            "base_learning_rate": optimizer_config["lr"],
            "cosine_schedule": (
                {
                    "warmup_fraction": WARMUP_FRACTION,
                    "warmup_updates": max(
                        1, round(updates * WARMUP_FRACTION)
                    ),
                    "minimum_learning_rate_ratio": MIN_LR_RATIO,
                    "decay": "cosine after warmup",
                }
                if schedule == "cosine"
                else None
            ),
            "seed": seed,
            "deterministic": True,
            "device": str(device),
            "cpu_threads": CPU_THREADS,
            "batch_size": baseline_config["batch_size"],
            "block_size": baseline_config["block_size"],
            "eval_interval": EVAL_INTERVAL,
            "eval_iters": EVAL_ITERS,
            "max_grad_norm": baseline_config["max_grad_norm"],
            "optimizer": optimizer_config,
            "architecture": {
                key: baseline_config[key]
                for key in (
                    "vocab_size",
                    "block_size",
                    "embedding_dim",
                    "num_heads",
                    "num_layers",
                    "expansion_factor",
                    "dropout",
                    "tie_weights",
                )
            },
        },
        "environment": environment,
        "artifacts": {
            "baseline_checkpoint_sha256": artifact_hashes["checkpoint"],
            "tokenizer_sha256": artifact_hashes["tokenizer"],
            "train_split_sha256": artifact_hashes["train_split"],
            "validation_split_sha256": artifact_hashes["validation_split"],
        },
        "source_fingerprint": source_fingerprint(),
    }
    output_dir.mkdir()
    write_json_exclusive(output_dir / "config.json", metadata)

    print(f"\nCandidate: {run_id}")
    print(f"Output: {output_dir}")
    print(
        f"Starting from global step {start_step}; "
        f"training {updates} additional updates"
    )
    training_started = time.perf_counter()
    history = train_model(
        model=model,
        train_data=train_data,
        val_data=val_data,
        optimizer=optimizer,
        batch_size=baseline_config["batch_size"],
        block_size=baseline_config["block_size"],
        max_steps=max_steps,
        eval_interval=EVAL_INTERVAL,
        eval_iters=EVAL_ITERS,
        device=device,
        max_grad_norm=baseline_config["max_grad_norm"],
        latest_checkpoint_path=output_dir / "latest_checkpoint.pt",
        best_checkpoint_path=output_dir / "best_checkpoint.pt",
        loss_plot_path=output_dir / "training_loss.png",
        extra_config=metadata,
        start_step=start_step,
        initial_history=previous_history,
        best_val_loss=previous_best_loss,
        scheduler=scheduler,
    )
    training_seconds = time.perf_counter() - training_started

    validation_loss, validation_targets = evaluate_full_dataset(
        model=model,
        data=val_data,
        block_size=baseline_config["block_size"],
        device=device,
    )
    generation_report = evaluate_generation(model, tokenizer, baseline_config)
    inference_report = benchmark_inference(
        model=model,
        tokenizer=tokenizer,
        block_size=baseline_config["block_size"],
    )
    latest_checkpoint_path = output_dir / "latest_checkpoint.pt"
    best_checkpoint_path = output_dir / "best_checkpoint.pt"

    report = {
        "candidate_id": run_id,
        "checkpoint_step": max_steps - 1,
        "latest_checkpoint_sha256": sha256_file(latest_checkpoint_path),
        "best_checkpoint_sha256": (
            sha256_file(best_checkpoint_path)
            if best_checkpoint_path.exists()
            else None
        ),
        "additional_updates": updates,
        "schedule": schedule,
        "final_learning_rate": optimizer.param_groups[0]["lr"],
        "training_wall_seconds": training_seconds,
        "full_validation": {
            "cross_entropy": validation_loss,
            "evaluated_next_token_targets": validation_targets,
            "baseline_cross_entropy": baseline["validation_loss"][
                "full_validation_cross_entropy"
            ],
            "delta_from_baseline": (
                validation_loss
                - baseline["validation_loss"]["full_validation_cross_entropy"]
            ),
        },
        "training_history": history,
        "generation_evaluation": generation_report,
        "inference_benchmark": inference_report,
        "diagnostic_note": (
            "Loss, diversity, repetition, and latency are diagnostic "
            "measurements; generation metrics do not establish semantic "
            "quality."
        ),
    }
    write_json_exclusive(output_dir / "generation_evaluation.json", generation_report)
    write_json_exclusive(output_dir / "inference_benchmark.json", inference_report)
    write_json_exclusive(output_dir / "report.json", report)
    print(f"\nCandidate complete: {run_id}")
    print(f"Full validation cross-entropy: {validation_loss:.6f}")
    print(f"Training wall time: {training_seconds:.2f} seconds")
    print(f"Results: {output_dir}")
    return report


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one approved Phase 13.3 duration/schedule candidate."
    )
    parser.add_argument("--updates", type=int, choices=(500, 1500), required=True)
    parser.add_argument(
        "--schedule",
        choices=("constant", "cosine"),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    run_candidate(args.updates, args.schedule, args.seed)


if __name__ == "__main__":
    main()
