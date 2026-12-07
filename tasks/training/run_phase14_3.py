from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import torch

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.training.checkpoint import load_checkpoint
from tasks.training.evaluate_full_dataset import evaluate_full_dataset
from tasks.training.reproducibility import seed_everything
from tasks.training.run_phase13_experiment import (
    BASELINE_CHECKPOINT_PATH,
    create_lr_scheduler,
)
from tasks.training.trainer import train_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"
OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "phase14" / "multiseed"
SEEDS = (43, 44)
SCHEDULES = ("constant", "cosine")
UPDATES = 1500
CPU_THREADS = 10


def build_model(config):
    return GPTModel(
        vocab_size=config["vocab_size"],
        max_seq_len=config["block_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        expansion_factor=config["expansion_factor"],
        dropout=config["dropout"],
        tie_weights=config["tie_weights"],
    )


def run_one(schedule, seed):
    run_id = f"continuation-{UPDATES}-{schedule}-seed{seed}"
    output_dir = OUTPUT_ROOT / run_id
    if output_dir.exists():
        raise FileExistsError(f"Refusing to reuse run directory: {output_dir}")

    torch.set_num_threads(CPU_THREADS)
    seed_everything(seed=seed, deterministic=True)
    device = torch.device("cpu")
    train_data, validation_data, tokenizer = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=VALIDATION_PATH,
        tokenizer_path=TOKENIZER_PATH,
    )

    checkpoint = torch.load(
        BASELINE_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["config"]
    if config["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("Tokenizer vocabulary mismatch")

    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=0.01,
    )
    restored = load_checkpoint(
        BASELINE_CHECKPOINT_PATH,
        model,
        optimizer,
        device=device,
    )
    if restored["step"] != 1850:
        raise ValueError("Unexpected baseline checkpoint step")

    start_step = restored["step"] + 1
    max_steps = start_step + UPDATES
    previous_history = restored["history"]
    best_val_loss = min(
        record["val_loss"] for record in previous_history
    )
    scheduler = create_lr_scheduler(optimizer, schedule, UPDATES)

    output_dir.mkdir(parents=True)
    latest_path = output_dir / "latest_checkpoint.pt"
    best_path = output_dir / "best_checkpoint.pt"
    started = time.perf_counter()
    history = train_model(
        model=model,
        train_data=train_data,
        val_data=validation_data,
        optimizer=optimizer,
        batch_size=config["batch_size"],
        block_size=config["block_size"],
        max_steps=max_steps,
        eval_interval=500,
        eval_iters=10,
        device=device,
        max_grad_norm=config["max_grad_norm"],
        latest_checkpoint_path=latest_path,
        best_checkpoint_path=best_path,
        loss_plot_path=output_dir / "training_loss.png",
        extra_config={
            "phase": "14.3",
            "candidate_id": run_id,
            "experiment": {
                "seed": seed,
                "schedule": schedule,
                "additional_updates": UPDATES,
                "architecture": {
                    "vocab_size": config["vocab_size"],
                    "block_size": config["block_size"],
                    "embedding_dim": config["embedding_dim"],
                    "num_heads": config["num_heads"],
                    "num_layers": config["num_layers"],
                    "expansion_factor": config["expansion_factor"],
                    "dropout": config["dropout"],
                    "tie_weights": config["tie_weights"],
                },
            },
        },
        start_step=start_step,
        initial_history=previous_history,
        best_val_loss=best_val_loss,
        scheduler=scheduler,
    )
    elapsed = time.perf_counter() - started

    cross_entropy, targets = evaluate_full_dataset(
        model,
        validation_data,
        config["block_size"],
        device,
    )
    report = {
        "candidate_id": run_id,
        "seed": seed,
        "schedule": schedule,
        "additional_updates": UPDATES,
        "final_step": max_steps - 1,
        "training_wall_seconds": elapsed,
        "full_validation": {
            "cross_entropy": cross_entropy,
            "perplexity": math.exp(cross_entropy),
            "evaluated_next_token_targets": targets,
        },
        "training_history": history,
    }
    with (output_dir / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    return report


def main():
    if torch.cuda.is_available():
        raise RuntimeError("Phase 14.3 verification is fixed to CPU")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    reports = []
    for schedule in SCHEDULES:
        for seed in SEEDS:
            reports.append(run_one(schedule, seed))

    for schedule in SCHEDULES:
        schedule_reports = [
            report
            for report in reports
            if report["schedule"] == schedule
        ]
        scores = [
            report["full_validation"]["cross_entropy"]
            for report in schedule_reports
        ]
        print(schedule, scores, "mean", statistics.mean(scores), "range", max(scores) - min(scores))


if __name__ == "__main__":
    main()
