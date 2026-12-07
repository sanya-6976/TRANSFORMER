from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.training.evaluate_full_dataset import evaluate_full_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_ROOT = PROJECT_ROOT / "experiments" / "phase13" / "candidate_runs"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase14_1"
JSON_PATH = OUTPUT_DIR / "evaluation_discrepancy.json"
MARKDOWN_PATH = OUTPUT_DIR / "evaluation_discrepancy.md"
DEVICE = torch.device("cpu")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def architecture_from_checkpoint(checkpoint):
    config = checkpoint["config"]
    experiment = config.get("experiment")
    if isinstance(experiment, dict) and "architecture" in experiment:
        return experiment["architecture"]
    return config


def evaluate_checkpoint(path, validation_data):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = architecture_from_checkpoint(checkpoint)
    model = GPTModel(
        vocab_size=config["vocab_size"],
        max_seq_len=config["block_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        expansion_factor=config["expansion_factor"],
        dropout=config["dropout"],
        tie_weights=config["tie_weights"],
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()
    cross_entropy, targets = evaluate_full_dataset(
        model,
        validation_data,
        config["block_size"],
        DEVICE,
    )
    perplexity = math.exp(cross_entropy)
    return {
        "checkpoint_step": int(checkpoint["step"]),
        "checkpoint_sha256": sha256_file(path),
        "cross_entropy": cross_entropy,
        "perplexity": perplexity,
        "evaluated_next_token_targets": targets,
    }


def run_investigation():
    if JSON_PATH.exists() or MARKDOWN_PATH.exists():
        raise FileExistsError("Refusing to overwrite Phase 14.1 artifacts")

    train_data, validation_data, tokenizer = prepare_bpe_data(
        train_path=PROJECT_ROOT / "data" / "processed" / "train.txt",
        val_path=PROJECT_ROOT / "data" / "processed" / "validation.txt",
        tokenizer_path=PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json",
    )
    del train_data

    candidates = []
    for candidate_dir in sorted(CANDIDATE_ROOT.iterdir()):
        if not candidate_dir.is_dir():
            continue
        report_path = candidate_dir / "report.json"
        if not report_path.exists():
            continue
        historical = json.loads(report_path.read_text(encoding="utf-8"))
        best = evaluate_checkpoint(
            candidate_dir / "best_checkpoint.pt",
            validation_data,
        )
        latest = evaluate_checkpoint(
            candidate_dir / "latest_checkpoint.pt",
            validation_data,
        )
        historical_ce = historical["full_validation"]["cross_entropy"]
        candidates.append(
            {
                "candidate_id": candidate_dir.name,
                "historical_report": historical_ce,
                "historical_matches_latest": (
                    abs(historical_ce - latest["cross_entropy"]) < 1e-6
                ),
                "historical_matches_best": (
                    abs(historical_ce - best["cross_entropy"]) < 1e-6
                ),
                "latest": latest,
                "best": best,
                "difference_latest_minus_best": (
                    latest["cross_entropy"] - best["cross_entropy"]
                ),
            }
        )

    report = {
        "root_cause": (
            "Historical candidates evaluated the in-memory model after the "
            "training loop, which corresponds to latest_checkpoint.pt. "
            "Phase 13.7 initially compared best_checkpoint.pt."
        ),
        "validation_targets": len(validation_data) - 1,
        "vocabulary_size": tokenizer.vocab_size,
        "candidates": candidates,
    }

    lines = [
        "# Phase 14.1 evaluation discrepancy",
        "",
        "The historical reports score the in-memory/latest model.",
        "The Phase 13.7 comparison initially scored saved best checkpoints.",
        "",
        "| Candidate | Historical report CE | Latest step/CE | Best step/CE | Historical matches |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for candidate in candidates:
        latest = candidate["latest"]
        best = candidate["best"]
        match = (
            "latest"
            if candidate["historical_matches_latest"]
            else "best"
            if candidate["historical_matches_best"]
            else "neither"
        )
        lines.append(
            f"| `{candidate['candidate_id']}` "
            f"| {candidate['historical_report']:.6f} "
            f"| {latest['checkpoint_step']} / {latest['cross_entropy']:.6f} "
            f"| {best['checkpoint_step']} / {best['cross_entropy']:.6f} "
            f"| {match} |"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with JSON_PATH.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    with MARKDOWN_PATH.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")
    return report


if __name__ == "__main__":
    report = run_investigation()
    print(json.dumps(report, indent=2))
