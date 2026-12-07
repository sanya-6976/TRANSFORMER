from __future__ import annotations

import difflib
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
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
from tasks.model.generate_text import CHECKPOINT_PATH
from tasks.model.generation import generate
from tasks.model.gpt_model import GPTModel
from tasks.training.evaluate_full_dataset import evaluate_full_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"
CANDIDATE_ROOT = PROJECT_ROOT / "experiments" / "phase13" / "candidate_runs"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase13_7"
JSON_PATH = OUTPUT_DIR / "model_comparison.json"
MARKDOWN_PATH = OUTPUT_DIR / "comparison_report.md"

DEVICE = torch.device("cpu")
CPU_THREADS = 10
INFERENCE_PROMPT = "ROMEO:"
INFERENCE_WARMUPS = 3
INFERENCE_TRIALS = 15
SEQUENCE_METRICS = (
    "unique_token_ratio",
    "repeated_trigram_ratio",
    "newline_ratio",
)

MODEL_SPECS = [
    {
        "model_id": "original_step1850",
        "label": "Original (step 1850)",
        "checkpoint": CHECKPOINT_PATH,
        "candidate_report": None,
    },
    *[
        {
            "model_id": candidate_id,
            "label": candidate_id.replace("continuation-", "").replace(
                "-seed42", ""
            ),
            "checkpoint": CANDIDATE_ROOT / candidate_id / "best_checkpoint.pt",
            "candidate_report": CANDIDATE_ROOT / candidate_id / "report.json",
        }
        for candidate_id in (
            "continuation-500-constant-seed42",
            "continuation-500-cosine-seed42",
            "continuation-1500-constant-seed42",
            "continuation-1500-cosine-seed42",
        )
    ],
]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _model_architecture(checkpoint_config, checkpoint_path):
    experiment_config = checkpoint_config.get("experiment")
    config = (
        experiment_config.get("architecture")
        if isinstance(experiment_config, dict)
        else checkpoint_config
    )
    if not isinstance(config, dict):
        raise TypeError(
            f"Checkpoint has no model architecture: {checkpoint_path}"
        )
    return config


def _read_model_metadata(spec):
    if not spec["checkpoint"].is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {spec['checkpoint']}"
        )

    before_hash = sha256_file(spec["checkpoint"])
    checkpoint = torch.load(
        spec["checkpoint"],
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Invalid checkpoint structure: {spec['checkpoint']}")

    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise TypeError(f"Checkpoint has no model config: {spec['checkpoint']}")

    candidate_report = None
    if spec["candidate_report"] is not None:
        candidate_report = json.loads(
            spec["candidate_report"].read_text(encoding="utf-8")
        )

    return checkpoint, {
        "model_id": spec["model_id"],
        "label": spec["label"],
        "checkpoint_path": str(spec["checkpoint"]),
        "checkpoint_sha256_before": before_hash,
        "checkpoint_step": int(checkpoint["step"]),
        "candidate_report": candidate_report,
    }


def _generation_settings():
    return {
        strategy["name"]: {
            "strategy": strategy["strategy"],
            "temperature": strategy["temperature"],
            "top_k": strategy["top_k"],
            "top_p": strategy["top_p"],
        }
        for strategy in STRATEGIES
    }


def _sample_stability(results):
    by_key = defaultdict(dict)
    for result in results:
        key = (result["prompt_name"], result["strategy"])
        by_key[key][result["seed"]] = result["generated_token_ids"]

    per_strategy = defaultdict(list)
    for (prompt_name, strategy), sequences in by_key.items():
        if len(sequences) != 2:
            raise RuntimeError(
                f"Expected two seeds for {prompt_name}/{strategy}"
            )
        seed_sequences = [sequences[seed] for seed in RANDOM_SEEDS]
        left, right = seed_sequences
        left_set, right_set = set(left), set(right)
        union = left_set | right_set
        per_strategy[strategy].append(
            {
                "prompt_name": prompt_name,
                "exact_match": left == right,
                "token_set_jaccard": (
                    len(left_set & right_set) / len(union) if union else 1.0
                ),
                "sequence_similarity": difflib.SequenceMatcher(
                    None,
                    left,
                    right,
                    autojunk=False,
                ).ratio(),
            }
        )

    summary = {}
    for strategy, pairs in per_strategy.items():
        summary[strategy] = {
            "prompt_pairs": len(pairs),
            "cross_seed_exact_match_rate": statistics.fmean(
                item["exact_match"] for item in pairs
            ),
            "mean_token_set_jaccard": statistics.fmean(
                item["token_set_jaccard"] for item in pairs
            ),
            "mean_sequence_similarity": statistics.fmean(
                item["sequence_similarity"] for item in pairs
            ),
            "per_prompt": pairs,
        }
    return summary


def _generation_summary(results):
    summary = {}
    for strategy in _generation_settings():
        selected = [item for item in results if item["strategy"] == strategy]
        summary[strategy] = {
            "runs": len(selected),
            "metrics": {
                metric: {
                    "mean": statistics.fmean(
                        item["metrics"][metric] for item in selected
                    ),
                    "population_stddev": statistics.pstdev(
                        item["metrics"][metric] for item in selected
                    ),
                }
                for metric in SEQUENCE_METRICS
            },
            "same_seed_repeat_exact_rate": statistics.fmean(
                item["same_seed_repeat_exact"] for item in selected
            ),
        }
    return summary


def _compare_to_original(results):
    original = {
        (
            item["prompt_name"],
            item["seed"],
            item["strategy"],
        ): item["generated_token_ids"]
        for item in results
        if item["model_id"] == "original_step1850"
    }

    comparisons = {}
    candidate_ids = sorted(
        {
            item["model_id"]
            for item in results
            if item["model_id"] != "original_step1850"
        }
    )
    for model_id in candidate_ids:
        candidate = [
            item for item in results if item["model_id"] == model_id
        ]
        similarities = []
        exact_matches = []
        for item in candidate:
            reference = original[
                (item["prompt_name"], item["seed"], item["strategy"])
            ]
            generated = item["generated_token_ids"]
            exact_matches.append(generated == reference)
            similarities.append(
                difflib.SequenceMatcher(
                    None,
                    reference,
                    generated,
                    autojunk=False,
                ).ratio()
            )
        comparisons[model_id] = {
            "matched_runs": len(candidate),
            "exact_match_rate_to_original": statistics.fmean(exact_matches),
            "mean_token_sequence_similarity_to_original": statistics.fmean(
                similarities
            ),
        }
    return comparisons


def _measure_inference(model, tokenizer, block_size):
    prompt_ids = tokenizer.encode(INFERENCE_PROMPT)
    if not prompt_ids or len(prompt_ids) > block_size:
        raise ValueError("Inference prompt is empty or longer than block size")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)

    def run():
        return generate(
            model=model,
            input_ids=input_ids.clone(),
            max_new_tokens=40,
            block_size=block_size,
            strategy="greedy",
        )

    for _ in range(INFERENCE_WARMUPS):
        run()
    durations = []
    for _ in range(INFERENCE_TRIALS):
        started = time.perf_counter()
        generated = run()
        durations.append(time.perf_counter() - started)
        if generated.shape[1] != len(prompt_ids) + 40:
            raise RuntimeError("Unexpected inference generation length")

    median = statistics.median(durations)
    return {
        "device": str(DEVICE),
        "prompt": INFERENCE_PROMPT,
        "new_tokens": 40,
        "warmups": INFERENCE_WARMUPS,
        "trials": INFERENCE_TRIALS,
        "median_latency_seconds": median,
        "p90_latency_seconds": float(
            np.percentile(durations, 90, method="higher")
        ),
        "median_tokens_per_second": 40 / median,
        "trial_latencies_seconds": durations,
    }


def evaluate_models(train_data, validation_data, tokenizer):
    model_records = []
    generation_results = []
    baseline_architecture = None
    baseline_run_results = None

    for spec in MODEL_SPECS:
        checkpoint, metadata = _read_model_metadata(spec)
        config = _model_architecture(
            checkpoint["config"],
            spec["checkpoint"],
        )
        if config.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError(
                f"Tokenizer vocabulary mismatch for {spec['model_id']}"
            )
        if baseline_architecture is None:
            baseline_architecture = {
                key: config[key]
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
            }
        else:
            architecture = {
                key: config[key]
                for key in baseline_architecture
            }
            if architecture != baseline_architecture:
                raise ValueError(
                    f"Model architecture mismatch for {spec['model_id']}"
                )

        model = build_model(config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(DEVICE)
        model.eval()
        if not all(
            bool(torch.isfinite(parameter).all().item())
            for parameter in model.parameters()
        ):
            raise FloatingPointError(
                f"Non-finite model parameter in {spec['model_id']}"
            )

        validation_ce, validation_targets = evaluate_full_dataset(
            model=model,
            data=validation_data,
            block_size=config["block_size"],
            device=DEVICE,
        )
        validation_ppl = math.exp(validation_ce)
        inference = _measure_inference(
            model,
            tokenizer,
            config["block_size"],
        )

        model_record = {
            **metadata,
            "checkpoint_sha256_after": sha256_file(spec["checkpoint"]),
            "checkpoint_file_unchanged": (
                metadata["checkpoint_sha256_before"]
                == sha256_file(spec["checkpoint"])
            ),
            "architecture": baseline_architecture,
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "validation": {
                "cross_entropy": validation_ce,
                "perplexity": validation_ppl,
                "evaluated_next_token_targets": validation_targets,
            },
            "inference": inference,
            "training_experiment": (
                {
                    "additional_updates": checkpoint["step"] - 1850,
                    "schedule": (
                        metadata["candidate_report"]["schedule"]
                        if metadata["candidate_report"]
                        else "original"
                    ),
                    "training_wall_seconds": (
                        metadata["candidate_report"]["training_wall_seconds"]
                        if metadata["candidate_report"]
                        else None
                    ),
                }
            ),
        }

        this_model_results = []
        for strategy in STRATEGIES:
            for prompt_name, prompt in PROMPTS.items():
                for seed in RANDOM_SEEDS:
                    first_run = run_experiment(
                        model,
                        tokenizer,
                        DEVICE,
                        config,
                        prompt,
                        strategy,
                        seed,
                    )
                    repeat_run = run_experiment(
                        model,
                        tokenizer,
                        DEVICE,
                        config,
                        prompt,
                        strategy,
                        seed,
                    )
                    result = {
                        "model_id": spec["model_id"],
                        "prompt_name": prompt_name,
                        "prompt": prompt,
                        **first_run,
                        "same_seed_repeat_exact": (
                            first_run["generated_token_ids"]
                            == repeat_run["generated_token_ids"]
                        ),
                        "same_seed_repeat_metrics_match": (
                            first_run["metrics"] == repeat_run["metrics"]
                        ),
                    }
                    this_model_results.append(result)
                    generation_results.append(result)

        model_record["generation_summary"] = _generation_summary(
            this_model_results
        )
        model_record["generation_stability"] = _sample_stability(
            this_model_results
        )
        model_records.append(model_record)
        if spec["model_id"] == "original_step1850":
            baseline_run_results = this_model_results
        del model, checkpoint

    if not all(
        record["checkpoint_file_unchanged"] for record in model_records
    ):
        raise RuntimeError("An evaluated checkpoint changed during evaluation")

    return {
        "models": model_records,
        "generation_runs": generation_results,
        "generation_comparisons_to_original": _compare_to_original(
            generation_results
        ),
        "baseline_run_results": baseline_run_results,
        "architecture": baseline_architecture,
    }


def build_report(evaluation, tokenizer, train_data, validation_data):
    models = evaluation["models"]
    original = next(
        item for item in models if item["model_id"] == "original_step1850"
    )
    experimental = [
        item for item in models if item["model_id"] != "original_step1850"
    ]
    selected = min(
        experimental,
        key=lambda item: item["validation"]["cross_entropy"],
    )
    original_ce = original["validation"]["cross_entropy"]
    original_ppl = original["validation"]["perplexity"]

    tokenizer_hash = sha256_file(TOKENIZER_PATH)
    train_hash = sha256_file(TRAIN_PATH)
    validation_hash = sha256_file(VALIDATION_PATH)
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "evaluation_protocol": {
            "device": str(DEVICE),
            "cpu_threads": CPU_THREADS,
            "validation_method": (
                "Token-weighted cross-entropy over every next-token target "
                "exactly once using the existing overlapping-window evaluator."
            ),
            "perplexity_method": "exp(validation cross-entropy)",
            "generation_prompts": PROMPTS,
            "generation_seeds": RANDOM_SEEDS,
            "generation_length": MAX_NEW_TOKENS,
            "generation_settings": _generation_settings(),
            "generation_run_count": len(evaluation["generation_runs"]),
            "same_seed_repetitions_per_run": 1,
            "stability_metrics": [
                "same-seed exact reproducibility",
                "cross-seed exact-match rate",
                "cross-seed token-set Jaccard",
                "cross-seed token sequence similarity",
            ],
        },
        "compatibility": {
            "tokenizer_path": str(TOKENIZER_PATH),
            "tokenizer_sha256": tokenizer_hash,
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "train_split_sha256": train_hash,
            "validation_split_sha256": validation_hash,
            "encoded_train_token_count": len(train_data),
            "encoded_validation_token_count": len(validation_data),
            "model_architecture": evaluation["architecture"],
        },
        "models": [
            {
                key: value
                for key, value in model.items()
                if key != "candidate_report"
            }
            for model in models
        ],
        "generation_comparisons_to_original": (
            evaluation["generation_comparisons_to_original"]
        ),
        "generation_runs": evaluation["generation_runs"],
        "selection": {
            "rule": (
                "Lowest token-weighted full-validation cross-entropy among "
                "the four Phase 13.3 candidates."
            ),
            "selected_model_id": selected["model_id"],
            "selected_checkpoint": selected["checkpoint_path"],
            "selected_checkpoint_sha256": (
                selected["checkpoint_sha256_before"]
            ),
            "selected_validation_cross_entropy": (
                selected["validation"]["cross_entropy"]
            ),
            "selected_validation_perplexity": (
                selected["validation"]["perplexity"]
            ),
            "delta_from_original_cross_entropy": (
                selected["validation"]["cross_entropy"] - original_ce
            ),
            "relative_perplexity_change": (
                selected["validation"]["perplexity"] / original_ppl - 1
            ),
        },
        "release_assessment": {
            "version_1_1_justified": False,
            "reason": (
                "The candidate set is single-seed, selection uses the same "
                "validation split, and surface generation metrics do not "
                "establish semantic quality. No independent held-out test "
                "evaluation or human quality review was performed. Keep the "
                "selected checkpoint as an experiment; do not promote it as "
                "a release on this evidence alone."
            ),
        },
        "limitations": [
            "All four continuation candidates share seed 42 and start from the same legacy checkpoint, which had no saved RNG state.",
            "The original and candidate generation runs share the same prompts, seeds, token budget, strategy settings, and current generation implementation.",
            "Cross-seed token overlap is a stability diagnostic, not semantic quality.",
            "No independent test split or human evaluation was run.",
            "The repository has no formal v1.0 Git tag; the original is the fingerprinted Phase 13.1 working-tree artifact baseline.",
        ],
    }

    rows = []
    for model in models:
        gen = model["generation_summary"]
        greedy = gen["greedy"]["metrics"]
        combined = gen["combined"]["metrics"]
        combined_stability = model["generation_stability"]["combined"]
        rows.append(
            "| {label} | {step} | {ce:.4f} | {ppl:.2f} | "
            "{greedy_unique:.3f} | {greedy_repeat:.3f} | "
            "{combined_unique:.3f} | {combined_repeat:.3f} | "
            "{stability:.3f} | {latency:.4f} |".format(
                label=model["label"],
                step=model["checkpoint_step"],
                ce=model["validation"]["cross_entropy"],
                ppl=model["validation"]["perplexity"],
                greedy_unique=greedy["unique_token_ratio"]["mean"],
                greedy_repeat=greedy["repeated_trigram_ratio"]["mean"],
                combined_unique=combined["unique_token_ratio"]["mean"],
                combined_repeat=combined[
                    "repeated_trigram_ratio"
                ]["mean"],
                stability=combined_stability["mean_sequence_similarity"],
                latency=model["inference"]["median_latency_seconds"],
            )
        )

    selected_samples = []
    selected_generation = [
        run
        for run in evaluation["generation_runs"]
        if run["model_id"] == selected["model_id"]
        and run["prompt_name"] == "dialogue"
        and run["strategy"] == "combined"
        and run["seed"] in (42, 123)
    ]
    for run in selected_generation:
        selected_samples.append(
            f"**Seed {run['seed']}:** `{run['continuation']}`"
        )

    markdown = "\n".join(
        [
            "# Phase 13.7–13.8: Comprehensive evaluation and assessment",
            "",
            "## Comparison table",
            "",
            "| Model | Step | Val CE | Val PPL | Greedy unique | Greedy repeated trigrams | Combined unique | Combined repeated trigrams | Combined cross-seed similarity | CPU 40-token median (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows,
            "",
            (
                "Generation averages cover three fixed prompts and seeds 42/123. "
                "The same prompts and decoding parameters were used for each "
                "checkpoint. Surface metrics are diagnostics, not semantic-quality "
                "scores."
            ),
            "",
            "## Selection",
            "",
            (
                f"Selected experiment by minimum full-validation CE: "
                f"`{selected['model_id']}` (`{selected['checkpoint_path']}`). "
                f"CE {selected['validation']['cross_entropy']:.6f}; "
                f"perplexity {selected['validation']['perplexity']:.4f}; "
                f"delta vs original "
                f"{selected['validation']['cross_entropy'] - original_ce:+.6f}."
            ),
            "",
            (
                "The other 1,500-update schedule is close in validation loss and "
                "shows stronger greedy diversity/repetition diagnostics. The "
                "validation advantage alone is not enough to establish a robust "
                "release winner."
            ),
            "",
            "## Matched sample: dialogue prompt, combined strategy",
            "",
            f"Prompt: `{PROMPTS['dialogue']}`",
            "",
            *selected_samples,
            "",
            "## Version 1.1 assessment",
            "",
            (
                "**Not justified by the current evidence.** The selected candidate "
                "improves validation loss, but all model candidates were trained "
                "with one seed and selected on the validation split. There is no "
                "independent held-out evaluation or human assessment of generated "
                "text, and repetition/fragmentation remain visible. Keep the "
                "checkpoint experimental; require multi-seed confirmation and "
                "quality review before a release decision."
            ),
            "",
            "## Compatibility and integrity",
            "",
            (
                f"All five checkpoints loaded strictly with vocabulary size "
                f"{tokenizer.vocab_size}; architecture and tokenizer matched. "
                "Checkpoint hashes were checked before and after evaluation. "
                "No checkpoint was overwritten or promoted."
            ),
            "",
            (
                "Detailed per-prompt/per-seed generations, repeatability results, "
                "checkpoint hashes, validation scores, perplexity, and run "
                "settings are in `model_comparison.json`."
            ),
            "",
        ]
    )
    return report, markdown


def run_evaluation():
    if JSON_PATH.exists() or MARKDOWN_PATH.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing Phase 13.7 evaluation artifact"
        )
    torch.set_num_threads(CPU_THREADS)
    train_data, validation_data, tokenizer = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=VALIDATION_PATH,
        tokenizer_path=TOKENIZER_PATH,
    )
    if not train_data.numel() or not validation_data.numel():
        raise ValueError("Training or validation data is empty")
    if (
        train_data.min().item() < 0
        or train_data.max().item() >= tokenizer.vocab_size
        or validation_data.min().item() < 0
        or validation_data.max().item() >= tokenizer.vocab_size
    ):
        raise ValueError("Dataset contains token IDs outside the vocabulary")

    evaluation = evaluate_models(train_data, validation_data, tokenizer)
    report, markdown = build_report(
        evaluation,
        tokenizer,
        train_data,
        validation_data,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with JSON_PATH.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")
    with MARKDOWN_PATH.open("x", encoding="utf-8") as file:
        file.write(markdown)

    print(f"Compared {len(report['models'])} checkpoints.")
    for model in report["models"]:
        validation = model["validation"]
        print(
            f"{model['model_id']}: CE={validation['cross_entropy']:.6f}, "
            f"PPL={validation['perplexity']:.4f}, "
            f"median latency={model['inference']['median_latency_seconds']:.4f}s"
        )
    print(f"Selected experiment: {report['selection']['selected_model_id']}")
    print(f"Version 1.1 justified: {report['release_assessment']['version_1_1_justified']}")
    print(f"JSON: {JSON_PATH}")
    print(f"Markdown: {MARKDOWN_PATH}")
    return report


if __name__ == "__main__":
    run_evaluation()
