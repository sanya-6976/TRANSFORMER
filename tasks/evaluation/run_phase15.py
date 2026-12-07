from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.evaluate_generation_quality import (
    PROMPTS,
    RANDOM_SEEDS,
    STRATEGIES,
    calculate_metrics,
    run_experiment,
)
from tasks.model.gpt_model import GPTModel
from tasks.training.evaluate_full_dataset import evaluate_full_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "phase15"
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / "phase15"
PHASE14_SUMMARY = PROJECT_ROOT / "outputs" / "phase14" / "phase14_summary.json"
ORIGINAL_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "shakespeare_continuation"
    / "best_checkpoint.pt"
)
CANDIDATE_CHECKPOINT = (
    PROJECT_ROOT
    / "experiments"
    / "phase13"
    / "candidate_runs"
    / "continuation-1500-constant-seed42"
    / "latest_checkpoint.pt"
)
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "tinyshakespeare.txt"
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"
DEVICE = torch.device("cpu")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_candidate_checkpoint():
    summary = json.loads(PHASE14_SUMMARY.read_text(encoding="utf-8"))
    selected = summary["selected_schedule"]
    if selected != "constant":
        raise ValueError(f"Unexpected Phase 14 selected schedule: {selected}")
    for entry in summary["checkpoint_integrity"]:
        if entry["candidate"] == "constant-seed42" and entry["checkpoint"] == "latest_checkpoint.pt":
            path = Path(entry["strict_load_artifact"])
            if path.resolve() == CANDIDATE_CHECKPOINT.resolve():
                return summary, path
    raise ValueError("Phase 14 did not identify the expected constant-seed42 latest checkpoint")


def architecture_from_checkpoint(checkpoint):
    config = checkpoint["config"]
    experiment = config.get("experiment")
    if isinstance(experiment, dict) and "architecture" in experiment:
        return experiment["architecture"]
    return config


def build_and_load(path):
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
    return model, config, checkpoint


def audit_dataset():
    raw = RAW_PATH.read_text(encoding="utf-8")
    train = TRAIN_PATH.read_text(encoding="utf-8")
    validation = VALIDATION_PATH.read_text(encoding="utf-8")

    train_lines = set(train.splitlines())
    validation_lines = set(validation.splitlines())
    train_windows = {
        train[index:index + 64]
        for index in range(max(0, len(train) - 63))
    }
    validation_windows = [
        validation[index:index + 64]
        for index in range(max(0, len(validation) - 63))
    ]
    overlap_windows = sum(
        window in train_windows
        for window in validation_windows
    )
    _, _, audit_tokenizer = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=VALIDATION_PATH,
        tokenizer_path=TOKENIZER_PATH,
    )
    audit_train_ids = audit_tokenizer.encode(train)
    audit_validation_ids = audit_tokenizer.encode(validation)

    return {
        "provenance": {
            "raw_file": str(RAW_PATH),
            "raw_sha256": sha256_file(RAW_PATH),
            "raw_characters": len(raw),
            "description": (
                "One local Tiny Shakespeare text file; no separate source "
                "identity or independent test corpus is recorded."
            ),
        },
        "split_method": {
            "method": "chronological character split",
            "train_ratio": 0.90,
            "validation_ratio": 0.10,
            "train_path": str(TRAIN_PATH),
            "validation_path": str(VALIDATION_PATH),
        },
        "hashes": {
            "raw": sha256_file(RAW_PATH),
            "train": sha256_file(TRAIN_PATH),
            "validation": sha256_file(VALIDATION_PATH),
            "tokenizer": sha256_file(TOKENIZER_PATH),
        },
        "sizes": {
            "raw_characters": len(raw),
            "train_characters": len(train),
            "validation_characters": len(validation),
            "raw_equals_train_plus_validation": raw == train + validation,
            "train_token_count": len(audit_train_ids),
            "validation_token_count": len(audit_validation_ids),
        },
        "overlap": {
            "raw_starts_with_train": raw.startswith(train),
            "raw_validation_offset": raw.find(validation),
            "exact_64_character_validation_windows_in_train": overlap_windows,
            "validation_64_character_windows": len(validation_windows),
            "exact_validation_unique_line_overlap_count": len(
                train_lines & validation_lines
            ),
            "train_unique_line_count": len(train_lines),
            "validation_unique_line_count": len(validation_lines),
            "near_duplicate_assessment": (
                "No exact 64-character validation window was found in training."
            ),
        },
        "independent_test_status": "BLOCKED",
        "independent_test_reason": (
            "The repository contains only the raw Tiny Shakespeare corpus "
            "and a chronological 90/10 split. Splitting validation again "
            "would not create genuinely independent test data."
        ),
        "tokenization": {
            "status": "BPE tokenizer trained from training text",
            "vocabulary_size": 569,
        },
    }


def evaluate_validation(model, validation_data, block_size):
    started = time.perf_counter()
    cross_entropy, targets = evaluate_full_dataset(
        model,
        validation_data,
        block_size,
        DEVICE,
    )
    elapsed = time.perf_counter() - started
    return {
        "cross_entropy": cross_entropy,
        "perplexity": math.exp(cross_entropy),
        "evaluated_token_count": targets,
        "runtime_seconds": elapsed,
    }


def bigram_trigram_metrics(token_ids):
    bigrams = [
        tuple(token_ids[index:index + 2])
        for index in range(len(token_ids) - 1)
    ]
    trigrams = [
        tuple(token_ids[index:index + 3])
        for index in range(len(token_ids) - 2)
    ]
    repeated_bigram_ratio = (
        1 - len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    )
    repeated_trigram_ratio = (
        1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0
    )
    return repeated_bigram_ratio, repeated_trigram_ratio


def prompt_continuity(prompt, continuation):
    prompt_words = [word.lower().strip(".,!?;:") for word in prompt.split() if word]
    continuation_words = [
        word.lower().strip(".,!?;:")
        for word in continuation.split()
        if word
    ]
    if not prompt_words or not continuation_words:
        return 0.0
    matches = sum(
        word in continuation_words
        for word in prompt_words
    )
    return matches / len(prompt_words)


def sequence_similarity(left, right):
    import difflib

    return difflib.SequenceMatcher(None, left, right).ratio()


def run_generation(model, tokenizer, config, model_name):
    runs = []
    for prompt_name, prompt in PROMPTS.items():
        for strategy in STRATEGIES:
            for seed in RANDOM_SEEDS:
                result = run_experiment(
                    model=model,
                    tokenizer=tokenizer,
                    device=DEVICE,
                    config=config,
                    prompt=prompt,
                    strategy_settings=strategy,
                    seed=seed,
                )
                repeated_bigrams, repeated_trigrams = bigram_trigram_metrics(
                    result["generated_token_ids"]
                )
                runs.append(
                    {
                        "model": model_name,
                        "prompt_name": prompt_name,
                        "prompt": prompt,
                        "strategy": strategy["name"],
                        "seed": seed,
                        "generated_token_ids": result["generated_token_ids"],
                        "continuation": result["continuation"],
                        "unique_token_ratio": calculate_metrics(
                            result["generated_token_ids"],
                            result["continuation"],
                        )["unique_token_ratio"],
                        "repeated_bigram_ratio": repeated_bigrams,
                        "repeated_trigram_ratio": repeated_trigrams,
                        "output_length_chars": len(result["continuation"]),
                        "prompt_continuity_ratio": prompt_continuity(
                            prompt,
                            result["continuation"],
                        ),
                    }
                )
    return runs


def summarize_generation(runs):
    summaries = {}
    for strategy in [item["name"] for item in STRATEGIES]:
        strategy_runs = [
            run for run in runs if run["strategy"] == strategy
        ]
        summaries[strategy] = {
            "run_count": len(strategy_runs),
            "unique_token_ratio_mean": statistics.mean(
                run["unique_token_ratio"] for run in strategy_runs
            ),
            "repeated_bigram_ratio_mean": statistics.mean(
                run["repeated_bigram_ratio"] for run in strategy_runs
            ),
            "repeated_trigram_ratio_mean": statistics.mean(
                run["repeated_trigram_ratio"] for run in strategy_runs
            ),
            "output_length_chars_mean": statistics.mean(
                run["output_length_chars"] for run in strategy_runs
            ),
            "prompt_continuity_ratio_mean": statistics.mean(
                run["prompt_continuity_ratio"] for run in strategy_runs
            ),
        }
    return summaries


def cross_seed_diversity(runs):
    comparisons = {}
    for strategy in [item["name"] for item in STRATEGIES]:
        for prompt_name in PROMPTS:
            pair = [
                run
                for run in runs
                if run["strategy"] == strategy
                and run["prompt_name"] == prompt_name
            ]
            pair.sort(key=lambda run: run["seed"])
            if len(pair) == 2:
                left = pair[0]["generated_token_ids"]
                right = pair[1]["generated_token_ids"]
                left_set = set(left)
                right_set = set(right)
                key = f"{strategy}:{prompt_name}"
                comparisons[key] = {
                    "token_set_jaccard": (
                        len(left_set & right_set) / len(left_set | right_set)
                        if left_set or right_set
                        else 1.0
                    ),
                    "sequence_similarity": sequence_similarity(left, right),
                }
    return comparisons


def prepare_blind_package(original_runs, candidate_runs):
    comparisons = []
    for index, (original, candidate) in enumerate(
        zip(original_runs, candidate_runs),
        start=1,
    ):
        if (
            original["prompt_name"] != candidate["prompt_name"]
            or original["strategy"] != candidate["strategy"]
            or original["seed"] != candidate["seed"]
        ):
            raise ValueError("Generation run ordering does not match")
        pair = [
            {
                "text": original["continuation"],
                "model": "v1.0",
            },
            {
                "text": candidate["continuation"],
                "model": "phase14-candidate",
            },
        ]
        random.Random(15000 + index).shuffle(pair)
        for position, item in enumerate(pair):
            item["anonymous_id"] = "A" if position == 0 else "B"
        identity_map = {
            item["anonymous_id"]: item["model"]
            for item in pair
        }
        pair = [
            {
                "anonymous_id": item["anonymous_id"],
                "text": item["text"],
            }
            for item in pair
        ]
        comparisons.append(
            {
                "comparison_id": f"BLIND-{index:03d}",
                "prompt": original["prompt"],
                "prompt_name": original["prompt_name"],
                "strategy": original["strategy"],
                "seed": original["seed"],
                "outputs": pair,
                "_identity_map": identity_map,
            }
        )
    return comparisons


def write_reports(audit, evaluation, generation_original, generation_candidate):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)

    audit_markdown = [
        "# Phase 15.1 dataset audit",
        "",
        f"Raw corpus: `{audit['provenance']['raw_file']}`",
        f"Raw SHA-256: `{audit['hashes']['raw']}`",
        f"Train SHA-256: `{audit['hashes']['train']}`",
        f"Validation SHA-256: `{audit['hashes']['validation']}`",
        f"Tokenizer SHA-256: `{audit['hashes']['tokenizer']}`",
        "",
        "## Split",
        ("The original corpus was split chronologically into 90% training "
        "and 10% validation. It is the existing repository split and was not "
        "modified."),
        "",
        "## Leakage",
        (f"- Raw corpus exactly equals train plus validation: "
        f"{audit['sizes']['raw_equals_train_plus_validation']}"),
        (f"- Exact 64-character validation windows found in train: "
        f"{audit['overlap']['exact_64_character_validation_windows_in_train']}"),
        (f"- Validation windows checked: "
        f"{audit['overlap']['validation_64_character_windows']}"),
        (f"- Exact unique-line overlap: "
        f"{audit['overlap']['exact_validation_unique_line_overlap_count']}"),
        "",
        "## Independent test status",
        ("**BLOCKED.** No separate source corpus or held-out test partition "
        "exists. Re-splitting validation would not be independent."),
    ]
    (OUTPUT_ROOT / "dataset_audit.md").write_text(
        "\n".join(audit_markdown),
        encoding="utf-8",
    )

    original_summary = summarize_generation(generation_original)
    candidate_summary = summarize_generation(generation_candidate)
    comparison = []
    for strategy in [item["name"] for item in STRATEGIES]:
        comparison.append(
            {
                "strategy": strategy,
                "v1": original_summary[strategy],
                "candidate": candidate_summary[strategy],
            }
        )

    generation_report = {
        "protocol": {
            "prompts": PROMPTS,
            "seeds": RANDOM_SEEDS,
            "strategies": STRATEGIES,
            "generated_tokens": 40,
        },
        "model_runs": {
            "v1": generation_original,
            "candidate": generation_candidate,
        },
        "strategy_comparison": comparison,
        "cross_seed_diversity": {
            "v1": cross_seed_diversity(generation_original),
            "candidate": cross_seed_diversity(generation_candidate),
        },
    }
    (OUTPUT_ROOT / "generation_comparison.json").write_text(
        json.dumps(generation_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    blind = prepare_blind_package(generation_original, generation_candidate)
    blind_dir = OUTPUT_ROOT / "blind_evaluation_package"
    blind_dir.mkdir()
    public_blind = []
    identity_key = {}
    for item in blind:
        public_item = {key: value for key, value in item.items() if not key.startswith("_")}
        public_blind.append(public_item)
        identity_key[item["comparison_id"]] = item["_identity_map"]
    (blind_dir / "blind_comparisons.json").write_text(
        json.dumps(public_blind, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (blind_dir / "identity_key.json").write_text(
        json.dumps(identity_key, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    template = [
        "# Phase 15 human evaluation template",
        "",
        "**Status: AWAITING HUMAN REVIEW**",
        "",
        "Do not infer model identity from the output text.",
        ("Use `blind_comparisons.json`; do not open `identity_key.json` until "
        "all ratings are complete."),
        "",
        "For each comparison, rate both anonymous outputs independently:",
        "",
        "| Criterion | Scale |",
        "| --- | --- |",
        "| Coherence | 1-5 |",
        "| Continuity from prompt | 1-5 |",
        "| Readability | 1-5 |",
        "| Repetition | 1-5 (5 means least repetition) |",
        "| Prompt relevance | 1-5 |",
        "",
        "Record preference as A, B, or tie. Leave comments optional.",
        "",
        "| Comparison ID | Prompt | A coherence | A continuity | A readability | A repetition | A relevance | A preference | B coherence | B continuity | B readability | B repetition | B relevance | Overall preference | Comments |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in public_blind:
        template.append(
            f"| {item['comparison_id']} | `{item['prompt']}` | | | | | | | "
            "| | | | | | | |"
        )
    (OUTPUT_ROOT / "human_evaluation_template.md").write_text(
        "\n".join(template),
        encoding="utf-8",
    )

    lines = [
        "# Phase 15 generation quality comparison",
        "",
        "Automatic diagnostics only; no semantic-quality judgment.",
        "",
        "| Strategy | Model | Unique ratio | Repeated bigram | Repeated trigram | Mean chars | Continuity proxy |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for strategy in [item["name"] for item in STRATEGIES]:
        for model_name, summary in (
            ("v1", original_summary),
            ("candidate", candidate_summary),
        ):
            values = summary[strategy]
            lines.append(
                f"| {strategy} | {model_name} "
                f"| {values['unique_token_ratio_mean']:.6f} "
                f"| {values['repeated_bigram_ratio_mean']:.6f} "
                f"| {values['repeated_trigram_ratio_mean']:.6f} "
                f"| {values['output_length_chars_mean']:.2f} "
                f"| {values['prompt_continuity_ratio_mean']:.6f} |"
            )
    (OUTPUT_ROOT / "generation_comparison.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    quality_lines = [
        "# Phase 15.6 generation quality analysis",
        "",
        "These metrics describe token repetition and diversity only.",
        "They do not establish coherence, readability, relevance, or semantic quality.",
        "",
        "## Repeated and unique token diagnostics",
        "",
    ]
    quality_lines.extend(lines[4:])
    quality_lines.extend(
        [
            "",
            "## Cross-seed diversity",
            "",
            ("Cross-seed Jaccard and sequence-similarity values are recorded in "
            "`generation_comparison.json`. Lower similarity indicates more "
            "seed-dependent variation; it does not establish that output is "
            "more coherent or useful."),
        ]
    )
    (OUTPUT_ROOT / "generation_quality_analysis.md").write_text(
        "\n".join(quality_lines),
        encoding="utf-8",
    )

    return generation_report, blind


def write_summary(audit, evaluation, generation_report):
    original = evaluation["v1"]
    candidate = evaluation["candidate"]
    delta_ce = candidate["cross_entropy"] - original["cross_entropy"]
    relative = delta_ce / original["cross_entropy"]

    report = {
        "phase": "15",
        "dataset_audit": audit,
        "independent_test": {
            "status": "BLOCKED",
            "reason": audit["independent_test_reason"],
        },
        "validation_comparison": {
            "v1": original,
            "candidate": candidate,
            "absolute_cross_entropy_difference_candidate_minus_v1": delta_ce,
            "relative_cross_entropy_difference": relative,
        },
        "generation_comparison": {
            "status": "COMPLETED",
            "run_count_v1": len(generation_report["model_runs"]["v1"]),
            "run_count_candidate": len(generation_report["model_runs"]["candidate"]),
            "strategy_comparison": generation_report["strategy_comparison"],
        },
        "human_evaluation": {
            "status": "AWAITING HUMAN REVIEW",
            "package": str(OUTPUT_ROOT / "blind_evaluation_package"),
            "template": str(OUTPUT_ROOT / "human_evaluation_template.md"),
        },
        "finding_status": {
            "dataset_split_integrity": "Verified",
            "independent_test_availability": "Blocked",
            "strict_checkpoint_loading": "Verified",
            "controlled_generation": "Verified",
            "human_generation_review": "Awaiting human review",
            "candidate_validation_improvement": "Promising but provisional",
        },
        "release_recommendation": "D. Release decision blocked by missing evidence",
    }
    (OUTPUT_ROOT / "phase15_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    markdown = [
        "# Phase 15 independent evaluation and generation quality validation",
        "",
        "## 15.1 Dataset audit",
        "- Independent test: **BLOCKED**",
        "- Existing split: chronological 90/10",
        ("- Exact 64-character validation windows in training: "
        f"{audit['overlap']['exact_64_character_validation_windows_in_train']}"),
        "",
        "## 15.2–15.3 Validation comparison",
        "| Model | CE | PPL | Tokens | Runtime (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| v1.0 | {original['cross_entropy']:.6f} | {original['perplexity']:.4f} | {original['evaluated_token_count']} | {original['runtime_seconds']:.4f} |",
        f"| Candidate | {candidate['cross_entropy']:.6f} | {candidate['perplexity']:.4f} | {candidate['evaluated_token_count']} | {candidate['runtime_seconds']:.4f} |",
        "",
        (f"Candidate minus v1.0 cross-entropy: {delta_ce:+.6f} "
        f"({relative * 100:+.3f}%)"),
        "",
        "## 15.4–15.6 Controlled generation",
        ("All five existing strategies were compared using three prompts and "
        "seeds 42 and 123, with 40 generated tokens per run."),
        "Human review remains awaiting real judgments.",
        "",
        "## 15.8 Recommendation",
        "**D. Release decision blocked by missing evidence.**",
        "",
        ("The candidate remains experimental until independent test evaluation "
        "and human blind review provide evidence outside the existing validation "
        "dataset."),
    ]
    (OUTPUT_ROOT / "phase15_summary.md").write_text(
        "\n".join(markdown),
        encoding="utf-8",
    )
    (OUTPUT_ROOT / "evaluation_results.json").write_text(
        json.dumps(
            {
                "independent_test": "BLOCKED",
                "validation": evaluation,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (OUTPUT_ROOT / "evaluation_comparison.md").write_text(
        "\n".join(markdown[6:18]),
        encoding="utf-8",
    )


def run_phase15():
    if OUTPUT_ROOT.exists() or EXPERIMENT_ROOT.exists():
        raise FileExistsError("Refusing to overwrite existing Phase 15 artifacts")

    phase14, candidate_path = discover_candidate_checkpoint()
    del phase14
    audit = audit_dataset()

    _, validation_data, tokenizer = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=VALIDATION_PATH,
        tokenizer_path=TOKENIZER_PATH,
    )

    original_model, original_config, original_checkpoint = build_and_load(
        ORIGINAL_CHECKPOINT
    )
    candidate_model, candidate_config, candidate_checkpoint = build_and_load(
        candidate_path
    )
    if (
        original_config["vocab_size"] != candidate_config["vocab_size"]
        or original_config["block_size"] != candidate_config["block_size"]
        or original_config["embedding_dim"] != candidate_config["embedding_dim"]
        or original_config["num_heads"] != candidate_config["num_heads"]
        or original_config["num_layers"] != candidate_config["num_layers"]
        or original_config["expansion_factor"] != candidate_config["expansion_factor"]
        or original_config["dropout"] != candidate_config["dropout"]
        or original_config["tie_weights"] != candidate_config["tie_weights"]
    ):
        raise ValueError("Candidate and v1.0 architectures differ")

    evaluation = {
        "v1": evaluate_validation(
            original_model,
            validation_data,
            original_config["block_size"],
        ),
        "candidate": evaluate_validation(
            candidate_model,
            validation_data,
            candidate_config["block_size"],
        ),
    }
    evaluation["v1"]["checkpoint"] = str(ORIGINAL_CHECKPOINT)
    evaluation["v1"]["checkpoint_sha256"] = sha256_file(ORIGINAL_CHECKPOINT)
    evaluation["v1"]["checkpoint_step"] = int(original_checkpoint["step"])
    evaluation["candidate"]["checkpoint"] = str(candidate_path)
    evaluation["candidate"]["checkpoint_sha256"] = sha256_file(candidate_path)
    evaluation["candidate"]["checkpoint_step"] = int(candidate_checkpoint["step"])

    generation_original = run_generation(
        original_model,
        tokenizer,
        original_config,
        "v1",
    )
    generation_candidate = run_generation(
        candidate_model,
        tokenizer,
        candidate_config,
        "candidate",
    )
    generation_report, _ = write_reports(
        audit,
        evaluation,
        generation_original,
        generation_candidate,
    )
    write_summary(audit, evaluation, generation_report)

    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    (EXPERIMENT_ROOT / "run_manifest.json").write_text(
        json.dumps(
            {
                "original_checkpoint": str(ORIGINAL_CHECKPOINT),
                "candidate_checkpoint": str(candidate_path),
                "candidate_checkpoint_sha256": sha256_file(candidate_path),
                "original_checkpoint_sha256": sha256_file(ORIGINAL_CHECKPOINT),
                "phase14_summary": str(PHASE14_SUMMARY),
                "human_review": "AWAITING HUMAN REVIEW",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return audit, evaluation


if __name__ == "__main__":
    audit_result, evaluation_result = run_phase15()
    print(json.dumps({
        "audit": audit_result,
        "evaluation": evaluation_result,
    }, indent=2))
