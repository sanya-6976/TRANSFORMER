
import argparse
import json
from pathlib import Path

import torch

from tasks.model.generate_text import (
    CHECKPOINT_PATH,
    load_model_and_tokenizer,
)
from tasks.model.generation import generate

# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def get_default_output_path(checkpoint_path):
    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint_root = (PROJECT_ROOT / "checkpoints").resolve()

    try:
        relative_checkpoint = checkpoint_path.relative_to(
            checkpoint_root
        )
    except ValueError as exc:
        raise ValueError(
            "Checkpoints outside the project checkpoints directory "
            "require an explicit --output path."
        ) from exc

    return (
        PROJECT_ROOT
        / "outputs"
        / relative_checkpoint.parent
        / "generation_evaluation.json"
    )


def save_evaluation_report(report, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )


MAX_NEW_TOKENS = 40

RANDOM_SEEDS = [42, 123]

PROMPTS = {
    "dialogue": (
        "And you, good sir! Pray, have you not a daughter"
    ),
    "question": (
        "Whence are you, sir? what may I call your name?"
    ),
    "descriptive_dialogue": (
        "But, gentle sir, methinks you walk like a stranger: "
        "may I be so bold to know the cause of your coming?"
    ),
}

STRATEGIES = [
    {
        "name": "greedy",
        "strategy": "greedy",
        "temperature": 1.0,
        "top_k": None,
        "top_p": 0.9,
    },
    {
        "name": "temperature",
        "strategy": "temperature",
        "temperature": 0.8,
        "top_k": None,
        "top_p": 0.9,
    },
    {
        "name": "top_k",
        "strategy": "top_k",
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.9,
    },
    {
        "name": "top_p",
        "strategy": "top_p",
        "temperature": 1.0,
        "top_k": None,
        "top_p": 0.9,
    },
    {
        "name": "combined",
        "strategy": "combined",
        "temperature": 0.8,
        "top_k": 20,
        "top_p": 0.9,
    },
]


# ============================================================
# 2. GENERATION METRICS
# ============================================================

def calculate_metrics(token_ids, continuation):
    """
    Calculate simple repetition and diversity metrics.

    These metrics describe token patterns.
    They do not independently measure literary quality.
    """

    total_tokens = len(token_ids)

    if total_tokens == 0:
        raise ValueError("No generated tokens were produced")

    # Number of distinct token IDs.
    unique_tokens = len(set(token_ids))

    # Unique-token ratio.
    unique_token_ratio = unique_tokens / total_tokens

    # Construct all consecutive three-token sequences.
    trigrams = [
        tuple(token_ids[index:index + 3])
        for index in range(total_tokens - 2)
    ]

    if trigrams:
        distinct_trigrams = len(set(trigrams))

        repeated_trigram_ratio = (
            1 - distinct_trigrams / len(trigrams)
        )
    else:
        distinct_trigrams = 0
        repeated_trigram_ratio = 0.0

    # Measure the proportion of decoded characters
    # that are newline characters.
    if continuation:
        newline_ratio = (
            continuation.count("\n") / len(continuation)
        )
    else:
        newline_ratio = 0.0

    return {
        "generated_token_count": total_tokens,
        "unique_token_count": unique_tokens,
        "unique_token_ratio": unique_token_ratio,
        "total_trigrams": len(trigrams),
        "distinct_trigrams": distinct_trigrams,
        "repeated_trigram_ratio": repeated_trigram_ratio,
        "newline_ratio": newline_ratio,
    }


# ============================================================
# 3. RUN ONE GENERATION EXPERIMENT
# ============================================================

def run_experiment(
    model,
    tokenizer,
    device,
    config,
    prompt,
    strategy_settings,
    seed,
):
    prompt_ids = tokenizer.encode(prompt)

    if not prompt_ids:
        raise ValueError("Prompt produced no token IDs")

    if len(prompt_ids) > config["block_size"]:
        raise ValueError(
            f"Prompt has {len(prompt_ids)} tokens, "
            f"but block_size is {config['block_size']}"
        )

    # Reset random state for reproducibility.
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    generated_ids = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=MAX_NEW_TOKENS,
        block_size=config["block_size"],
        strategy=strategy_settings["strategy"],
        temperature=strategy_settings["temperature"],
        top_k=strategy_settings["top_k"],
        top_p=strategy_settings["top_p"],
        tokenizer=tokenizer,
    )

    # Remove the original prompt tokens.
    all_token_ids = generated_ids[0].tolist()
    new_token_ids = all_token_ids[len(prompt_ids):]

    # Decode only the generated continuation.
    continuation = tokenizer.decode(
        new_token_ids,
        skip_special_tokens=False,
    )

    metrics = calculate_metrics(
        new_token_ids,
        continuation,
    )

    return {
        "seed": seed,
        "prompt_token_count": len(prompt_ids),
        "strategy": strategy_settings["name"],
        "parameters": {
            "temperature": strategy_settings["temperature"],
            "top_k": strategy_settings["top_k"],
            "top_p": strategy_settings["top_p"],
        },
        "generated_token_ids": new_token_ids,
        "continuation": continuation,
        "metrics": metrics,
    }


# ============================================================
# 4. MAIN EVALUATION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate GPT generation quality."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_PATH,
        help="Path to the checkpoint file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to save the evaluation JSON.",
    )

    args = parser.parse_args()

    checkpoint_path = args.checkpoint

    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path

    output_path = args.output
    if output_path is None:
        output_path = get_default_output_path(checkpoint_path)
    elif not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite evaluation report: {output_path}"
        )

    checkpoint_metadata = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    print("\n" + "=" * 70)
    print("SHAKESPEARE GPT - MULTI-PROMPT GENERATION EVALUATION")
    print("=" * 70)

    model, tokenizer, device, config = (
        load_model_and_tokenizer(checkpoint_path)
    )

    total_experiments = (
        len(PROMPTS)
        * len(STRATEGIES)
        * len(RANDOM_SEEDS)
    )

    print("\nEXPERIMENT CONFIGURATION")
    print(f"Prompts: {len(PROMPTS)}")
    print(f"Strategies: {len(STRATEGIES)}")
    print(f"Random seeds: {RANDOM_SEEDS}")
    print(f"Tokens per generation: {MAX_NEW_TOKENS}")
    print(f"Total experiments: {total_experiments}")

    results = []

    experiment_number = 0

    for prompt_name, prompt in PROMPTS.items():

        print("\n" + "=" * 70)
        print(f"PROMPT: {prompt_name.upper()}")
        print("=" * 70)
        print(prompt)

        for strategy_settings in STRATEGIES:

            for seed in RANDOM_SEEDS:

                experiment_number += 1

                print(
                    f"\nExperiment "
                    f"{experiment_number}/{total_experiments}"
                )

                print(
                    f"Strategy: {strategy_settings['name']} "
                    f"| Seed: {seed}"
                )

                result = run_experiment(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    config=config,
                    prompt=prompt,
                    strategy_settings=strategy_settings,
                    seed=seed,
                )

                result["prompt_name"] = prompt_name
                result["prompt"] = prompt

                results.append(result)

                metrics = result["metrics"]

                print(
                    f"Unique-token ratio: "
                    f"{metrics['unique_token_ratio']:.3f}"
                )

                print(
                    f"Repeated 3-gram ratio: "
                    f"{metrics['repeated_trigram_ratio']:.3f}"
                )

                print(
                    f"Newline ratio: "
                    f"{metrics['newline_ratio']:.3f}"
                )

                print(
                    "Generated continuation:"
                )
                print(repr(result["continuation"]))

    # ========================================================
    # 5. AGGREGATE STRATEGY RESULTS
    # ========================================================

    summaries = {}

    for strategy_settings in STRATEGIES:

        strategy_name = strategy_settings["name"]

        strategy_results = [
            result
            for result in results
            if result["strategy"] == strategy_name
        ]

        summaries[strategy_name] = {}

        for metric_name in [
            "unique_token_ratio",
            "repeated_trigram_ratio",
            "newline_ratio",
        ]:

            values = [
                result["metrics"][metric_name]
                for result in strategy_results
            ]

            summaries[strategy_name][metric_name] = (
                sum(values) / len(values)
            )

    # ========================================================
    # 6. SAVE EXPERIMENT RESULTS
    # ========================================================

    evaluation_report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_metadata["step"],
        "vocabulary_size": tokenizer.vocab_size,
        "bpe_merges": tokenizer.num_merges,
        "device": str(device),
        "max_new_tokens": MAX_NEW_TOKENS,
        "random_seeds": RANDOM_SEEDS,
        "total_experiments": total_experiments,
        "results": results,
        "strategy_averages": summaries,
    }

    save_evaluation_report(
        evaluation_report,
        output_path,
    )

    # ========================================================
    # 7. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("GENERATION EVALUATION SUMMARY")
    print("=" * 70)

    print(
        f"\n{'Strategy':<15}"
        f"{'Unique Tokens':<18}"
        f"{'Repeated 3-grams':<20}"
        f"{'Newlines':<12}"
    )

    print("-" * 65)

    for strategy_name, metrics in summaries.items():

        print(
            f"{strategy_name:<15}"
            f"{metrics['unique_token_ratio']:<18.3f}"
            f"{metrics['repeated_trigram_ratio']:<20.3f}"
            f"{metrics['newline_ratio']:<12.3f}"
        )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f"\nExperiments completed: {len(results)}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
