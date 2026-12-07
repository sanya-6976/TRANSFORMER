import argparse
import json
import math
from pathlib import Path

import torch

from tasks.model.evaluate_generation_quality import calculate_metrics
from tasks.model.generate_text import (
    CHECKPOINT_PATH,
    PROJECT_ROOT,
    load_model_and_tokenizer,
)
from tasks.model.generation import _sampling_probabilities

DEFAULT_PROMPT = "ROMEO:"
DEFAULT_MAX_NEW_TOKENS = 10
DEFAULT_SEED = 42
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "next_token_trace"
TOP_CANDIDATE_COUNT = 10

STRATEGIES = (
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
)


def _validate_prompt_and_length(prompt, max_new_tokens, block_size):
    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string")
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty or whitespace")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool):
        raise TypeError("max_new_tokens must be an integer")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size <= 0
    ):
        raise ValueError("block_size must be a positive integer")


def _decode(tokenizer, token_ids):
    return tokenizer.decode(token_ids, skip_special_tokens=False)


def _candidate(tokenizer, token_id, logits, raw_probabilities, selection_probabilities):
    return {
        "token_id": token_id,
        "decoded_text": _decode(tokenizer, [token_id]),
        "raw_logit": float(logits[token_id].item()),
        "raw_model_probability": float(raw_probabilities[token_id].item()),
        "selection_probability": float(selection_probabilities[token_id].item()),
    }


def trace_strategy(
    model,
    tokenizer,
    prompt,
    device,
    block_size,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    strategy_settings=None,
    seed=DEFAULT_SEED,
):
    _validate_prompt_and_length(prompt, max_new_tokens, block_size)

    if strategy_settings is None:
        strategy_settings = STRATEGIES[0]
    if strategy_settings.get("strategy") not in {
        "greedy",
        "temperature",
        "top_k",
        "top_p",
        "combined",
    }:
        raise ValueError("Unknown generation strategy")

    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("Prompt produced no token IDs")
    if len(prompt_ids) > block_size:
        raise ValueError(
            f"Prompt has {len(prompt_ids)} tokens, but block_size is {block_size}"
        )
    if any(
        not isinstance(token_id, int)
        or isinstance(token_id, bool)
        or token_id < 0
        or token_id >= tokenizer.vocab_size
        for token_id in prompt_ids
    ):
        raise ValueError("Prompt produced a token ID outside the vocabulary")

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )
    sequence = input_ids.clone()
    was_training = model.training
    model.eval()

    steps = []
    try:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.device(device).type == "cuda":
                torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            for step_number in range(1, max_new_tokens + 1):
                context = sequence[:, -block_size:]
                logits = model(context)

                if (
                    logits.ndim != 3
                    or logits.shape[0] != 1
                    or logits.shape[1] != context.shape[1]
                    or logits.shape[2] != tokenizer.vocab_size
                ):
                    raise ValueError(
                        "Model logits must have shape "
                        "(1, context_length, tokenizer.vocab_size)"
                    )

                final_logits = logits[0, -1, :]
                if not torch.isfinite(final_logits).all():
                    raise ValueError("Model produced non-finite final-position logits")

                raw_probabilities = torch.softmax(final_logits, dim=-1)
                strategy = strategy_settings["strategy"]
                temperature = strategy_settings.get("temperature", 1.0)
                top_k = strategy_settings.get("top_k")
                top_p = strategy_settings.get("top_p", 1.0)

                if strategy == "greedy":
                    selection_probabilities = raw_probabilities
                    selected_token_id = int(torch.argmax(final_logits).item())
                    selection_method = "deterministic argmax"
                    probability_semantics = (
                        "raw softmax probability; selection itself is "
                        "deterministic argmax"
                    )
                else:
                    selection_probabilities = _sampling_probabilities(
                        final_logits.unsqueeze(0),
                        temperature=temperature,
                        top_k=top_k if strategy in {"top_k", "combined"} else None,
                        top_p=top_p if strategy in {"top_p", "combined"} else 1.0,
                    )[0]
                    selected_token_id = int(
                        torch.multinomial(
                            selection_probabilities,
                            num_samples=1,
                        ).item()
                    )
                    selection_method = "torch.multinomial"
                    probability_semantics = (
                        "probability after the strategy's temperature and "
                        "filtering transformations"
                    )

                raw_top_ids = torch.topk(
                    raw_probabilities,
                    k=min(TOP_CANDIDATE_COUNT, tokenizer.vocab_size),
                ).indices.tolist()
                selection_top_ids = torch.topk(
                    selection_probabilities,
                    k=min(TOP_CANDIDATE_COUNT, tokenizer.vocab_size),
                ).indices.tolist()

                context_ids = context[0].tolist()
                current_text = _decode(tokenizer, context_ids)
                selected_probability = float(
                    selection_probabilities[selected_token_id].item()
                )
                if not math.isfinite(selected_probability) or selected_probability < 0:
                    raise ValueError(
                        "Selected token has an invalid selection probability"
                    )

                sequence = torch.cat(
                    (
                        sequence,
                        torch.tensor(
                            [[selected_token_id]],
                            dtype=torch.long,
                            device=device,
                        ),
                    ),
                    dim=1,
                )
                next_context = sequence[:, -block_size:]

                steps.append(
                    {
                        "step": step_number,
                        "context_token_count": len(context_ids),
                        "context_token_ids": context_ids,
                        "context_text": current_text,
                        "logits_shape": list(logits.shape),
                        "final_position_logits": final_logits.tolist(),
                        "raw_model_probabilities": raw_probabilities.tolist(),
                        "selection_probabilities": (selection_probabilities.tolist()),
                        "raw_probability_sum": float(raw_probabilities.sum().item()),
                        "selection_probability_sum": float(
                            selection_probabilities.sum().item()
                        ),
                        "raw_top_candidates": [
                            _candidate(
                                tokenizer,
                                token_id,
                                final_logits,
                                raw_probabilities,
                                raw_probabilities,
                            )
                            for token_id in raw_top_ids
                        ],
                        "selection_top_candidates": [
                            _candidate(
                                tokenizer,
                                token_id,
                                final_logits,
                                raw_probabilities,
                                selection_probabilities,
                            )
                            for token_id in selection_top_ids
                            if selection_probabilities[token_id] > 0
                        ],
                        "selected_token_id": selected_token_id,
                        "selected_token_text": _decode(
                            tokenizer,
                            [selected_token_id],
                        ),
                        "selected_token_probability": selected_probability,
                        "selection_method": selection_method,
                        "probability_semantics": probability_semantics,
                        "updated_sequence_token_ids": sequence[0].tolist(),
                        "updated_context_token_ids": next_context[0].tolist(),
                        "updated_context_text": _decode(
                            tokenizer,
                            sequence[0].tolist(),
                        ),
                        "next_model_context_text": _decode(
                            tokenizer,
                            next_context[0].tolist(),
                        ),
                    }
                )
    finally:
        model.train(was_training)

    generated_token_ids = sequence[0, len(prompt_ids) :].tolist()
    continuation = _decode(tokenizer, generated_token_ids)
    if generated_token_ids:
        metrics = calculate_metrics(generated_token_ids, continuation)
        average_probability = sum(
            step["selected_token_probability"] for step in steps
        ) / len(steps)
    else:
        metrics = {
            "generated_token_count": 0,
            "unique_token_count": 0,
            "unique_token_ratio": 0.0,
            "total_trigrams": 0,
            "distinct_trigrams": 0,
            "repeated_trigram_ratio": 0.0,
            "newline_ratio": 0.0,
        }
        average_probability = None

    return {
        "strategy": strategy_settings["name"],
        "strategy_settings": dict(strategy_settings),
        "seed": seed,
        "prompt": prompt,
        "prompt_token_ids": prompt_ids,
        "prompt_token_count": len(prompt_ids),
        "generated_token_ids": generated_token_ids,
        "continuation": continuation,
        "steps": steps,
        "average_selected_token_probability": average_probability,
        "metrics": metrics,
    }


def run_comparison(
    model,
    tokenizer,
    prompt,
    device,
    block_size,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    seed=DEFAULT_SEED,
):
    return [
        trace_strategy(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            block_size=block_size,
            max_new_tokens=max_new_tokens,
            strategy_settings=settings,
            seed=seed,
        )
        for settings in STRATEGIES
    ]


def _render_strategy(result):
    lines = [
        f"STRATEGY: {result['strategy']}",
        f"Prompt: {result['prompt']!r}",
        f"Settings: {json.dumps(result['strategy_settings'], sort_keys=True)}",
        f"Seed: {result['seed']}",
        "",
        f"Generated continuation: {result['continuation']!r}",
        f"Generated token IDs: {result['generated_token_ids']}",
        "",
    ]

    for step in result["steps"]:
        lines.extend(
            [
                f"STEP {step['step']}",
                f"Context token count: {step['context_token_count']}",
                f"Context text: {step['context_text']!r}",
                f"Logits tensor shape: {step['logits_shape']}",
                "Final-position logits (full vocabulary order):",
                json.dumps(step["final_position_logits"]),
                "Top raw model candidates (ID, decoded text, logit, raw probability):",
            ]
        )
        for candidate in step["raw_top_candidates"]:
            lines.append(
                f"  {candidate['token_id']:>3} "
                f"{candidate['decoded_text']!r} "
                f"logit={candidate['raw_logit']:.8g} "
                f"raw_p={candidate['raw_model_probability']:.8g}"
            )

        lines.append(
            "Top candidates under the actual selection distribution "
            "(ID, decoded text, raw probability, selection probability):"
        )
        for candidate in step["selection_top_candidates"]:
            lines.append(
                f"  {candidate['token_id']:>3} "
                f"{candidate['decoded_text']!r} "
                f"raw_p={candidate['raw_model_probability']:.8g} "
                f"selection_p={candidate['selection_probability']:.8g}"
            )

        lines.extend(
            [
                f"Raw probability sum: {step['raw_probability_sum']:.12f}",
                (
                    "Selection probability sum: "
                    f"{step['selection_probability_sum']:.12f}"
                ),
                f"Selection method: {step['selection_method']}",
                (
                    "Selected token: "
                    f"ID={step['selected_token_id']} "
                    f"text={step['selected_token_text']!r}"
                ),
                (
                    "Selected-token probability: "
                    f"{step['selected_token_probability']:.12g} "
                    f"({step['probability_semantics']})"
                ),
                f"Updated context: {step['updated_context_text']!r}",
                (f"Next model context: {step['next_model_context_text']!r}"),
                "",
            ]
        )

    lines.extend(
        [
            "SUMMARY",
            (
                "Average selected-token probability: "
                f"{result['average_selected_token_probability']}"
            ),
            f"Unique generated tokens: {result['metrics']['unique_token_count']}",
            (
                "Repeated trigram ratio: "
                f"{result['metrics']['repeated_trigram_ratio']:.6f}"
            ),
            (
                "These token statistics are diagnostic and do not establish "
                "semantic quality."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _render_comparison(results):
    lines = [
        "AUTOREGRESSIVE NEXT-TOKEN TRACE — FIVE-STRATEGY COMPARISON",
        f"Prompt: {results[0]['prompt']!r}",
        f"Generated tokens per strategy: {len(results[0]['generated_token_ids'])}",
        "",
        "Strategy parameters follow tasks/model/evaluate_generation_quality.py.",
        (
            "Sampling probabilities below are after the applicable "
            "temperature and filtering operations. Greedy uses raw softmax "
            "probability for reporting but chooses deterministically by argmax."
        ),
        "",
    ]

    for result in results:
        lines.extend(
            [
                f"{result['strategy'].upper()}",
                f"  Settings: {json.dumps(result['strategy_settings'], sort_keys=True)}",
                f"  Continuation: {result['continuation']!r}",
                f"  Token IDs: {result['generated_token_ids']}",
                "  Selected probabilities: "
                + json.dumps(
                    [step["selected_token_probability"] for step in result["steps"]]
                ),
                (
                    "  Average selected-token probability: "
                    f"{result['average_selected_token_probability']}"
                ),
                (
                    "  Unique generated tokens: "
                    f"{result['metrics']['unique_token_count']}"
                ),
                (
                    "  Repeated trigram ratio: "
                    f"{result['metrics']['repeated_trigram_ratio']:.6f}"
                ),
                "",
            ]
        )

    lines.append(
        "These metrics are diagnostic only and do not establish semantic quality."
    )
    return "\n".join(lines) + "\n"


def save_reports(results, output_dir, checkpoint_path, device, config):
    output_dir = Path(output_dir)
    report_path = output_dir / "comparison.json"
    comparison_text_path = output_dir / "comparison.txt"
    strategy_paths = {
        result["strategy"]: output_dir / f"{result['strategy']}.txt"
        for result in results
    }
    all_paths = [
        report_path,
        comparison_text_path,
        *strategy_paths.values(),
    ]
    existing_paths = [path for path in all_paths if path.exists()]
    if existing_paths:
        raise FileExistsError(
            "Refusing to overwrite trace output: "
            + ", ".join(str(path) for path in existing_paths)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "model_config": {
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
        },
        "comparison": {
            "prompt": results[0]["prompt"],
            "max_new_tokens": len(results[0]["generated_token_ids"]),
            "seed": results[0]["seed"],
            "strategies": results,
        },
        "metric_limitation": (
            "Token probabilities and repetition/diversity statistics are "
            "diagnostic and do not establish semantic quality."
        ),
    }

    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    with comparison_text_path.open("x", encoding="utf-8") as file:
        file.write(_render_comparison(results))
    for result in results:
        with strategy_paths[result["strategy"]].open(
            "x",
            encoding="utf-8",
        ) as file:
            file.write(_render_strategy(result))

    return [*all_paths]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Trace autoregressive next-token predictions for five decoding strategies."
        )
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    model, tokenizer, device, config = load_model_and_tokenizer(CHECKPOINT_PATH)
    results = run_comparison(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        device=device,
        block_size=config["block_size"],
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_paths = save_reports(
        results=results,
        output_dir=output_dir,
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
        config=config,
    )

    print(_render_comparison(results))
    print("Detailed reports:")
    for path in output_paths:
        print(path)


if __name__ == "__main__":
    main()
