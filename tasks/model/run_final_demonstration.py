import argparse
import json
from pathlib import Path

import torch

from tasks.model.generate_text import (
    CHECKPOINT_PATH,
    PROJECT_ROOT,
    load_model_and_tokenizer,
)
from tasks.model.generation import generate

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "final_demonstration"
    / "generations.json"
)

SEED = 42
MAX_NEW_TOKENS = 24
PROMPTS = (
    "The old traveler entered the quiet hall, and",
    "When morning came, the young scholar opened the book and",
)
STRATEGIES = (
    {
        "strategy": "greedy",
        "temperature": None,
        "top_k": None,
        "top_p": None,
    },
    {
        "strategy": "temperature",
        "temperature": 0.8,
        "top_k": None,
        "top_p": None,
    },
    {
        "strategy": "top_k",
        "temperature": 1.0,
        "top_k": 20,
        "top_p": None,
    },
    {
        "strategy": "top_p",
        "temperature": 1.0,
        "top_k": None,
        "top_p": 0.9,
    },
    {
        "strategy": "combined",
        "temperature": 0.8,
        "top_k": 20,
        "top_p": 0.9,
    },
)


def main():
    parser = argparse.ArgumentParser(
        description="Generate and save a reproducible decoding demo."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="New JSON output path; existing files are never overwritten.",
    )
    output_path = parser.parse_args().output
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite demonstration: {output_path}"
        )

    model, tokenizer, device, config = load_model_and_tokenizer(
        CHECKPOINT_PATH
    )
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    results = []

    for prompt in PROMPTS:
        prompt_ids = tokenizer.encode(prompt)

        if not prompt_ids:
            raise ValueError("Demonstration prompt encoded to no tokens")

        if len(prompt_ids) > config["block_size"]:
            raise ValueError(
                "Demonstration prompt exceeds the checkpoint context length"
            )

        for settings in STRATEGIES:
            torch.manual_seed(SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(SEED)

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
                strategy=settings["strategy"],
                temperature=settings["temperature"] or 1.0,
                top_k=settings["top_k"],
                top_p=settings["top_p"] or 1.0,
                tokenizer=tokenizer,
            )[0].tolist()

            new_token_ids = generated_ids[len(prompt_ids):]
            if any(
                token_id < 0 or token_id >= tokenizer.vocab_size
                for token_id in generated_ids
            ):
                raise ValueError("Generation produced an invalid token ID")

            results.append(
                {
                    "prompt": prompt,
                    "seed": SEED,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    **settings,
                    "generated_token_ids": new_token_ids,
                    "continuation": tokenizer.decode(
                        new_token_ids,
                        skip_special_tokens=False,
                    ),
                }
            )

    report = {
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "checkpoint_step": checkpoint["step"],
        "device": str(device),
        "vocabulary_size": tokenizer.vocab_size,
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
        "generation_count": len(results),
        "results": results,
        "limitation": (
            "This small educational model may produce repetitive or "
            "incoherent text; sampling diversity is not a measure of quality."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print(f"Demonstrations saved to: {output_path}")
    for result in results:
        print(
            f"\n{result['strategy']} | "
            f"seed={result['seed']} | "
            f"prompt={result['prompt']!r}"
        )
        print(result["continuation"])


if __name__ == "__main__":
    main()
