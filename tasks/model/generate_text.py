


from pathlib import Path

import torch

from tasks.model.generation import generate
from tasks.model.gpt_model import GPTModel
from tasks.tokenizer.bpe_tokenizer import BPETokenizer
from tasks.training.checkpoint import (
    extract_model_config,
    resolve_tokenizer_path,
)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "shakespeare_continuation"
    / "best_checkpoint.pt"
)


# ============================================================
# 2. LOAD TRAINED GPT AND BPE TOKENIZER
# ============================================================

def load_model_and_tokenizer(checkpoint_path=None):

    print("\nLoading trained GPT model...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Use the selected continuation checkpoint by default.
    if checkpoint_path is None:
        checkpoint_path = CHECKPOINT_PATH
    else:
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print(f"Checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    config = extract_model_config(checkpoint)

    model = GPTModel(
        vocab_size=config["vocab_size"],
        max_seq_len=config["block_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        expansion_factor=config["expansion_factor"],
        dropout=config["dropout"],
        tie_weights=config["tie_weights"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    print("GPT model loaded successfully!")

    tokenizer_path = resolve_tokenizer_path(
        checkpoint,
        project_root=PROJECT_ROOT,
    )

    tokenizer = BPETokenizer.load(tokenizer_path)

    if tokenizer.vocab_size != config["vocab_size"]:
        raise ValueError(
            "Tokenizer vocabulary does not match checkpoint"
        )

    print("BPE tokenizer loaded successfully!")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"BPE merges: {tokenizer.num_merges}")
    print(f"Checkpoint step: {checkpoint['step']}")

    return model, tokenizer, device, config


def decode_continuation(
    tokenizer,
    all_token_ids,
    prompt_token_count,
    skip_special_tokens=False,
):
    """Decode generated continuation tokens without slicing by character length."""
    if not isinstance(prompt_token_count, int) or isinstance(
        prompt_token_count, bool
    ):
        raise TypeError("prompt_token_count must be an integer")
    if prompt_token_count < 0:
        raise ValueError("prompt_token_count cannot be negative")

    new_token_ids = list(all_token_ids[prompt_token_count:])
    if not new_token_ids:
        return ""
    return tokenizer.decode(
        new_token_ids,
        skip_special_tokens=skip_special_tokens,
    )


# ============================================================
# 3. GENERATE TEXT FROM A PROMPT
# ============================================================

def generate_from_prompt(
    model,
    tokenizer,
    prompt,
    device,
    config,
    max_new_tokens=80,
    strategy="greedy",
    temperature=1.0,
    top_k=None,
    top_p=0.9,
    repetition_penalty=1.0,
    frequency_penalty=0.0,
    return_continuation=False,
):

    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string")

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")

    # Convert the prompt into BPE token IDs.
    prompt_ids = tokenizer.encode(prompt)

    if not prompt_ids:
        raise ValueError("Prompt produced no token IDs")

    if len(prompt_ids) > config["block_size"]:
        raise ValueError(
            f"Prompt has {len(prompt_ids)} tokens, "
            f"but block_size is {config['block_size']}"
        )

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    print(f"\nPrompt token count: {len(prompt_ids)}")

    # Generate new token IDs.
    generated_ids = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        block_size=config["block_size"],
        strategy=strategy,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        tokenizer=tokenizer,
    )

    # --------------------------------------------------------
    # DIAGNOSTIC: INSPECT GENERATED TOKENS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DIAGNOSTIC: INSPECT GENERATED TOKENS")
    print("=" * 60)

    # The generation engine returns the original prompt
    # followed by the newly generated tokens.
    all_token_ids = generated_ids[0].tolist()

    # Remove the prompt tokens to isolate new tokens.
    new_token_ids = all_token_ids[len(prompt_ids):]

    print("\nGENERATED TOKEN IDS")
    print(new_token_ids)

    # Convert each generated ID into its BPE token.
    generated_bpe_tokens = [
        tokenizer.id_to_token[token_id]
        for token_id in new_token_ids
    ]

    print("\nGENERATED BPE TOKENS")
    print(generated_bpe_tokens)

    # Decode only the newly generated tokens.
    continuation = decode_continuation(
        tokenizer,
        all_token_ids,
        len(prompt_ids),
        skip_special_tokens=False,
    )

    print("\nRAW DECODED CONTINUATION")
    print(repr(continuation))

    # Decode the complete prompt and generated continuation.
    complete_text = tokenizer.decode(
        all_token_ids,
        skip_special_tokens=False
    )

    print("\nCOMPLETE GENERATED TEXT")
    print(repr(complete_text))

    print("=" * 60)

    if return_continuation:
        return complete_text, continuation
    return complete_text


# ============================================================
# 4. INTERACTIVE GENERATION
# ============================================================
def main():

    print("\n" + "=" * 65)
    print("SHAKESPEARE GPT - DECODING STRATEGY EXPERIMENT")
    print("=" * 65)

    model, tokenizer, device, config = (
        load_model_and_tokenizer()
    )

    print("\nModel is ready!")

    prompt = input(
        "\nEnter your Shakespeare-style prompt: "
    )

    strategies = [
        {
            "name": "GREEDY",
            "strategy": "greedy",
            "temperature": 1.0,
            "top_k": None,
            "top_p": 0.9
        },
        {
            "name": "TEMPERATURE",
            "strategy": "temperature",
            "temperature": 0.8,
            "top_k": None,
            "top_p": 0.9
        },
        {
            "name": "TOP-K",
            "strategy": "top_k",
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.9
        },
        {
            "name": "TOP-P",
            "strategy": "top_p",
            "temperature": 1.0,
            "top_k": None,
            "top_p": 0.9
        },
        {
            "name": "COMBINED",
            "strategy": "combined",
            "temperature": 0.8,
            "top_k": 20,
            "top_p": 0.9
        }
    ]

    max_new_tokens = 80

    print("\nPROMPT")
    print(prompt)

    print(f"\nNew tokens per strategy: {max_new_tokens}")

    for index, settings in enumerate(strategies, start=1):

        print("\n" + "=" * 65)
        print(
            f"EXPERIMENT {index}/5: "
            f"{settings['name']}"
        )
        print("=" * 65)

        # Reset random seed so sampling is reproducible.
        torch.manual_seed(42)

        _, continuation = generate_from_prompt(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            config=config,
            max_new_tokens=max_new_tokens,
            strategy=settings["strategy"],
            temperature=settings["temperature"],
            top_k=settings["top_k"],
            top_p=settings["top_p"],
            return_continuation=True,
        )

        print("\nGENERATED CONTINUATION")
        print("-" * 65)
        print(continuation)
        print("-" * 65)

    print("\nALL FIVE EXPERIMENTS COMPLETED!")


if __name__ == "__main__":
    main()
