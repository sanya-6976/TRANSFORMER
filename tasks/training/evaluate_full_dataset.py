
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.training.checkpoint import (
    extract_model_config,
    resolve_tokenizer_path,
)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "shakespeare_continuation"
    / "best_checkpoint.pt"
)

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "data"
    / "tokenized"
    / "bpe_tokenizer.json"
)


# ==================================================
# 2. COMMAND-LINE ARGUMENTS
# ==================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Evaluate a GPT checkpoint on the full dataset."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to the checkpoint file."
    )

    return parser.parse_args()


# ==================================================
# 3. FULL-DATASET EVALUATION FUNCTION
# ==================================================

def evaluate_full_dataset(
    model,
    data,
    block_size,
    device,
):
    """
    Evaluate every next-token target exactly once.

    Uses overlapping windows to preserve context.
    Only newly introduced target positions are scored.

    Returns:
        average_loss: Token-weighted cross-entropy.
        total_tokens: Number of evaluated targets.
    """

    if not isinstance(data, torch.Tensor):
        raise TypeError("data must be a PyTorch tensor")

    if data.ndim != 1:
        raise ValueError("data must be a 1D tensor")

    if data.dtype != torch.long:
        raise TypeError("data must have dtype torch.long")

    if len(data) <= 1:
        raise ValueError("Dataset must contain at least 2 tokens")

    if block_size <= 1:
        raise ValueError("block_size must be greater than 1")

    stride = block_size // 2

    if stride <= 0 or stride >= block_size:
        raise ValueError("Invalid evaluation stride")

    total_loss = 0.0
    total_tokens = 0

    previous_end = 0
    start = 0

    was_training = model.training

    try:
        model.eval()

        with torch.inference_mode():

            while start < len(data) - 1:

                end = min(
                    start + block_size,
                    len(data) - 1
                )

                x = data[start:end].unsqueeze(0).to(device)

                y = data[start + 1:end + 1].unsqueeze(0).to(device)

                logits = model(x)

                score_start = max(
                    0,
                    previous_end - start
                )

                selected_logits = logits[:, score_start:, :]
                selected_targets = y[:, score_start:]

                loss_sum = F.cross_entropy(
                    selected_logits.reshape(
                        -1,
                        selected_logits.shape[-1]
                    ),
                    selected_targets.reshape(-1),
                    reduction="sum"
                )

                total_loss += loss_sum.item()
                total_tokens += selected_targets.numel()

                previous_end = end

                if end == len(data) - 1:
                    break

                start += stride
    finally:
        model.train(was_training)

    expected_tokens = len(data) - 1

    if total_tokens != expected_tokens:
        raise RuntimeError(
            "Evaluation token-count mismatch: "
            f"expected {expected_tokens}, got {total_tokens}"
        )

    average_loss = total_loss / total_tokens

    if not torch.isfinite(torch.tensor(average_loss)):
        raise RuntimeError("Evaluation produced a non-finite loss")

    return average_loss, total_tokens


# ==================================================
# 4. MAIN EVALUATION
# ==================================================

def main():

    args = parse_args()
    checkpoint_path = args.checkpoint.resolve()

    print("\nFULL-DATASET EVALUATION")
    print("=" * 55)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    config = extract_model_config(checkpoint)
    tokenizer_path = resolve_tokenizer_path(
        checkpoint,
        project_root=PROJECT_ROOT,
    )

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training step: {checkpoint['step']}")

    train_data, val_data, tokenizer = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        tokenizer_path=tokenizer_path
    )

    if tokenizer.vocab_size != config["vocab_size"]:
        raise ValueError(
            "Tokenizer vocabulary does not match checkpoint"
        )

    block_size = config["block_size"]

    model = GPTModel(
        vocab_size=config["vocab_size"],
        max_seq_len=block_size,
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        expansion_factor=config["expansion_factor"],
        dropout=config["dropout"],
        tie_weights=config["tie_weights"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    device = torch.device("cpu")
    model.to(device)

    print("\nMODEL RESTORED")
    print("-" * 55)
    print(f"Vocabulary size: {config['vocab_size']}")
    print(f"Context length: {block_size}")
    print(f"Transformer layers: {config['num_layers']}")
    print(f"Attention heads: {config['num_heads']}")
    print(f"Embedding dimension: {config['embedding_dim']}")
    print(f"Device: {device}")

    print("\nEvaluating training dataset...")

    train_loss, train_tokens = evaluate_full_dataset(
        model=model,
        data=train_data,
        block_size=block_size,
        device=device
    )

    print("Evaluating validation dataset...")

    val_loss, val_tokens = evaluate_full_dataset(
        model=model,
        data=val_data,
        block_size=block_size,
        device=device
    )

    print("\n" + "=" * 55)
    print("FULL-DATASET EVALUATION RESULTS")
    print("=" * 55)

    print(f"Checkpoint step: {checkpoint['step']:,}")

    print("\nTraining dataset:")
    print(f"Evaluated targets: {train_tokens:,}")
    print(f"Cross-entropy loss: {train_loss:.6f}")

    print("\nValidation dataset:")
    print(f"Evaluated targets: {val_tokens:,}")
    print(f"Cross-entropy loss: {val_loss:.6f}")

    print("\nGeneralization comparison:")
    print(f"Train loss: {train_loss:.6f}")
    print(f"Validation loss: {val_loss:.6f}")
    print(f"Loss difference: {val_loss - train_loss:.6f}")

    if train_loss > 0:
        ratio = val_loss / train_loss
        print(f"Validation/train loss ratio: {ratio:.4f}")

    print("\nFull-dataset evaluation completed successfully!")


if __name__ == "__main__":
    main()
