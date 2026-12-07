import shutil
from pathlib import Path

import torch

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.training.checkpoint import load_checkpoint
from tasks.training.reproducibility import seed_everything
from tasks.training.trainer import train_model

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"

BASELINE_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "shakespeare_1000_step"

BASELINE_LATEST_CHECKPOINT = BASELINE_CHECKPOINT_DIR / "latest_checkpoint.pt"

BASELINE_BEST_CHECKPOINT = BASELINE_CHECKPOINT_DIR / "best_checkpoint.pt"

EXPERIMENT_NAME = "shakespeare_continuation"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / EXPERIMENT_NAME

OUTPUT_DIR = PROJECT_ROOT / "outputs" / EXPERIMENT_NAME

LATEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "latest_checkpoint.pt"

BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "best_checkpoint.pt"

LOSS_PLOT_PATH = OUTPUT_DIR / "training_loss.png"


def _ensure_checkpoint_destinations_available():
    for path in (
        LATEST_CHECKPOINT_PATH,
        BEST_CHECKPOINT_PATH,
    ):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite continuation checkpoint: {path}"
            )


# ============================================================
# 2. TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 2
BLOCK_SIZE = 64

START_STEP = 1000
MAX_STEPS = 2000

EVAL_INTERVAL = 50
EVAL_ITERS = 10

LEARNING_RATE = 3e-4
MAX_GRAD_NORM = 1.0

EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 6
EXPANSION_FACTOR = 4
DROPOUT = 0.0
SEED = 42
DETERMINISTIC = True


# ============================================================
# 3. MAIN
# ============================================================


def main():
    _ensure_checkpoint_destinations_available()
    reproducibility = seed_everything(
        seed=SEED,
        deterministic=DETERMINISTIC,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("TRANSFORMER CONTINUATION TRAINING")
    print("=" * 60)

    print(f"Device: {device}")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Global steps: {START_STEP} to {MAX_STEPS - 1}")

    # --------------------------------------------------------
    # 3.1 Verify required baseline files
    # --------------------------------------------------------

    if not BASELINE_LATEST_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Baseline latest checkpoint not found: {BASELINE_LATEST_CHECKPOINT}"
        )

    if not BASELINE_BEST_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Baseline best checkpoint not found: {BASELINE_BEST_CHECKPOINT}"
        )

    # --------------------------------------------------------
    # 3.2 Load tokenizer and dataset
    # --------------------------------------------------------

    train_data, val_data, tokenizer = prepare_bpe_data(tokenizer_path=TOKENIZER_PATH)

    vocab_size = tokenizer.vocab_size

    print(f"Vocabulary size: {vocab_size}")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")

    # --------------------------------------------------------
    # 3.3 Reconstruct the exact baseline architecture
    # --------------------------------------------------------

    model = GPTModel(
        vocab_size=vocab_size,
        max_seq_len=BLOCK_SIZE,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        expansion_factor=EXPANSION_FACTOR,
        dropout=DROPOUT,
        tie_weights=True,
    ).to(device)

    # Create the same optimizer configuration.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # --------------------------------------------------------
    # 3.4 Restore model and optimizer from step 999
    # --------------------------------------------------------

    restored = load_checkpoint(
        path=BASELINE_LATEST_CHECKPOINT, model=model, optimizer=optimizer, device=device
    )
    print(f"Checkpoint RNG state restored: {restored['rng_state_restored']}")

    restored_step = restored["step"]

    if restored_step + 1 != START_STEP:
        raise ValueError(
            f"Expected to resume at step {START_STEP}, "
            f"but checkpoint requires step {restored_step + 1}."
        )

    previous_history = restored["history"]

    if not previous_history:
        raise ValueError("The baseline checkpoint has no training history.")

    # --------------------------------------------------------
    # 3.5 Verify architecture compatibility
    # --------------------------------------------------------

    saved_config = restored.get("config") or {}

    saved_deterministic = saved_config.get("deterministic")
    if saved_deterministic is not None and saved_deterministic != DETERMINISTIC:
        raise ValueError(
            "Checkpoint deterministic setting does not match this run: "
            f"saved={saved_deterministic}, current={DETERMINISTIC}"
        )

    original_seed = saved_config.get("seed", SEED)

    expected_config = {
        "vocab_size": vocab_size,
        "block_size": BLOCK_SIZE,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "expansion_factor": EXPANSION_FACTOR,
        "dropout": DROPOUT,
        "tie_weights": True,
    }

    for key, expected_value in expected_config.items():
        saved_value = saved_config.get(key)

        if saved_value is not None and saved_value != expected_value:
            raise ValueError(
                f"Checkpoint configuration mismatch for '{key}': "
                f"saved={saved_value}, expected={expected_value}"
            )

    # --------------------------------------------------------
    # 3.6 Recover the previous best validation loss
    # --------------------------------------------------------

    previous_best_loss = min(record["val_loss"] for record in previous_history)

    print(f"Restored checkpoint step: {restored_step}")
    print(f"Next training step: {restored_step + 1}")
    print(f"Previous best validation loss: {previous_best_loss:.6f}")

    # --------------------------------------------------------
    # 3.7 Prepare separate experiment directories
    # --------------------------------------------------------

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve the original best model in the new experiment.
    shutil.copy2(BASELINE_BEST_CHECKPOINT, BEST_CHECKPOINT_PATH)

    print(f"New checkpoint directory: {CHECKPOINT_DIR}")
    print(f"New output directory: {OUTPUT_DIR}")

    # --------------------------------------------------------
    # 3.8 Experiment metadata
    # --------------------------------------------------------

    training_config = {
        "experiment_name": EXPERIMENT_NAME,
        "baseline_checkpoint": str(BASELINE_LATEST_CHECKPOINT),
        "baseline_best_checkpoint": str(BASELINE_BEST_CHECKPOINT),
        "start_step": START_STEP,
        "max_steps": MAX_STEPS,
        "additional_updates": MAX_STEPS - START_STEP,
        "vocab_size": vocab_size,
        "tokenizer_path": str(
            TOKENIZER_PATH.relative_to(PROJECT_ROOT)
            if TOKENIZER_PATH.is_relative_to(PROJECT_ROOT)
            else TOKENIZER_PATH
        ),
        "batch_size": BATCH_SIZE,
        "block_size": BLOCK_SIZE,
        "eval_interval": EVAL_INTERVAL,
        "eval_iters": EVAL_ITERS,
        "learning_rate": LEARNING_RATE,
        "max_grad_norm": MAX_GRAD_NORM,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "expansion_factor": EXPANSION_FACTOR,
        "dropout": DROPOUT,
        "tie_weights": True,
        "device": device,
        "seed": original_seed,
        "deterministic": DETERMINISTIC,
        "reproducibility": {
            **reproducibility,
            "process_initial_seed": SEED,
            "original_training_seed": original_seed,
            "resume_rng_state_restored": restored["rng_state_restored"],
        },
    }

    # --------------------------------------------------------
    # 3.9 Continue training
    # --------------------------------------------------------

    print("\nStarting continuation training...\n")

    history = train_model(
        model=model,
        train_data=train_data,
        val_data=val_data,
        optimizer=optimizer,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        max_steps=MAX_STEPS,
        eval_interval=EVAL_INTERVAL,
        eval_iters=EVAL_ITERS,
        device=device,
        max_grad_norm=MAX_GRAD_NORM,
        latest_checkpoint_path=LATEST_CHECKPOINT_PATH,
        best_checkpoint_path=BEST_CHECKPOINT_PATH,
        loss_plot_path=LOSS_PLOT_PATH,
        start_step=START_STEP,
        initial_history=previous_history,
        best_val_loss=previous_best_loss,
        extra_config=training_config,
    )

    print("\nContinuation training completed.")
    print(f"Latest checkpoint: {LATEST_CHECKPOINT_PATH}")
    print(f"Best checkpoint: {BEST_CHECKPOINT_PATH}")
    print(f"Loss plot: {LOSS_PLOT_PATH}")
    print(f"History records: {len(history)}")


if __name__ == "__main__":
    main()
