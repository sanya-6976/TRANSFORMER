from pathlib import Path

import torch

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.training.reproducibility import seed_everything
from tasks.training.trainer import train_model

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TOKENIZER_PATH = PROJECT_ROOT / "data/tokenized/bpe_tokenizer.json"

# Keep this experiment separate from the original smoke test.
EXPERIMENT_NAME = "shakespeare_1000_step"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / EXPERIMENT_NAME
OUTPUT_DIR = PROJECT_ROOT / "outputs" / EXPERIMENT_NAME

LATEST_CHECKPOINT = CHECKPOINT_DIR / "latest_checkpoint.pt"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best_checkpoint.pt"
LOSS_PLOT = OUTPUT_DIR / "training_loss.png"


def _ensure_checkpoint_destinations_available():
    for path in (
        LATEST_CHECKPOINT,
        BEST_CHECKPOINT,
    ):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite baseline checkpoint: {path}")


# ============================================================
# 2. TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 2
BLOCK_SIZE = 64

MAX_STEPS = 1000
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
# 3. MAIN TRAINING FUNCTION
# ============================================================


def main():
    _ensure_checkpoint_destinations_available()
    reproducibility = seed_everything(
        seed=SEED,
        deterministic=DETERMINISTIC,
    )

    print("\n" + "=" * 60)
    print("GPT TRAINING")
    print("=" * 60)
    print(f"Seed: {SEED} | Deterministic algorithms: {DETERMINISTIC}")

    # Select available hardware.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nTraining device: {device}")

    # --------------------------------------------------------
    # STEP 1: PREPARE EXPERIMENT DIRECTORIES
    # --------------------------------------------------------

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Checkpoint directory: {CHECKPOINT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    # --------------------------------------------------------
    # STEP 1: LOAD BPE DATA
    # --------------------------------------------------------

    print("\nLoading BPE data...")

    train_data, val_data, tokenizer = prepare_bpe_data(tokenizer_path=TOKENIZER_PATH)

    vocab_size = tokenizer.vocab_size

    print(f"\nVocabulary size: {vocab_size}")
    print(f"Number of BPE merges: {len(tokenizer.merges)}")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")

    # --------------------------------------------------------
    # STEP 2: INITIALIZE GPT
    # --------------------------------------------------------

    print("\nInitializing GPT model...")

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

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")

    # --------------------------------------------------------
    # STEP 3: INITIALIZE OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print("Optimizer: AdamW")
    print(f"Learning rate: {LEARNING_RATE}")

    # --------------------------------------------------------
    # STEP 4: SAVE CONFIGURATION METADATA
    # --------------------------------------------------------

    training_config = {
        "vocab_size": vocab_size,
        "num_merges": len(tokenizer.merges),
        "tokenizer_path": str(TOKENIZER_PATH.relative_to(PROJECT_ROOT)),
        "batch_size": BATCH_SIZE,
        "block_size": BLOCK_SIZE,
        "max_steps": MAX_STEPS,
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
        "device": str(device),
        "seed": SEED,
        "deterministic": DETERMINISTIC,
        "reproducibility": reproducibility,
    }

    # --------------------------------------------------------
    # STEP 5: START TRAINING
    # --------------------------------------------------------

    print("\nStarting training...\n")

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
        latest_checkpoint_path=str(LATEST_CHECKPOINT),
        best_checkpoint_path=str(BEST_CHECKPOINT),
        loss_plot_path=str(LOSS_PLOT),
        extra_config=training_config,
    )

    # --------------------------------------------------------
    # STEP 6: REPORT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("GPT TRAINING FINISHED")
    print("=" * 60)

    print(f"Evaluation records: {len(history)}")
    print(f"Latest checkpoint: {LATEST_CHECKPOINT}")
    print(f"Best checkpoint: {BEST_CHECKPOINT}")
    print(f"Loss graph: {LOSS_PLOT}")


if __name__ == "__main__":
    main()
