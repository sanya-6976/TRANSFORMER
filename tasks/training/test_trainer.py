
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from tasks.training.checkpoint import load_checkpoint
from tasks.training.trainer import train_model


# ==================================================
# 1. SMALL TEST MODEL
# ==================================================

class TinyLanguageModel(nn.Module):

    def __init__(self, vocab_size=16):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            8
        )

        self.output = nn.Linear(
            8,
            vocab_size
        )

    def forward(self, input_ids):

        embeddings = self.embedding(input_ids)

        logits = self.output(embeddings)

        return logits


# ==================================================
# 2. SYNTHETIC DATA
# ==================================================

def create_test_data():

    torch.manual_seed(42)

    train_data = torch.randint(
        0,
        16,
        (100,),
        dtype=torch.long
    )

    val_data = torch.randint(
        0,
        16,
        (100,),
        dtype=torch.long
    )

    return train_data, val_data


# ==================================================
# 3. SHARED TRAINING SETTINGS
# ==================================================

def run_training(
    model,
    optimizer,
    train_data,
    val_data,
    temp_dir,
    max_steps,
    start_step=0,
    initial_history=None,
    best_val_loss=None
):

    return train_model(
        model=model,
        train_data=train_data,
        val_data=val_data,
        optimizer=optimizer,
        batch_size=2,
        block_size=8,
        max_steps=max_steps,
        eval_interval=2,
        eval_iters=2,
        device="cpu",
        max_grad_norm=1.0,
        latest_checkpoint_path=str(
            Path(temp_dir) / "latest.pt"
        ),
        best_checkpoint_path=str(
            Path(temp_dir) / "best.pt"
        ),
        loss_plot_path=str(
            Path(temp_dir) / "loss.png"
        ),
        start_step=start_step,
        initial_history=initial_history,
        best_val_loss=best_val_loss
    )


# ==================================================
# 4. TEST FRESH TRAINING
# ==================================================

def test_fresh_training_starts_at_zero():

    torch.manual_seed(42)

    model = TinyLanguageModel()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    train_data, val_data = create_test_data()

    with tempfile.TemporaryDirectory() as temp_dir:

        history = run_training(
            model=model,
            optimizer=optimizer,
            train_data=train_data,
            val_data=val_data,
            temp_dir=temp_dir,
            max_steps=3
        )

        checkpoint = torch.load(
            Path(temp_dir) / "latest.pt",
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["step"] == 2

        assert len(history) == 2

        assert history[0]["step"] == 0
        assert history[-1]["step"] == 2


# ==================================================
# 5. TEST RESUME STEP
# ==================================================

def test_resume_starts_at_requested_step():

    torch.manual_seed(42)

    model = TinyLanguageModel()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    train_data, val_data = create_test_data()

    previous_history = [
        {
            "step": 0,
            "train_loss": 3.0,
            "val_loss": 3.2
        },
        {
            "step": 10,
            "train_loss": 2.5,
            "val_loss": 2.8
        }
    ]

    with tempfile.TemporaryDirectory() as temp_dir:

        history = run_training(
            model=model,
            optimizer=optimizer,
            train_data=train_data,
            val_data=val_data,
            temp_dir=temp_dir,
            start_step=11,
            max_steps=14,
            initial_history=previous_history,
            best_val_loss=2.8
        )

        checkpoint = torch.load(
            Path(temp_dir) / "latest.pt",
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["step"] == 13

        assert len(history) == 4

        assert history[0]["step"] == 0
        assert history[1]["step"] == 10

        assert history[-1]["step"] == 13


# ==================================================
# 6. TEST BEST VALIDATION LOSS PRESERVATION
# ==================================================

def test_previous_best_loss_is_preserved():

    torch.manual_seed(42)

    model = TinyLanguageModel()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    train_data, val_data = create_test_data()

    previous_history = [
        {
            "step": 0,
            "train_loss": 3.0,
            "val_loss": 1.0
        }
    ]

    with tempfile.TemporaryDirectory() as temp_dir:

        best_path = Path(temp_dir) / "best.pt"

        # Create a checkpoint representing the old best.
        from tasks.training.checkpoint import save_checkpoint

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            step=0,
            history=previous_history,
            path=best_path,
            config={}
        )

        original_checkpoint = torch.load(
            best_path,
            map_location="cpu",
            weights_only=True
        )

        run_training(
            model=model,
            optimizer=optimizer,
            train_data=train_data,
            val_data=val_data,
            temp_dir=temp_dir,
            start_step=1,
            max_steps=2,
            initial_history=previous_history
        )

        updated_checkpoint = torch.load(
            best_path,
            map_location="cpu",
            weights_only=True
        )

        # The old checkpoint must remain untouched
        # because its validation loss was already 1.0.
        assert updated_checkpoint["step"] == 0

        for key, value in original_checkpoint[
            "model_state_dict"
        ].items():

            assert torch.equal(
                value,
                updated_checkpoint["model_state_dict"][key]
            )


# ==================================================
# 7. TEST INVALID RESUME CONFIGURATION
# ==================================================

def test_invalid_resume_step_is_rejected():

    model = TinyLanguageModel()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    train_data, val_data = create_test_data()

    with tempfile.TemporaryDirectory() as temp_dir:

        try:

            run_training(
                model=model,
                optimizer=optimizer,
                train_data=train_data,
                val_data=val_data,
                temp_dir=temp_dir,
                start_step=10,
                max_steps=10
            )

        except ValueError as error:

            assert "max_steps must be greater" in str(error)

        else:

            raise AssertionError(
                "Invalid resume configuration was accepted"
            )

def test_checkpoint_resume_restores_training_progress():

    torch.manual_seed(42)

    train_data, val_data = create_test_data()

    with tempfile.TemporaryDirectory() as temp_dir:

        baseline_dir = Path(temp_dir) / "baseline"
        continuation_dir = Path(temp_dir) / "continuation"

        baseline_dir.mkdir()
        continuation_dir.mkdir()

        # ------------------------------------------
        # 1. TRAIN THE INITIAL MODEL
        # ------------------------------------------

        original_model = TinyLanguageModel()

        original_optimizer = torch.optim.AdamW(
            original_model.parameters(),
            lr=0.001
        )

        original_history = run_training(
            model=original_model,
            optimizer=original_optimizer,
            train_data=train_data,
            val_data=val_data,
            temp_dir=baseline_dir,
            max_steps=3
        )

        # ------------------------------------------
        # 2. CREATE A FRESH MODEL AND OPTIMIZER
        # ------------------------------------------

        resumed_model = TinyLanguageModel()

        resumed_optimizer = torch.optim.AdamW(
            resumed_model.parameters(),
            lr=0.001
        )

        # ------------------------------------------
        # 3. RESTORE THE CHECKPOINT
        # ------------------------------------------

        restored = load_checkpoint(
            path=baseline_dir / "latest.pt",
            model=resumed_model,
            optimizer=resumed_optimizer,
            device="cpu"
        )

        assert restored["step"] == 2
        assert restored["history"] == original_history

        # ------------------------------------------
        # 4. CONTINUE TRAINING
        # ------------------------------------------

        previous_best_loss = min(
            record["val_loss"]
            for record in restored["history"]
        )

        resumed_history = run_training(
            model=resumed_model,
            optimizer=resumed_optimizer,
            train_data=train_data,
            val_data=val_data,
            temp_dir=continuation_dir,
            start_step=restored["step"] + 1,
            max_steps=5,
            initial_history=restored["history"],
            best_val_loss=previous_best_loss
        )

        # ------------------------------------------
        # 5. VERIFY CONTINUATION
        # ------------------------------------------

        final_checkpoint = torch.load(
            continuation_dir / "latest.pt",
            map_location="cpu",
            weights_only=True
        )

        assert final_checkpoint["step"] == 4

        assert len(resumed_history) == 3

        assert resumed_history[0]["step"] == 0
        assert resumed_history[1]["step"] == 2
        assert resumed_history[-1]["step"] == 4

        assert (
            resumed_history[:2] == original_history
        )
