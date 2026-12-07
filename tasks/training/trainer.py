

import torch

from tasks.data.batch_loader import get_batch
from tasks.model.language_model_loss import LanguageModelLoss
from tasks.training.checkpoint import save_checkpoint
from tasks.training.plot_loss import plot_loss

# ==================================================
# 1. ESTIMATE TRAINING / VALIDATION LOSS
# ==================================================

@torch.no_grad()
def estimate_loss(
    model,
    train_data,
    val_data,
    batch_size,
    block_size,
    eval_iters,
    device="cpu"
):
    # Remember the model's current mode.
    was_training = model.training

    # Switch off training-specific behavior.
    model.eval()

    loss_function = LanguageModelLoss()

    results = {}

    datasets = {
        "train": train_data,
        "val": val_data
    }

    fork_devices = []
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        fork_devices = [dev.index if dev.index is not None else torch.cuda.current_device()]

    try:
        with torch.random.fork_rng(devices=fork_devices, enabled=True):
            for split, data in datasets.items():

                losses = []

                for _ in range(eval_iters):

                    x, y = get_batch(
                        data=data,
                        batch_size=batch_size,
                        block_size=block_size,
                        device=device
                    )

                    logits = model(x)

                    loss = loss_function(logits, y)

                    losses.append(loss.item())

                results[split] = sum(losses) / len(losses)
    finally:
        # Restore the previous model mode even on failure.
        model.train(was_training)

    return results


# ==================================================
# 2. MAIN TRAINING LOOP
# ==================================================

def train_model(
    model,
    train_data,
    val_data,
    optimizer,
    batch_size=4,
    block_size=64,
    max_steps=1000,
    eval_interval=100,
    eval_iters=20,
    device="cpu",
    max_grad_norm=1.0,
    latest_checkpoint_path="checkpoints/latest_checkpoint.pt",
    best_checkpoint_path="checkpoints/best_checkpoint.pt",
    loss_plot_path="outputs/training_loss.png",
    extra_config=None,
    start_step=0,
    initial_history=None,
    best_val_loss=None,
    scheduler=None,
):

    # --------------------------------------------------
    # STEP 1: VALIDATE TRAINING CONFIGURATION
    # --------------------------------------------------

    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    if start_step < 0:
        raise ValueError("start_step cannot be negative")

    if max_steps <= start_step:
        raise ValueError(
            "max_steps must be greater than start_step"
        )

    if eval_interval <= 0 or eval_iters <= 0:
        raise ValueError(
            "eval_interval and eval_iters must be positive"
        )

    if batch_size <= 0 or block_size <= 0:
        raise ValueError(
            "batch_size and block_size must be positive"
        )

    if max_grad_norm <= 0:
        raise ValueError(
            "max_grad_norm must be positive"
        )

    # --------------------------------------------------
    # STEP 2: RESTORE TRAINING HISTORY
    # --------------------------------------------------

    if initial_history is None:
        history = []
    else:
        history = list(initial_history)

    # Reconstruct the best validation loss when it
    # has not been explicitly provided.
    if best_val_loss is None:

        best_val_loss = min(
            (
                record["val_loss"]
                for record in history
            ),
            default=float("inf")
        )

    model.train()

    loss_function = LanguageModelLoss()

    # --------------------------------------------------
    # STEP 3: STORE TRAINING CONFIGURATION
    # --------------------------------------------------

    config = {
        "batch_size": batch_size,
        "block_size": block_size,
        "max_steps": max_steps,
        "eval_interval": eval_interval,
        "eval_iters": eval_iters,
        "max_grad_norm": max_grad_norm,
        "start_step": start_step
    }

    if extra_config is not None:
        config.update(extra_config)

    # --------------------------------------------------
    # STEP 4: TRAIN FROM THE REQUESTED GLOBAL STEP
    # --------------------------------------------------

    print(
        f"\nTraining starts at step {start_step}"
    )

    print(
        f"Training ends at step {max_steps - 1}"
    )

    for step in range(start_step, max_steps):

        # 1. Get a random training batch.
        x, y = get_batch(
            data=train_data,
            batch_size=batch_size,
            block_size=block_size,
            device=device
        )

        # 2. Clear previous gradients.
        optimizer.zero_grad(set_to_none=True)

        # 3. Forward pass.
        logits = model(x)

        # 4. Calculate training loss.
        loss = loss_function(logits, y)

        # 5. Backpropagation.
        loss.backward()

        # 6. Prevent excessively large gradients.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_grad_norm
        )

        # 7. Update model parameters.
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # --------------------------------------------------
        # STEP 5: EVALUATION AND CHECKPOINT SAVING
        # --------------------------------------------------

        if step % eval_interval == 0 or step == max_steps - 1:

            losses = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                batch_size=batch_size,
                block_size=block_size,
                eval_iters=eval_iters,
                device=device
            )

            record = {
                "step": step,
                "train_loss": losses["train"],
                "val_loss": losses["val"]
            }

            history.append(record)

            print(
                f"Step {step:5d} | "
                f"Train Loss: {losses['train']:.4f} | "
                f"Validation Loss: {losses['val']:.4f}"
            )

            # ------------------------------------------
            # SAVE LATEST CHECKPOINT
            # ------------------------------------------

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=step,
                history=history,
                path=latest_checkpoint_path,
                config=config,
                scheduler=scheduler,
            )

            # ------------------------------------------
            # SAVE BEST CHECKPOINT
            # ------------------------------------------

            if losses["val"] < best_val_loss:

                best_val_loss = losses["val"]

                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    step=step,
                    history=history,
                    path=best_checkpoint_path,
                    config=config,
                    scheduler=scheduler,
                )

                print(
                    f"New best model! "
                    f"Validation Loss: {best_val_loss:.4f}"
                )

            # ------------------------------------------
            # UPDATE LOSS GRAPH
            # ------------------------------------------

            plot_loss(
                history=history,
                save_path=loss_plot_path
            )

    # --------------------------------------------------
    # STEP 6: REPORT RESULTS
    # --------------------------------------------------

    print("\nTraining completed!")

    print(
        f"Best validation loss: {best_val_loss:.4f}"
    )

    print(
        "Latest checkpoint:",
        latest_checkpoint_path
    )

    print(
        "Best checkpoint:",
        best_checkpoint_path
    )

    print(
        "Loss graph:",
        loss_plot_path
    )

    return history
