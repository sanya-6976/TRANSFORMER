import warnings
from pathlib import Path

import torch

from tasks.model.gpt_model import GPTModel
from tasks.training.reproducibility import (
    capture_rng_state,
    restore_rng_state,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER_RELATIVE_PATH = Path("data") / "tokenized" / "bpe_tokenizer.json"
REQUIRED_MODEL_CONFIG_KEYS = (
    "vocab_size",
    "block_size",
    "embedding_dim",
    "num_heads",
    "num_layers",
    "expansion_factor",
    "dropout",
    "tie_weights",
)


def extract_model_config(checkpoint):
    """Extract normalized model configuration from flat or nested checkpoints."""
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary")
    raw_config = checkpoint.get("config")
    if raw_config is None:
        raise ValueError(
            "Checkpoint must contain a dictionary 'config' field"
        )
    if not isinstance(raw_config, dict):
        raise TypeError("Checkpoint 'config' field must be a dictionary")
    if "vocab_size" in raw_config:
        arch_config = raw_config
    elif isinstance(raw_config.get("experiment"), dict) and isinstance(
        raw_config["experiment"].get("architecture"), dict
    ):
        arch_config = raw_config["experiment"]["architecture"]
    elif isinstance(raw_config.get("architecture"), dict):
        arch_config = raw_config["architecture"]
    else:
        raise ValueError(
            "Checkpoint config does not contain flat architecture keys or "
            "nested experiment['architecture'] configuration"
        )

    missing_keys = [
        key for key in REQUIRED_MODEL_CONFIG_KEYS if key not in arch_config
    ]
    if missing_keys:
        raise ValueError(
            "Checkpoint model configuration is missing required keys: "
            + ", ".join(missing_keys)
        )

    normalized = {
        key: arch_config[key] for key in REQUIRED_MODEL_CONFIG_KEYS
    }
    if "tokenizer_path" in raw_config and raw_config["tokenizer_path"] is not None:
        normalized["tokenizer_path"] = raw_config["tokenizer_path"]
    elif "tokenizer_path" in arch_config and arch_config["tokenizer_path"] is not None:
        normalized["tokenizer_path"] = arch_config["tokenizer_path"]

    return normalized


def resolve_tokenizer_path(
    config_or_checkpoint,
    project_root=None,
    default_relative_path=DEFAULT_TOKENIZER_RELATIVE_PATH,
):
    """Resolve a tokenizer path portably without mutating checkpoint metadata."""
    root = PROJECT_ROOT if project_root is None else Path(project_root)

    if (
        isinstance(config_or_checkpoint, dict)
        and "config" in config_or_checkpoint
        and isinstance(config_or_checkpoint["config"], dict)
    ):
        raw_config = config_or_checkpoint["config"]
    elif isinstance(config_or_checkpoint, dict):
        raw_config = config_or_checkpoint
    else:
        raise TypeError("config_or_checkpoint must be a dictionary")

    configured = raw_config.get("tokenizer_path")
    if configured is None:
        candidate = root / Path(default_relative_path)
        if not candidate.exists():
            raise FileNotFoundError(
                f"Tokenizer file not found at default path: {candidate}"
            )
        return candidate

    normalized_text = str(configured).replace("\\", "/")
    configured_path = Path(normalized_text)
    if not configured_path.is_absolute():
        candidate = (root / configured_path).resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Tokenizer file not found: {candidate}")

    # Absolute legacy path: use directly if valid, else fall back cleanly to
    # project-relative tokenizer locations without rewriting historical files.
    if configured_path.exists():
        return configured_path

    for fallback in (
        root / "data" / "tokenized" / configured_path.name,
        root / Path(default_relative_path),
    ):
        if fallback.exists():
            return fallback

    raise FileNotFoundError(
        f"Tokenizer file not found at configured path '{configured}' "
        f"or project-relative fallback under '{root}'"
    )


def verify_checkpoint_strict_load(checkpoint_path, device="cpu"):
    """Load a checkpoint and strictly verify its model weights match config."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model_config = extract_model_config(checkpoint)

    state_dict = checkpoint.get("model_state_dict")
    if state_dict is None:
        raise ValueError(f"Checkpoint is missing model_state_dict: {path}")
    if not isinstance(state_dict, dict):
        raise TypeError(f"Checkpoint model_state_dict must be a dictionary: {path}")

    model = GPTModel(
        vocab_size=model_config["vocab_size"],
        max_seq_len=model_config["block_size"],
        embedding_dim=model_config["embedding_dim"],
        num_heads=model_config["num_heads"],
        num_layers=model_config["num_layers"],
        expansion_factor=model_config["expansion_factor"],
        dropout=model_config["dropout"],
        tie_weights=model_config["tie_weights"],
    ).to(device)

    model.load_state_dict(state_dict, strict=True)
    return model, checkpoint, model_config


def save_checkpoint(
    model,
    optimizer,
    step,
    history,
    path,
    config=None,
    scheduler=None,
):
    """
    Save model, optimizer, training progress and configuration.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "config": config,
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "rng_state": capture_rng_state(),
    }

    # Save to a temporary file first.
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    torch.save(checkpoint, temporary_path)

    # Replace the destination after saving succeeds.
    temporary_path.replace(path)

    print(f"Checkpoint saved: {path}")


def load_checkpoint(path, model, optimizer, device="cpu", scheduler=None):
    """
    Restore model and optimizer states from a checkpoint.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)

    model.load_state_dict(checkpoint["model_state_dict"])

    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    scheduler_state = checkpoint.get("scheduler_state_dict")
    scheduler_state_restored = scheduler_state is not None
    if scheduler_state_restored:
        if scheduler is None:
            raise ValueError(
                "Checkpoint contains scheduler state; provide a matching "
                "scheduler to resume."
            )
        scheduler.load_state_dict(scheduler_state)
    elif scheduler is not None:
        warnings.warn(
            "Checkpoint has no scheduler state; resume will use the "
            "scheduler's current state.",
            RuntimeWarning,
            stacklevel=2,
        )

    rng_state_restored = "rng_state" in checkpoint
    if rng_state_restored:
        restore_rng_state(checkpoint["rng_state"])
    else:
        warnings.warn(
            "Checkpoint has no RNG state; resume will use the caller's "
            "current random state.",
            RuntimeWarning,
            stacklevel=2,
        )

    print(f"Checkpoint loaded: {path}")
    print(f"Resuming from step: {checkpoint['step']}")

    return {
        "step": checkpoint["step"],
        "history": checkpoint["history"],
        "config": checkpoint["config"],
        "scheduler_state_restored": scheduler_state_restored,
        "rng_state_restored": rng_state_restored,
    }
