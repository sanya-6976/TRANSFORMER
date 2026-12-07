import math

import torch


@torch.no_grad()
def generate_greedy(
    model,
    input_ids,
    max_new_tokens,
    block_size
):
    """
    Generate tokens using greedy decoding.

    Args:
        model: Our GPT model.
        input_ids: Starting token IDs, shape (B, T).
        max_new_tokens: Number of tokens to generate.
        block_size: Maximum context length.

    Returns:
        Generated token IDs.
    """

    if input_ids.ndim != 2:
        raise ValueError(
            "input_ids must have shape (B, T)"
        )

    if max_new_tokens < 0:
        raise ValueError(
            "max_new_tokens cannot be negative"
        )

    if block_size <= 0:
        raise ValueError(
            "block_size must be positive"
        )

    if input_ids.shape[1] == 0:
        raise ValueError(
            "input_ids cannot be empty"
        )

    if input_ids.shape[1] > block_size:
        raise ValueError(
            "Initial sequence exceeds block_size"
        )

    was_training = model.training
    model.eval()

    try:
        for _ in range(max_new_tokens):

            # Keep only the latest context tokens.
            context = input_ids[:, -block_size:]

            # Get model predictions.
            logits = model(context)

            # Select the final position's logits.
            next_token_logits = logits[:, -1, :]

            # Select the highest-scoring token.
            next_token = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True
            )

            # Append the predicted token.
            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

    finally:
        model.train(was_training)

    return input_ids


def sample_temperature(logits, temperature=1.0):
    """
    Select a token using temperature sampling.

    Args:
        logits: Raw model logits, shape (B, V).
        temperature: Positive temperature value.

    Returns:
        Sampled token IDs, shape (B, 1).
    """

    if logits.ndim != 2:
        raise ValueError(
            "logits must have shape (B, V)"
        )

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "Temperature must be finite and greater than zero"
        )

    # Adjust logits using temperature.
    scaled_logits = logits / temperature

    # Convert adjusted logits into probabilities.
    probabilities = torch.softmax(
        scaled_logits,
        dim=-1
    )

    # Randomly sample one token.
    next_token = torch.multinomial(
        probabilities,
        num_samples=1
    )

    return next_token


def sample_top_k(
    logits,
    k=10,
    temperature=1.0
):
    """
    Sample a token from the top K candidates.

    Args:
        logits: Raw logits, shape (B, V).
        k: Number of highest-scoring tokens to retain.
        temperature: Positive sampling temperature.

    Returns:
        Sampled token IDs, shape (B, 1).
    """

    if logits.ndim != 2:
        raise ValueError(
            "logits must have shape (B, V)"
        )

    vocab_size = logits.shape[-1]

    if (
        not isinstance(k, int)
        or isinstance(k, bool)
        or not 1 <= k <= vocab_size
    ):
        raise ValueError(
            "k must be an integer between 1 and vocabulary size"
        )

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "Temperature must be finite and greater than zero"
        )

    # Apply temperature.
    scaled_logits = logits / temperature

    # Find the K highest-scoring logits.
    top_values, top_indices = torch.topk(
        scaled_logits,
        k=k,
        dim=-1
    )

    # Keep exactly the selected K indices, including when scores tie.
    filtered_logits = torch.full_like(
        scaled_logits,
        float("-inf")
    )
    filtered_logits.scatter_(
        dim=-1,
        index=top_indices,
        src=top_values
    )

    # Convert filtered logits into probabilities.
    probabilities = torch.softmax(
        filtered_logits,
        dim=-1
    )

    # Randomly select one remaining token.
    next_token = torch.multinomial(
        probabilities,
        num_samples=1
    )

    return next_token


def sample_top_p(
    logits,
    p=0.9,
    temperature=1.0
):
    """
    Sample a token using nucleus (Top-P) sampling.

    Args:
        logits: Raw logits, shape (B, V).
        p: Cumulative probability threshold.
        temperature: Positive sampling temperature.

    Returns:
        Sampled token IDs, shape (B, 1).
    """

    if logits.ndim != 2:
        raise ValueError(
            "logits must have shape (B, V)"
        )

    if not 0 < p <= 1:
        raise ValueError(
            "p must be greater than 0 and at most 1"
        )

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "Temperature must be finite and greater than zero"
        )

    # Apply temperature.
    scaled_logits = logits / temperature

    # Convert logits into probabilities.
    probabilities = torch.softmax(
        scaled_logits,
        dim=-1
    )

    # Sort probabilities from highest to lowest.
    sorted_probs, sorted_indices = torch.sort(
        probabilities,
        descending=True,
        dim=-1
    )

    # Calculate cumulative probabilities.
    cumulative_probs = torch.cumsum(
        sorted_probs,
        dim=-1
    )

    # Mark tokens whose preceding cumulative
    # probability has already reached the threshold.
    sorted_indices_to_remove = (
        cumulative_probs - sorted_probs
    ) >= p

    # Always retain the highest-probability token.
    sorted_indices_to_remove[:, 0] = False

    # Map sorted positions back to vocabulary indices.
    indices_to_remove = torch.zeros_like(
        sorted_indices_to_remove
    )

    indices_to_remove.scatter_(
        dim=-1,
        index=sorted_indices,
        src=sorted_indices_to_remove
    )

    # Remove tokens outside the nucleus.
    filtered_logits = scaled_logits.masked_fill(
        indices_to_remove,
        float("-inf")
    )

    # Calculate probabilities again.
    filtered_probs = torch.softmax(
        filtered_logits,
        dim=-1
    )

    # Sample one token.
    next_token = torch.multinomial(
        filtered_probs,
        num_samples=1
    )

    return next_token

def _sampling_probabilities(
    logits,
    temperature=1.0,
    top_k=None,
    top_p=1.0
):
    """Return the exact filtered distribution used by sample_next_token."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape (B, V)")

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "Temperature must be finite and greater than zero"
        )

    if not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1")

    vocab_size = logits.shape[-1]

    if top_k is not None and (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= vocab_size
    ):
        raise ValueError(
            "top_k must be an integer between 1 and vocabulary size"
        )

    if not torch.isfinite(logits).all():
        raise ValueError("logits must contain only finite values")

    filtered_logits = logits / temperature

    # Top-K filtering
    if top_k is not None and top_k < vocab_size:
        top_values, top_indices = torch.topk(
            filtered_logits,
            k=top_k,
            dim=-1
        )

        top_k_logits = torch.full_like(
            filtered_logits,
            float("-inf")
        )

        top_k_logits.scatter_(
            dim=-1,
            index=top_indices,
            src=top_values
        )

        filtered_logits = top_k_logits

    # Top-P filtering
    if top_p < 1.0:
        probabilities = torch.softmax(
            filtered_logits,
            dim=-1
        )

        sorted_probs, sorted_indices = torch.sort(
            probabilities,
            descending=True,
            dim=-1
        )

        cumulative_probs = torch.cumsum(
            sorted_probs,
            dim=-1
        )

        sorted_remove = (
            cumulative_probs - sorted_probs
        ) >= top_p

        sorted_remove[:, 0] = False

        remove_indices = torch.zeros_like(
            sorted_remove
        )

        remove_indices.scatter_(
            dim=-1,
            index=sorted_indices,
            src=sorted_remove
        )

        filtered_logits = filtered_logits.masked_fill(
            remove_indices,
            float("-inf")
        )

    probabilities = torch.softmax(
        filtered_logits,
        dim=-1
    )

    return probabilities


def sample_next_token(
    logits,
    temperature=1.0,
    top_k=None,
    top_p=1.0
):
    probabilities = _sampling_probabilities(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

    return torch.multinomial(
        probabilities,
        num_samples=1
    )


def get_whitespace_token_ids(tokenizer):
    """Return sorted token IDs whose vocabulary string is pure whitespace."""
    token_to_id = getattr(tokenizer, "token_to_id", None)
    if not isinstance(token_to_id, dict):
        raise TypeError("tokenizer must provide a token_to_id dictionary")
    return tuple(
        sorted(
            token_id
            for token, token_id in token_to_id.items()
            if isinstance(token, str) and token.isspace()
        )
    )


def _normalize_exempt_token_ids(exempt_token_ids, vocab_size=None):
    if exempt_token_ids is None:
        return ()
    if not isinstance(exempt_token_ids, (list, tuple, set)):
        raise TypeError(
            "exempt_token_ids must be a list, tuple, or set of integers"
        )
    normalized = []
    seen = set()
    items = (
        sorted(exempt_token_ids)
        if isinstance(exempt_token_ids, set)
        else exempt_token_ids
    )
    for token_id in items:
        if (
            not isinstance(token_id, int)
            or isinstance(token_id, bool)
            or token_id < 0
        ):
            raise ValueError(
                "exempt_token_ids must contain non-negative integers"
            )
        if vocab_size is not None and token_id >= vocab_size:
            raise ValueError(
                "An exempt token ID is outside the model vocabulary"
            )
        if token_id not in seen:
            seen.add(token_id)
            normalized.append(token_id)
    return tuple(normalized)


def _apply_repetition_and_frequency_penalties(
    logits,
    input_ids,
    repetition_penalty,
    frequency_penalty,
    exempt_token_ids=None,
):
    if repetition_penalty == 1.0 and frequency_penalty == 0.0:
        return logits

    vocab_size = logits.shape[-1]
    exempt_ids = _normalize_exempt_token_ids(
        exempt_token_ids,
        vocab_size=vocab_size,
    )

    token_counts = torch.stack([
        torch.bincount(tokens, minlength=vocab_size)
        for tokens in input_ids
    ]).to(dtype=logits.dtype)

    if exempt_ids:
        exempt_index = torch.tensor(
            exempt_ids,
            dtype=torch.long,
            device=token_counts.device,
        )
        token_counts[:, exempt_index] = 0

    adjusted_logits = logits.clone()

    if repetition_penalty != 1.0:
        seen_tokens = token_counts > 0
        repeated_logits = torch.where(
            adjusted_logits < 0,
            adjusted_logits * repetition_penalty,
            adjusted_logits / repetition_penalty,
        )
        adjusted_logits = torch.where(
            seen_tokens,
            repeated_logits,
            adjusted_logits,
        )

    if frequency_penalty != 0.0:
        adjusted_logits = (
            adjusted_logits - frequency_penalty * token_counts
        )

    return adjusted_logits


def _validate_stop_token_ids(stop_token_ids, pad_token_id):
    if stop_token_ids is None:
        if pad_token_id is not None:
            raise ValueError(
                "pad_token_id requires stop_token_ids"
            )
        return None

    if not isinstance(stop_token_ids, (list, tuple, set)):
        raise TypeError(
            "stop_token_ids must be a list, tuple, or set of integers"
        )

    if not stop_token_ids:
        raise ValueError("stop_token_ids cannot be empty")

    if isinstance(stop_token_ids, set):
        stop_token_ids = sorted(stop_token_ids)

    for token_id in stop_token_ids:
        if (
            not isinstance(token_id, int)
            or isinstance(token_id, bool)
            or token_id < 0
        ):
            raise ValueError(
                "stop_token_ids must contain non-negative integers"
            )

    normalized_stop_ids = tuple(dict.fromkeys(stop_token_ids))

    if pad_token_id is None:
        pad_token_id = normalized_stop_ids[0]
    elif (
        not isinstance(pad_token_id, int)
        or isinstance(pad_token_id, bool)
        or pad_token_id < 0
    ):
        raise ValueError(
            "pad_token_id must be a non-negative integer"
        )

    return normalized_stop_ids, pad_token_id


@torch.no_grad()
def generate(
    model,
    input_ids,
    max_new_tokens,
    block_size,
    strategy="greedy",
    temperature=1.0,
    top_k=None,
    top_p=0.9,
    repetition_penalty=1.0,
    frequency_penalty=0.0,
    stop_token_ids=None,
    pad_token_id=None,
    tokenizer=None,
    penalty_exempt_token_ids=None,
):
    """
    Generate tokens autoregressively using a GPT model.

    Repetition and frequency penalties use the full prompt and generated
    history. Optional stop tokens are included in the output; completed batch
    rows are padded while other rows continue. Without an explicit pad token,
    the first stop token is used for padding.
    """

    # Step 1: Validate input
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (B, T)")

    if input_ids.dtype != torch.long:
        raise TypeError("input_ids must have dtype torch.long")

    if input_ids.shape[1] == 0:
        raise ValueError("input_ids cannot be empty")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")

    if block_size <= 0:
        raise ValueError("block_size must be positive")

    if input_ids.shape[1] > block_size:
        raise ValueError("Initial sequence exceeds block_size")

    if (
        not math.isfinite(repetition_penalty)
        or repetition_penalty < 1.0
    ):
        raise ValueError(
            "repetition_penalty must be finite and at least 1"
        )

    if (
        not math.isfinite(frequency_penalty)
        or frequency_penalty < 0.0
    ):
        raise ValueError(
            "frequency_penalty must be finite and non-negative"
        )

    stop_controls = _validate_stop_token_ids(
        stop_token_ids,
        pad_token_id,
    )

    if penalty_exempt_token_ids is not None:
        effective_exempt_token_ids = _normalize_exempt_token_ids(
            penalty_exempt_token_ids
        )
    elif tokenizer is not None:
        effective_exempt_token_ids = get_whitespace_token_ids(tokenizer)
    else:
        effective_exempt_token_ids = None

    valid_strategies = {
        "greedy",
        "temperature",
        "top_k",
        "top_p",
        "combined"
    }

    if strategy not in valid_strategies:
        raise ValueError("Unknown generation strategy")

    if strategy != "greedy" and (
        not math.isfinite(temperature) or temperature <= 0
    ):
        raise ValueError(
            "Temperature must be finite and greater than zero"
        )

    if strategy in {"top_p", "combined"} and not 0 < top_p <= 1:
        raise ValueError("top_p must be between 0 and 1")

    # Step 2: Preserve the original prompt
    input_ids = input_ids.clone()

    # Step 3: Remember the original model mode
    was_training = model.training
    model.eval()

    try:
        finished = None
        stop_ids_tensor = None
        if stop_controls is not None:
            stop_ids, pad_token_id = stop_controls

        # Step 4: Generate tokens one by one
        for _ in range(max_new_tokens):

            # Keep only the latest context window
            context = input_ids[:, -block_size:]

            # GPT forward pass
            logits = model(context)

            # Validate model output
            if logits.ndim != 3:
                raise ValueError("Model must return logits of shape (B, T, V)")

            if logits.shape[0] != input_ids.shape[0]:
                raise ValueError("Model output batch size is incorrect")

            if logits.shape[1] != context.shape[1]:
                raise ValueError("Model output sequence length is incorrect")

            # Select logits from the final position
            next_token_logits = logits[:, -1, :]

            if not torch.isfinite(next_token_logits).all():
                raise ValueError("Model produced non-finite logits")

            if stop_controls is not None and stop_ids_tensor is None:
                vocab_size = next_token_logits.shape[-1]
                if any(token_id >= vocab_size for token_id in stop_ids):
                    raise ValueError(
                        "A stop token ID is outside the model vocabulary"
                    )
                if pad_token_id >= vocab_size:
                    raise ValueError(
                        "pad_token_id is outside the model vocabulary"
                    )
                stop_ids_tensor = torch.tensor(
                    stop_ids,
                    dtype=torch.long,
                    device=next_token_logits.device,
                )
                finished = torch.zeros(
                    (input_ids.shape[0], 1),
                    dtype=torch.bool,
                    device=input_ids.device,
                )

            next_token_logits = (
                _apply_repetition_and_frequency_penalties(
                    next_token_logits,
                    input_ids,
                    repetition_penalty,
                    frequency_penalty,
                    exempt_token_ids=effective_exempt_token_ids,
                )
            )
            if not torch.isfinite(next_token_logits).all():
                raise ValueError(
                    "Penalty transformations produced non-finite logits"
                )

            # Step 5: Select the next token
            if strategy == "greedy":

                next_token = torch.argmax(
                    next_token_logits,
                    dim=-1,
                    keepdim=True
                )

            elif strategy == "temperature":

                next_token = sample_next_token(
                    next_token_logits,
                    temperature=temperature
                )

            elif strategy == "top_k":

                if top_k is None:
                    raise ValueError("top_k is required for top_k strategy")

                next_token = sample_next_token(
                    next_token_logits,
                    temperature=temperature,
                    top_k=top_k
                )

            elif strategy == "top_p":

                next_token = sample_next_token(
                    next_token_logits,
                    temperature=temperature,
                    top_p=top_p
                )

            else:

                next_token = sample_next_token(
                    next_token_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p
                )

            if stop_controls is not None:
                newly_finished = torch.isin(
                    next_token,
                    stop_ids_tensor,
                )
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, pad_token_id),
                    next_token,
                )
                finished = finished | newly_finished

            # Step 6: Append the new token
            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

            if stop_controls is not None and finished.all():
                break

    finally:
        # Restore the original model mode
        model.train(was_training)

    return input_ids