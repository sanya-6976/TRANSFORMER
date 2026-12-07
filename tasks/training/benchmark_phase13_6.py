from __future__ import annotations

import json
import platform
import statistics
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from tasks.data.batch_loader import get_batch
from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.generate_text import CHECKPOINT_PATH
from tasks.model.generation import generate
from tasks.model.gpt_model import GPTModel
from tasks.model.language_model_loss import LanguageModelLoss
from tasks.training.benchmark_gpu import sha256_file
from tasks.training.reproducibility import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "phase13_6" / "performance_report.json"

SEED = 42
BATCH_SIZE = 2
BLOCK_SIZE = 64
INFERENCE_NEW_TOKENS = 40
INFERENCE_WARMUPS = 3
INFERENCE_TRIALS = 15
TRAIN_WARMUPS = 5
TRAIN_TRIALS = 20


def build_model(config, device):
    return GPTModel(
        vocab_size=config["vocab_size"],
        max_seq_len=config["block_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        expansion_factor=config["expansion_factor"],
        dropout=config["dropout"],
        tie_weights=config["tie_weights"],
    ).to(device)


def _sdpa_forward(self, x, need_weights=False):
    batch_size, sequence_length, _ = x.shape
    qkv = self.qkv_projection(x)
    query, key, value = qkv.chunk(3, dim=-1)

    query = query.reshape(
        batch_size, sequence_length, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key = key.reshape(
        batch_size, sequence_length, self.num_heads, self.head_dim
    ).transpose(1, 2)
    value = value.reshape(
        batch_size, sequence_length, self.num_heads, self.head_dim
    ).transpose(1, 2)

    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        dropout_p=(
            self.attention_dropout.p if self.training else 0.0
        ),
        is_causal=True,
    )
    output = output.transpose(1, 2).contiguous().reshape(
        batch_size, sequence_length, self.embedding_dim
    )
    return self.output_projection(output), None


def _manual_forward(self, x, need_weights=True):
    return self._phase13_6_manual_forward(x, need_weights=True)


def _cached_position_forward(self, sequence_length):
    if sequence_length > self.position_ids.shape[0]:
        raise ValueError("Sequence length exceeds positional embedding capacity")
    return self.embedding(self.position_ids[:sequence_length])


def configure_model(model, *, use_sdpa=False, cache_positions=False):
    if use_sdpa:
        for module in model.modules():
            if hasattr(module, "qkv_projection") and hasattr(
                module, "attention_dropout"
            ):
                module.forward = MethodType(_sdpa_forward, module)
    else:
        for module in model.modules():
            if hasattr(module, "qkv_projection") and hasattr(
                module, "attention_dropout"
            ):
                module._phase13_6_manual_forward = module.forward
                module.forward = MethodType(_manual_forward, module)

    if cache_positions:
        for module in model.modules():
            if (
                hasattr(module, "embedding")
                and module.__class__.__name__ == "PositionalEmbedding"
            ):
                module.register_buffer(
                    "position_ids",
                    torch.arange(
                        module.embedding.num_embeddings,
                        device=module.embedding.weight.device,
                    ),
                    persistent=False,
                )
                module.forward = MethodType(
                    _cached_position_forward,
                    module,
                )
    return model


def _amp_context(device, dtype):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _profile_summary(profiler, limit=12):
    events = profiler.key_averages()

    def device_time(event):
        return getattr(
            event,
            "self_device_time_total",
            getattr(event, "self_cuda_time_total", 0.0),
        )

    def top_events(attribute):
        ranked = sorted(
            events,
            key=lambda event: getattr(event, attribute, 0.0),
            reverse=True,
        )
        return [
            {
                "operator": event.key,
                "self_time_us": float(getattr(event, attribute, 0.0)),
                "calls": event.count,
            }
            for event in ranked[:limit]
            if getattr(event, attribute, 0.0) > 0
        ]

    return {
        "top_cpu_self_time": top_events("self_cpu_time_total"),
        "top_device_self_time": sorted(
            [
                {
                    "operator": event.key,
                    "self_time_us": float(device_time(event)),
                    "calls": event.count,
                }
                for event in events
                if device_time(event) > 0
            ],
            key=lambda event: event["self_time_us"],
            reverse=True,
        )[:limit],
    }


def profile_scenario(name, model, device, operation):
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
    ) as profiler:
        operation()
        _synchronize(device)

    return {
        "device": str(device),
        "profiled_operation": name,
        **_profile_summary(profiler),
    }


def _train_update(
    model,
    optimizer,
    loss_function,
    x,
    y,
    device,
    dtype=None,
    scaler=None,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _amp_context(device, dtype):
        logits = model(x)
        loss = loss_function(logits, y)

    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss in performance run")

    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    return float(loss.detach())


def _batch_vectorized(data, batch_size, block_size, device):
    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    offsets = torch.arange(block_size + 1)
    windows = data[starts[:, None] + offsets]
    return windows[:, :-1].to(device), windows[:, 1:].to(device)


def _batch_resident(data, batch_size, block_size):
    device = data.device
    starts = torch.randint(
        0,
        len(data) - block_size,
        (batch_size,),
        device=device,
    )
    offsets = torch.arange(block_size + 1, device=device)
    windows = data[starts[:, None] + offsets]
    return windows[:, :-1], windows[:, 1:]


def _validate_batch(batch):
    x, y = batch
    if x.shape != (BATCH_SIZE, BLOCK_SIZE) or y.shape != x.shape:
        raise RuntimeError("Batch sampler returned an unexpected shape")
    if not torch.equal(y[:, :-1], x[:, 1:]):
        raise RuntimeError("Batch sampler broke next-token alignment")


def benchmark_batch_sources(train_data, device):
    resident_setup_seconds = None
    resident_data = None
    if device.type == "cuda":
        _synchronize(device)
        started = time.perf_counter()
        resident_data = train_data.to(device)
        _synchronize(device)
        resident_setup_seconds = time.perf_counter() - started

    sources = {
        "current_cpu_sampling_then_transfer": lambda: get_batch(
            train_data,
            BATCH_SIZE,
            BLOCK_SIZE,
            device,
        ),
        "vectorized_cpu_sampling_then_transfer": lambda: _batch_vectorized(
            train_data,
            BATCH_SIZE,
            BLOCK_SIZE,
            device,
        ),
    }
    if resident_data is not None:
        sources["resident_gpu_sampling"] = lambda: _batch_resident(
            resident_data,
            BATCH_SIZE,
            BLOCK_SIZE,
        )

    results = {}
    repeats = 5
    batches_per_repeat = 100
    for name, make_batch in sources.items():
        for _ in range(10):
            _validate_batch(make_batch())
        _synchronize(device)
        seconds_per_batch = []
        for _ in range(repeats):
            _synchronize(device)
            started = time.perf_counter()
            for _ in range(batches_per_repeat):
                batch = make_batch()
            _synchronize(device)
            seconds_per_batch.append(
                (time.perf_counter() - started) / batches_per_repeat
            )
            _validate_batch(batch)
        results[name] = {
            "median_seconds_per_batch": statistics.median(seconds_per_batch),
            "batches_per_second": 1 / statistics.median(seconds_per_batch),
            "repeat_seconds_per_batch": seconds_per_batch,
        }

    return {
        "device": str(device),
        "batch_size": BATCH_SIZE,
        "block_size": BLOCK_SIZE,
        "resident_dataset_copy_seconds": resident_setup_seconds,
        "resident_dataset_bytes": (
            resident_data.numel() * resident_data.element_size()
            if resident_data is not None
            else None
        ),
        "methods": results,
    }


def _measure_generation(model, tokenizer, device, dtype):
    prompt_ids = tokenizer.encode("ROMEO:")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def run():
        with _amp_context(device, dtype):
            return generate(
                model,
                input_ids.clone(),
                max_new_tokens=INFERENCE_NEW_TOKENS,
                block_size=BLOCK_SIZE,
                strategy="greedy",
            )

    model.eval()
    for _ in range(INFERENCE_WARMUPS):
        run()
    _synchronize(device)

    durations = []
    for _ in range(INFERENCE_TRIALS):
        _synchronize(device)
        started = time.perf_counter()
        output = run()
        _synchronize(device)
        durations.append(time.perf_counter() - started)
        if output.shape[1] != len(prompt_ids) + INFERENCE_NEW_TOKENS:
            raise RuntimeError("Generation returned an unexpected token count")

    median = statistics.median(durations)
    return {
        "median_seconds": median,
        "p90_seconds": float(np.percentile(durations, 90, method="higher")),
        "tokens_per_second": INFERENCE_NEW_TOKENS / median,
        "trial_seconds": durations,
        "new_tokens": INFERENCE_NEW_TOKENS,
        "warmups": INFERENCE_WARMUPS,
        "trials": INFERENCE_TRIALS,
        "peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None
        ),
        "peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else None
        ),
    }


def _evaluate_logits(model, reference_logits, x, y, device, dtype):
    model.eval()
    with torch.inference_mode(), _amp_context(device, dtype):
        logits = model(x)
        loss = LanguageModelLoss()(logits, y)
    logits = logits.float()
    reference = reference_logits.float()
    return {
        "finite": bool(torch.isfinite(logits).all().item()),
        "maximum_absolute_logit_difference": float(
            (logits - reference).abs().max().item()
        ),
        "top1_agreement": float(
            (logits.argmax(dim=-1) == reference.argmax(dim=-1))
            .float()
            .mean()
            .item()
        ),
        "validation_batch_loss": float(loss.float().item()),
    }


def benchmark_inference_variants(
    checkpoint,
    tokenizer,
    validation_data,
    device,
):
    config = checkpoint["config"]
    x = validation_data[:BLOCK_SIZE].unsqueeze(0).to(device)
    y = validation_data[1 : BLOCK_SIZE + 1].unsqueeze(0).to(device)
    reference_model = configure_model(
        build_model(config, device),
        use_sdpa=False,
        cache_positions=False,
    )
    reference_model.load_state_dict(checkpoint["model_state_dict"])
    reference_model.eval()
    with torch.inference_mode():
        reference_logits = reference_model(x)

    variants = [
        ("fp32_manual", False, False, None),
        ("fp32_sdpa", True, False, None),
        ("fp32_cached_positions", False, True, None),
        ("fp32_sdpa_cached_positions", True, True, None),
    ]
    if device.type == "cuda":
        variants.extend(
            [
                ("bf16_manual", False, False, torch.bfloat16),
                ("bf16_sdpa", True, False, torch.bfloat16),
                ("fp16_manual", False, False, torch.float16),
                ("fp16_sdpa", True, False, torch.float16),
                ("bf16_sdpa_cached_positions", True, True, torch.bfloat16),
            ]
        )

    results = {}
    for name, use_sdpa, cache_positions, dtype in variants:
        model = configure_model(
            build_model(config, device),
            use_sdpa=use_sdpa,
            cache_positions=cache_positions,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        with torch.inference_mode():
            correctness = _evaluate_logits(
                model,
                reference_logits,
                x,
                y,
                device,
                dtype,
            )
        if not correctness["finite"]:
            raise FloatingPointError(
                f"Non-finite logits from inference variant {name}"
            )
        results[name] = {
            "sdpa": use_sdpa,
            "cached_positions": cache_positions,
            "autocast_dtype": str(dtype) if dtype is not None else None,
            "correctness": correctness,
            "generation": _measure_generation(
                model,
                tokenizer,
                device,
                dtype,
            ),
        }
        del model

    return results


def _make_batch_provider(source, train_data, resident_data, device):
    if source == "current_cpu_sampling_then_transfer":
        return partial(
            get_batch,
            train_data,
            BATCH_SIZE,
            BLOCK_SIZE,
            device,
        )
    if source == "resident_gpu_sampling" and resident_data is not None:
        return partial(_batch_resident, resident_data, BATCH_SIZE, BLOCK_SIZE)
    if source == "vectorized_cpu_sampling_then_transfer":
        return partial(
            _batch_vectorized,
            train_data,
            BATCH_SIZE,
            BLOCK_SIZE,
            device,
        )
    raise ValueError(f"Unsupported training batch source: {source}")


def benchmark_training_variant(
    checkpoint,
    train_data,
    device,
    *,
    use_sdpa,
    cache_positions,
    dtype,
    batch_source,
    resident_data=None,
):
    model = configure_model(
        build_model(checkpoint["config"], device),
        use_sdpa=use_sdpa,
        cache_positions=cache_positions,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_function = LanguageModelLoss()
    scaler = (
        torch.amp.GradScaler("cuda")
        if dtype == torch.float16 and device.type == "cuda"
        else None
    )
    make_batch = _make_batch_provider(
        batch_source,
        train_data,
        resident_data,
        device,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(TRAIN_WARMUPS):
        x, y = make_batch()
        _train_update(
            model, optimizer, loss_function, x, y, device, dtype, scaler
        )
    _synchronize(device)

    durations = []
    losses = []
    for _ in range(TRAIN_TRIALS):
        _synchronize(device)
        started = time.perf_counter()
        x, y = make_batch()
        loss = _train_update(
            model, optimizer, loss_function, x, y, device, dtype, scaler
        )
        _synchronize(device)
        durations.append(time.perf_counter() - started)
        losses.append(loss)

    mean_seconds = statistics.mean(durations)
    result = {
        "batch_source": batch_source,
        "timing_includes_batch_sampling_and_transfer": True,
        "sdpa": use_sdpa,
        "cached_positions": cache_positions,
        "autocast_dtype": str(dtype) if dtype is not None else None,
        "warmup_updates": TRAIN_WARMUPS,
        "measured_updates": TRAIN_TRIALS,
        "mean_seconds_per_update": mean_seconds,
        "median_seconds_per_update": statistics.median(durations),
        "p90_seconds_per_update": float(
            np.percentile(durations, 90, method="higher")
        ),
        "updates_per_second": 1 / mean_seconds,
        "mean_measured_loss": statistics.mean(losses),
        "peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None
        ),
        "peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else None
        ),
    }
    return result


def profile_baseline(checkpoint, train_data, tokenizer):
    profiles = {}
    for device in (torch.device("cuda:0"), torch.device("cpu")):
        model = configure_model(
            build_model(checkpoint["config"], device),
            use_sdpa=False,
            cache_positions=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        x = train_data[:BLOCK_SIZE].unsqueeze(0).to(device)
        y = train_data[1 : BLOCK_SIZE + 1].unsqueeze(0).to(device)

        def inference_operation(model=model, device=device):
            generate(
                model,
                torch.tensor(
                    [tokenizer.encode("ROMEO:")],
                    dtype=torch.long,
                    device=device,
                ),
                max_new_tokens=5,
                block_size=BLOCK_SIZE,
                strategy="greedy",
            )

        inference_operation()
        _synchronize(device)
        inference = profile_scenario(
            "greedy generation, five new tokens",
            model,
            device,
            inference_operation,
        )

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        loss_function = LanguageModelLoss()
        update = partial(
            _train_update,
            model,
            optimizer,
            loss_function,
            x,
            y,
            device,
        )
        update()
        _synchronize(device)
        training = profile_scenario(
            "one forward/backward/optimizer update",
            model,
            device,
            update,
        )
        profiles[str(device)] = {
            "inference": inference,
            "training": training,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return profiles


def run_benchmark():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite Phase 13.6 report: {OUTPUT_PATH}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Phase 13.6 GPU comparisons")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support BF16 autocast")

    seed_everything(SEED, deterministic=False)
    torch.set_num_threads(10)
    device = torch.device("cuda:0")
    checkpoint_hash_before = sha256_file(CHECKPOINT_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    train_data, validation_data, tokenizer = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=VALIDATION_PATH,
        tokenizer_path=TOKENIZER_PATH,
    )
    if tokenizer.vocab_size != checkpoint["config"]["vocab_size"]:
        raise ValueError("Tokenizer vocabulary does not match checkpoint")

    profile_results = profile_baseline(checkpoint, train_data, tokenizer)
    batch_results = {
        "cpu": benchmark_batch_sources(train_data, torch.device("cpu")),
        "cuda": benchmark_batch_sources(train_data, device),
    }
    inference_results = {
        "cpu": benchmark_inference_variants(
            checkpoint,
            tokenizer,
            validation_data,
            torch.device("cpu"),
        ),
        "cuda": benchmark_inference_variants(
            checkpoint,
            tokenizer,
            validation_data,
            device,
        ),
    }

    training_results = {
        "cpu": {
            "fp32_manual": benchmark_training_variant(
                checkpoint,
                train_data,
                torch.device("cpu"),
                use_sdpa=False,
                cache_positions=False,
                dtype=None,
                batch_source="current_cpu_sampling_then_transfer",
            ),
            "fp32_sdpa": benchmark_training_variant(
                checkpoint,
                train_data,
                torch.device("cpu"),
                use_sdpa=True,
                cache_positions=False,
                dtype=None,
                batch_source="current_cpu_sampling_then_transfer",
            ),
        },
        "cuda": {},
    }
    resident_data = train_data.to(device)
    gpu_training_variants = [
        (
            "fp32_manual_host_batches",
            False,
            False,
            None,
            "current_cpu_sampling_then_transfer",
        ),
        (
            "fp32_sdpa_host_batches",
            True,
            False,
            None,
            "current_cpu_sampling_then_transfer",
        ),
        (
            "fp32_sdpa_vectorized_host_batches",
            True,
            False,
            None,
            "vectorized_cpu_sampling_then_transfer",
        ),
        (
            "bf16_manual_host_batches",
            False,
            False,
            torch.bfloat16,
            "current_cpu_sampling_then_transfer",
        ),
        (
            "bf16_sdpa_host_batches",
            True,
            False,
            torch.bfloat16,
            "current_cpu_sampling_then_transfer",
        ),
        (
            "fp16_sdpa_host_batches",
            True,
            False,
            torch.float16,
            "current_cpu_sampling_then_transfer",
        ),
        (
            "bf16_sdpa_cached_positions_host_batches",
            True,
            True,
            torch.bfloat16,
            "current_cpu_sampling_then_transfer",
        ),
        (
            "fp32_manual_resident_batches",
            False,
            False,
            None,
            "resident_gpu_sampling",
        ),
        (
            "fp32_sdpa_resident_batches",
            True,
            False,
            None,
            "resident_gpu_sampling",
        ),
        (
            "bf16_sdpa_resident_batches",
            True,
            False,
            torch.bfloat16,
            "resident_gpu_sampling",
        ),
    ]
    for name, use_sdpa, cache_positions, dtype, batch_source in (
        gpu_training_variants
    ):
        training_results["cuda"][name] = benchmark_training_variant(
            checkpoint,
            train_data,
            device,
            use_sdpa=use_sdpa,
            cache_positions=cache_positions,
            dtype=dtype,
            batch_source=batch_source,
            resident_data=resident_data,
        )

    checkpoint_hash_after = sha256_file(CHECKPOINT_PATH)
    if checkpoint_hash_before != checkpoint_hash_after:
        raise RuntimeError("Performance benchmark modified the checkpoint")

    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "pytorch_version": str(torch.__version__),
            "cuda_runtime": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_compute_capability": torch.cuda.get_device_capability(device),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(
                device
            ).total_memory,
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "deterministic_algorithms": (
                torch.are_deterministic_algorithms_enabled()
            ),
            "cpu_threads": torch.get_num_threads(),
        },
        "inputs": {
            "checkpoint_path": str(CHECKPOINT_PATH),
            "checkpoint_sha256_before": checkpoint_hash_before,
            "checkpoint_sha256_after": checkpoint_hash_after,
            "checkpoint_step": checkpoint["step"],
            "tokenizer_sha256": sha256_file(TOKENIZER_PATH),
            "training_data_sha256": sha256_file(TRAIN_PATH),
            "validation_data_sha256": sha256_file(VALIDATION_PATH),
            "model_config": checkpoint["config"],
            "batch_size": BATCH_SIZE,
            "block_size": BLOCK_SIZE,
            "seed": SEED,
        },
        "profiling": profile_results,
        "data_batching": batch_results,
        "inference_variants": inference_results,
        "training_variants": training_results,
        "limitations": [
            "Timing variants are short local benchmarks, not long-run training claims.",
            "Autocast is CUDA-only; mixed-precision candidates are compared on the RTX 4050.",
            "SDPA and cached positions are patched in-memory for evaluation; no model source behavior is changed by this runner.",
            "The GPU environment uses Python 3.13 and PyTorch 2.14.1+cu130, unlike the CPU-only project environment.",
            "Training candidates update throwaway in-memory model copies; no model state is saved.",
        ],
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"GPU: {report['environment']['gpu_name']}")
    print(f"Report: {OUTPUT_PATH}")
    for name, result in inference_results["cuda"].items():
        generation = result["generation"]
        print(
            f"Inference {name}: {generation['median_seconds']:.4f}s "
            f"({generation['tokens_per_second']:.1f} tok/s)"
        )
    for name, result in training_results["cuda"].items():
        print(
            f"Training {name}: "
            f"{result['mean_seconds_per_update'] * 1000:.2f} ms/update"
        )
    return report


if __name__ == "__main__":
    run_benchmark()
