import ctypes
import hashlib
import json
import statistics
import subprocess
import time
from ctypes import wintypes
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from tasks.data.batch_loader import get_batch
from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.generate_text import CHECKPOINT_PATH
from tasks.model.generation import generate
from tasks.model.gpt_model import GPTModel
from tasks.model.language_model_loss import LanguageModelLoss
from tasks.training.reproducibility import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenized" / "bpe_tokenizer.json"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "phase13_5" / "gpu_benchmark.json"

BATCH_SIZE = 2
BLOCK_SIZE = 64
LEARNING_RATE = 3e-4
MAX_GRAD_NORM = 1.0
TRAIN_WARMUP_UPDATES = 5
TRAIN_MEASURED_UPDATES = 20
INFERENCE_WARMUP_TRIALS = 3
INFERENCE_MEASURED_TRIALS = 15
INFERENCE_NEW_TOKENS = 40
SEED = 42


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_fingerprint(state_dict):
    digest = hashlib.sha256()
    for name, tensor in state_dict.items():
        digest.update(name.encode("utf-8"))
        digest.update(
            tensor.detach().cpu().contiguous().numpy().tobytes()
        )
    return digest.hexdigest()


def assert_model_device(model, expected_device):
    expected_device = torch.device(expected_device)
    mismatches = [
        (name, str(parameter.device))
        for name, parameter in model.named_parameters()
        if parameter.device != expected_device
    ]
    if mismatches:
        raise RuntimeError(
            f"Model parameters are not on {expected_device}: {mismatches}"
        )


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


def load_model_on_device(checkpoint, device):
    model = build_model(checkpoint["config"], device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    assert_model_device(model, device)
    return model


def process_working_set_bytes():
    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("Kernel32.dll", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("Psapi.dll", use_last_error=True)
    get_memory_info = psapi.GetProcessMemoryInfo
    get_memory_info.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    get_memory_info.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)

    if not get_memory_info(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "working_set_bytes": counters.WorkingSetSize,
        "peak_working_set_bytes": counters.PeakWorkingSetSize,
    }


def nvidia_driver_version():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    versions = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not versions:
        raise RuntimeError("nvidia-smi returned no NVIDIA driver version")
    return versions


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_generation(model, tokenizer, device, block_size):
    prompt_ids = tokenizer.encode("ROMEO:")
    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )
    if input_ids.device != device:
        raise RuntimeError("Generation input tensor is on the wrong device")

    def generate_once():
        output = generate(
            model=model,
            input_ids=input_ids,
            max_new_tokens=INFERENCE_NEW_TOKENS,
            block_size=block_size,
            strategy="greedy",
        )
        if output.device != device:
            raise RuntimeError("Generated token tensor is on the wrong device")

    model.eval()
    for _ in range(INFERENCE_WARMUP_TRIALS):
        generate_once()
    synchronize(device)

    durations = []
    for _ in range(INFERENCE_MEASURED_TRIALS):
        synchronize(device)
        started = time.perf_counter()
        generate_once()
        synchronize(device)
        durations.append(time.perf_counter() - started)

    median_latency = statistics.median(durations)
    return {
        "prompt": "ROMEO:",
        "prompt_token_count": len(prompt_ids),
        "new_tokens": INFERENCE_NEW_TOKENS,
        "warmup_trials": INFERENCE_WARMUP_TRIALS,
        "measured_trials": INFERENCE_MEASURED_TRIALS,
        "median_latency_seconds": median_latency,
        "p90_latency_seconds": float(
            np.percentile(durations, 90, method="higher")
        ),
        "median_tokens_per_second": INFERENCE_NEW_TOKENS / median_latency,
        "trial_latencies_seconds": durations,
    }


def _training_update(model, optimizer, loss_function, x, y):
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    if logits.device != x.device:
        raise RuntimeError("Training logits are on the wrong device")
    loss = loss_function(logits, y)
    if loss.device != x.device:
        raise RuntimeError("Training loss is on the wrong device")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        MAX_GRAD_NORM,
    )
    optimizer.step()
    return loss.item()


def benchmark_training(model, x, y, device):
    if x.device != device or y.device != device:
        raise RuntimeError("Training batch tensors are on the wrong device")
    assert_model_device(model, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loss_function = LanguageModelLoss()
    model.train()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(TRAIN_WARMUP_UPDATES):
        _training_update(model, optimizer, loss_function, x, y)
    synchronize(device)

    durations = []
    losses = []
    for _ in range(TRAIN_MEASURED_UPDATES):
        synchronize(device)
        started = time.perf_counter()
        loss = _training_update(model, optimizer, loss_function, x, y)
        synchronize(device)
        durations.append(time.perf_counter() - started)
        losses.append(loss)

    result = {
        "batch_size": BATCH_SIZE,
        "block_size": BLOCK_SIZE,
        "warmup_updates": TRAIN_WARMUP_UPDATES,
        "measured_updates": TRAIN_MEASURED_UPDATES,
        "mean_update_seconds": statistics.mean(durations),
        "median_update_seconds": statistics.median(durations),
        "p90_update_seconds": float(
            np.percentile(durations, 90, method="higher")
        ),
        "updates_per_second": 1 / statistics.mean(durations),
        "mean_measured_loss": statistics.mean(losses),
        "update_durations_seconds": durations,
    }
    if device.type == "cuda":
        result.update(
            {
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "allocated_after_benchmark_bytes": (
                    torch.cuda.memory_allocated(device)
                ),
                "reserved_after_benchmark_bytes": (
                    torch.cuda.memory_reserved(device)
                ),
            }
        )
    return result


def _assert_close_device_logits(cpu_model, gpu_model, x):
    cpu_model.eval()
    gpu_model.eval()
    with torch.inference_mode():
        cpu_logits = cpu_model(x)
        gpu_logits = gpu_model(x.to("cuda")).cpu()
    maximum_absolute_error = (cpu_logits - gpu_logits).abs().max().item()
    close = torch.allclose(
        cpu_logits,
        gpu_logits,
        rtol=1e-4,
        atol=1e-5,
    )
    if not close:
        raise RuntimeError(
            "CPU and GPU checkpoint logits exceed tolerance: "
            f"max_abs_error={maximum_absolute_error}"
        )
    return {
        "allclose": close,
        "rtol": 1e-4,
        "atol": 1e-5,
        "maximum_absolute_error": maximum_absolute_error,
    }


def run_benchmark():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite GPU benchmark report: {OUTPUT_PATH}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment"
        )
    if torch.version.cuda is None:
        raise RuntimeError("This PyTorch build has no CUDA runtime")

    seed_metadata = seed_everything(SEED, deterministic=True)
    torch.set_num_threads(10)
    cuda_device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(cuda_device)
    if properties.total_memory < 2 * 1024**3:
        raise RuntimeError(
            "GPU has less than 2 GiB; refusing to run training benchmark"
        )

    checkpoint_hash_before = sha256_file(CHECKPOINT_PATH)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint["config"]
    checkpoint_step = checkpoint["step"]
    block_size = config["block_size"]
    if config["vocab_size"] <= 0 or block_size <= 0:
        raise ValueError("Checkpoint model configuration is invalid")

    cpu_inference_model = load_model_on_device(
        checkpoint,
        torch.device("cpu"),
    )
    gpu_inference_model = load_model_on_device(
        checkpoint,
        cuda_device,
    )
    checkpoint_state_hash = state_fingerprint(
        checkpoint["model_state_dict"]
    )
    cpu_inference_state_hash = state_fingerprint(
        cpu_inference_model.state_dict()
    )
    gpu_inference_state_hash = state_fingerprint(
        gpu_inference_model.state_dict()
    )
    del checkpoint

    _, validation_data, tokenizer = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=PROJECT_ROOT / "data" / "processed" / "validation.txt",
        tokenizer_path=TOKENIZER_PATH,
    )
    if tokenizer.vocab_size != config["vocab_size"]:
        raise ValueError("Tokenizer vocabulary does not match checkpoint")

    sample_ids = validation_data[:block_size].unsqueeze(0)
    sample_device_check = {
        "cpu_model_parameter_device": str(
            next(cpu_inference_model.parameters()).device
        ),
        "gpu_model_parameter_device": str(
            next(gpu_inference_model.parameters()).device
        ),
        "cpu_input_device": str(sample_ids.device),
        "gpu_input_device": str(sample_ids.to(cuda_device).device),
    }
    logit_comparison = _assert_close_device_logits(
        cpu_inference_model,
        gpu_inference_model,
        sample_ids,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(cuda_device)
    cpu_inference = benchmark_generation(
        cpu_inference_model,
        tokenizer,
        torch.device("cpu"),
        block_size,
    )
    cpu_process_memory = process_working_set_bytes()
    gpu_inference = benchmark_generation(
        gpu_inference_model,
        tokenizer,
        cuda_device,
        block_size,
    )
    gpu_inference.update(
        {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(
                cuda_device
            ),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(
                cuda_device
            ),
            "allocated_after_benchmark_bytes": torch.cuda.memory_allocated(
                cuda_device
            ),
            "reserved_after_benchmark_bytes": torch.cuda.memory_reserved(
                cuda_device
            ),
        }
    )
    if state_fingerprint(cpu_inference_model.state_dict()) != (
        cpu_inference_state_hash
    ):
        raise RuntimeError("CPU inference modified model parameters")
    if state_fingerprint(gpu_inference_model.state_dict()) != (
        gpu_inference_state_hash
    ):
        raise RuntimeError("GPU inference modified model parameters")

    del cpu_inference_model, gpu_inference_model
    torch.cuda.empty_cache()

    train_data, _, _ = prepare_bpe_data(
        train_path=TRAIN_PATH,
        val_path=PROJECT_ROOT / "data" / "processed" / "validation.txt",
        tokenizer_path=TOKENIZER_PATH,
    )
    torch.manual_seed(SEED)
    x, y = get_batch(
        data=train_data,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        device="cpu",
    )
    torch.manual_seed(SEED + 1)
    template = build_model(config, torch.device("cpu"))
    initial_state = {
        key: value.detach().clone()
        for key, value in template.state_dict().items()
    }
    initial_training_state_hash = state_fingerprint(initial_state)
    del template

    cpu_training_model = build_model(config, torch.device("cpu"))
    cpu_training_model.load_state_dict(initial_state)
    gpu_training_model = build_model(config, cuda_device)
    gpu_training_model.load_state_dict(initial_state)
    del initial_state

    cpu_training = benchmark_training(
        cpu_training_model,
        x,
        y,
        torch.device("cpu"),
    )
    cpu_training_process_memory = process_working_set_bytes()

    gpu_x, gpu_y = x.to(cuda_device), y.to(cuda_device)
    gpu_training = benchmark_training(
        gpu_training_model,
        gpu_x,
        gpu_y,
        cuda_device,
    )
    gpu_training_process_memory = process_working_set_bytes()

    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python_version": seed_metadata["python_version"],
            "pytorch_version": str(torch.__version__),
            "pytorch_cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "deterministic_algorithms": (
                torch.are_deterministic_algorithms_enabled()
            ),
            "cpu_threads": torch.get_num_threads(),
            "gpu_name": properties.name,
            "gpu_compute_capability": (
                f"{properties.major}.{properties.minor}"
            ),
            "gpu_total_memory_bytes": properties.total_memory,
            "nvidia_driver_versions": nvidia_driver_version(),
        },
        "checkpoint": {
            "path": str(CHECKPOINT_PATH),
            "sha256_before": checkpoint_hash_before,
            "sha256_after": sha256_file(CHECKPOINT_PATH),
            "step": checkpoint_step,
            "model_state_sha256": checkpoint_state_hash,
            "weights_only_safe_load": True,
            "checkpoint_file_modified": (
                checkpoint_hash_before != sha256_file(CHECKPOINT_PATH)
            ),
            "cpu_model_state_unchanged": True,
            "gpu_model_state_unchanged": True,
        },
        "model": {
            "vocab_size": config["vocab_size"],
            "block_size": block_size,
            "embedding_dim": config["embedding_dim"],
            "num_heads": config["num_heads"],
            "num_layers": config["num_layers"],
            "parameter_count": sum(
                parameter.numel()
                for parameter in cpu_training_model.parameters()
            ),
            "initial_training_state_sha256": initial_training_state_hash,
            "device_placement": sample_device_check,
            "cpu_gpu_logits": logit_comparison,
        },
        "inference_benchmark": {
            "method": (
                "Greedy generate(), prompt ROMEO:, 40 new tokens, "
                "3 warmups and 15 synchronized timed trials."
            ),
            "cpu": cpu_inference,
            "gpu": gpu_inference,
            "gpu_speedup_vs_cpu": (
                cpu_inference["median_latency_seconds"]
                / gpu_inference["median_latency_seconds"]
            ),
        },
        "training_benchmark": {
            "method": (
                "Same initialized model state and fixed batch, AdamW "
                "learning rate 3e-4, gradient clipping 1.0, 5 warmup "
                "updates and 20 synchronized measured updates."
            ),
            "cpu": cpu_training,
            "gpu": gpu_training,
            "gpu_speedup_vs_cpu": (
                cpu_training["mean_update_seconds"]
                / gpu_training["mean_update_seconds"]
            ),
        },
        "process_memory": {
            "working_set_after_cpu_inference": cpu_process_memory,
            "working_set_after_cpu_training": cpu_training_process_memory,
            "working_set_after_gpu_training": gpu_training_process_memory,
            "note": (
                "These are whole-process Windows working-set samples, not "
                "device-specific RAM. GPU allocations are separately "
                "measured by PyTorch in the per-device benchmark records."
            ),
        },
        "limitations": [
            "CUDA build is PyTorch 2.14.1 on Python 3.13, while the project CPU environment uses PyTorch 2.15.0 on Python 3.15.",
            "CPU/GPU speed comparisons within this report use the same PyTorch build, model, input, and settings.",
            "The 6 GiB laptop GPU and short fixed-batch benchmark do not predict large-scale training throughput.",
            "No checkpoint was written or modified by this benchmark.",
        ],
    }
    if report["checkpoint"]["checkpoint_file_modified"]:
        raise RuntimeError("Benchmark unexpectedly modified the checkpoint")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"GPU: {properties.name} ({properties.total_memory / 1024**3:.2f} GiB)")
    print(
        "Inference median seconds, CPU/GPU: "
        f"{cpu_inference['median_latency_seconds']:.4f} / "
        f"{gpu_inference['median_latency_seconds']:.4f}"
    )
    print(
        "Training mean seconds/update, CPU/GPU: "
        f"{cpu_training['mean_update_seconds']:.4f} / "
        f"{gpu_training['mean_update_seconds']:.4f}"
    )
    print(
        "GPU peak training memory allocated/reserved: "
        f"{gpu_training['peak_allocated_bytes'] / 1024**2:.1f} / "
        f"{gpu_training['peak_reserved_bytes'] / 1024**2:.1f} MiB"
    )
    print(f"Report: {OUTPUT_PATH}")
    return report


def main():
    run_benchmark()


if __name__ == "__main__":
    main()
