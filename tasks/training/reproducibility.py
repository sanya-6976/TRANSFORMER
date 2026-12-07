import os
import platform
import random
import warnings

import numpy as np
import torch


def seed_everything(seed, deterministic=True):
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be between 0 and 2**32 - 1")
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a bool")

    if deterministic:
        valid_cublas_configs = {":4096:8", ":16:8"}
        existing_cublas_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if (
            torch.cuda.is_initialized()
            and existing_cublas_config not in valid_cublas_configs
        ):
            raise RuntimeError(
                "seed_everything must run before CUDA initialization when "
                "CUBLAS_WORKSPACE_CONFIG is not already configured"
            )
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in valid_cublas_configs:
            raise ValueError(
                "Deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG "
                "to be ':4096:8' or ':16:8'"
            )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)

    return collect_environment_metadata(seed, deterministic)


def collect_environment_metadata(seed, deterministic):
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        cuda_devices = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
    else:
        cuda_devices = []

    return {
        "seed": seed,
        "seeded_rngs": [
            "python.random",
            "numpy.random",
            "torch.cpu",
            "torch.cuda (when available)",
        ],
        "deterministic": deterministic,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "pytorch_version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cuda_devices": cuda_devices,
        "cpu_threads": torch.get_num_threads(),
        "deterministic_algorithms": (torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def capture_rng_state():
    numpy_state = np.random.get_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []

    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": cuda_states,
    }


def restore_rng_state(state):
    required_keys = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if not isinstance(state, dict) or not required_keys.issubset(state):
        raise ValueError("Checkpoint RNG state is incomplete")

    random.setstate(state["python"])

    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["algorithm"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            numpy_state["position"],
            numpy_state["has_gaussian"],
            numpy_state["cached_gaussian"],
        )
    )

    torch.set_rng_state(state["torch_cpu"].cpu())

    saved_cuda_states = state["torch_cuda"]
    if saved_cuda_states and torch.cuda.is_available():
        available_devices = torch.cuda.device_count()
        if len(saved_cuda_states) != available_devices:
            warnings.warn(
                "Checkpoint CUDA RNG state count differs from the current "
                "device count; restoring only matching devices.",
                RuntimeWarning,
                stacklevel=2,
            )
        for device_index, cuda_state in enumerate(
            saved_cuda_states[:available_devices]
        ):
            torch.cuda.set_rng_state(cuda_state.cpu(), device_index)
    elif saved_cuda_states:
        warnings.warn(
            "Checkpoint contains CUDA RNG state but CUDA is unavailable; "
            "CUDA randomness cannot be restored.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif torch.cuda.is_available():
        warnings.warn(
            "Checkpoint has no CUDA RNG state; CUDA randomness cannot be restored.",
            RuntimeWarning,
            stacklevel=2,
        )
