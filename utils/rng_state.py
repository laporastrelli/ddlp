"""Capture and restore process RNG state for reproducible training forks."""

import random

import numpy as np
import torch


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not isinstance(state, dict):
        raise ValueError("rng_state must be a mapping")
    required = {"python", "numpy", "torch_cpu"}
    missing = sorted(required.difference(state))
    if missing:
        raise ValueError(f"rng_state is missing required fields: {missing}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        cuda_state = state["torch_cuda"]
        if len(cuda_state) != torch.cuda.device_count():
            raise ValueError(
                "rng_state CUDA device count does not match this process: "
                f"{len(cuda_state)} != {torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_state])
