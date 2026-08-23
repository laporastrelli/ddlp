"""Validation helpers for complete native DDLP training checkpoints."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import torch


REQUIRED_FULL_RESUME_KEYS = frozenset(
    {
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "epoch",
        "iteration",
        "training_stage",
    }
)


def validate_native_full_resume_checkpoint(checkpoint, *, path=None):
    """Validate and summarize every state needed for an exact epoch-boundary resume."""
    label = str(path) if path is not None else "checkpoint"
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"{label} is not a checkpoint mapping")

    missing = sorted(REQUIRED_FULL_RESUME_KEYS.difference(checkpoint))
    if missing:
        raise ValueError(
            f"{label} is missing full-resume state: {missing}"
        )
    if checkpoint["training_stage"] != "native_ddlp":
        raise ValueError(
            f"{label} has unexpected training_stage="
            f"{checkpoint['training_stage']!r}"
        )

    model_state = checkpoint["model_state_dict"]
    if not isinstance(model_state, Mapping) or not model_state:
        raise ValueError(f"{label} has an empty model_state_dict")

    optimizer_state = checkpoint["optimizer_state_dict"]
    if not isinstance(optimizer_state, Mapping):
        raise ValueError(f"{label} has an invalid optimizer_state_dict")
    optimizer_entries = optimizer_state.get("state")
    optimizer_groups = optimizer_state.get("param_groups")
    if not isinstance(optimizer_entries, Mapping) or not optimizer_entries:
        raise ValueError(f"{label} has no Adam parameter state")
    if not isinstance(optimizer_groups, list) or not optimizer_groups:
        raise ValueError(f"{label} has no optimizer parameter groups")
    optimizer_lrs = []
    for index, group in enumerate(optimizer_groups):
        if not isinstance(group, Mapping) or "lr" not in group:
            raise ValueError(
                f"{label} optimizer group {index} is missing its learning rate"
            )
        optimizer_lrs.append(float(group["lr"]))
    for parameter, state in optimizer_entries.items():
        if not isinstance(state, Mapping):
            raise ValueError(
                f"{label} has invalid optimizer state for parameter {parameter}"
            )
        missing_adam = {"step", "exp_avg", "exp_avg_sq"}.difference(state)
        if missing_adam:
            raise ValueError(
                f"{label} optimizer state for parameter {parameter} is "
                f"missing {sorted(missing_adam)}"
            )

    scheduler_state = checkpoint["scheduler_state_dict"]
    if not isinstance(scheduler_state, Mapping):
        raise ValueError(f"{label} has an invalid scheduler_state_dict")
    required_scheduler = {"base_lrs", "last_epoch", "_step_count", "_last_lr"}
    missing_scheduler = sorted(required_scheduler.difference(scheduler_state))
    if missing_scheduler:
        raise ValueError(
            f"{label} scheduler state is missing {missing_scheduler}"
        )
    scheduler_lrs = [float(value) for value in scheduler_state["_last_lr"]]
    if len(scheduler_lrs) != len(optimizer_lrs) or any(
        not math.isclose(scheduler_lr, optimizer_lr, rel_tol=1e-12, abs_tol=0.0)
        for scheduler_lr, optimizer_lr in zip(scheduler_lrs, optimizer_lrs)
    ):
        raise ValueError(
            f"{label} optimizer and scheduler learning rates disagree: "
            f"{optimizer_lrs} != {scheduler_lrs}"
        )

    epoch = checkpoint["epoch"]
    iteration = checkpoint["iteration"]
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError(f"{label} has invalid epoch={epoch!r}")
    if (
        isinstance(iteration, bool)
        or not isinstance(iteration, int)
        or iteration < 0
    ):
        raise ValueError(f"{label} has invalid iteration={iteration!r}")

    return {
        "checkpoint": label,
        "saved_epoch": epoch,
        "resume_epoch": epoch + 1,
        "iteration": iteration,
        "optimizer_state_entries": len(optimizer_entries),
        "optimizer_lrs": optimizer_lrs,
        "scheduler_last_epoch": int(scheduler_state["last_epoch"]),
        "scheduler_step_count": int(scheduler_state["_step_count"]),
        "model_tensors": len(model_state),
    }


def load_and_validate_native_full_resume_checkpoint(path):
    """Load a trusted local native checkpoint on CPU and validate its payload."""
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu")
    metadata = validate_native_full_resume_checkpoint(checkpoint, path=path)
    return checkpoint, metadata
