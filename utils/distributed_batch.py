"""Resolve explicit global-batch semantics for distributed training."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DistributedBatch:
    requested_global: int
    per_process: int
    num_processes: int
    gradient_accumulation_steps: int
    effective_global: int


def resolve_distributed_batch(config, num_processes):
    """Return the DataLoader batch and auditable distributed batch metadata.

    batch_size retains its historical per-process meaning unless the
    explicitly opt-in accelerate_preserve_global_batch_size flag is true.
    """
    configured_batch = int(config["batch_size"])
    num_processes = int(num_processes)
    if configured_batch <= 0:
        raise ValueError("batch_size must be positive")
    if num_processes <= 0:
        raise ValueError("num_processes must be positive")
    gradient_accumulation_steps = int(
        config.get("gradient_accumulation_steps", 1)
    )
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")

    preserve_global = bool(
        config.get("accelerate_preserve_global_batch_size", False)
    )
    if preserve_global:
        global_divisor = num_processes * gradient_accumulation_steps
        if configured_batch % global_divisor:
            raise ValueError(
                "batch_size must be divisible by Accelerate processes times "
                "gradient accumulation steps when "
                "accelerate_preserve_global_batch_size=true: "
                f"{configured_batch} % {global_divisor} != 0"
            )
        requested_global = configured_batch
        per_process = configured_batch // global_divisor
    else:
        per_process = configured_batch
        requested_global = (
            configured_batch
            * num_processes
            * gradient_accumulation_steps
        )

    return DistributedBatch(
        requested_global=requested_global,
        per_process=per_process,
        num_processes=num_processes,
        gradient_accumulation_steps=gradient_accumulation_steps,
        effective_global=(
            per_process * num_processes * gradient_accumulation_steps
        ),
    )


def resolve_accumulation_group(batch_index, num_batches, steps):
    """Return this microbatch group size and whether it ends the group."""
    batch_index = int(batch_index)
    num_batches = int(num_batches)
    steps = int(steps)
    if num_batches <= 0 or steps <= 0:
        raise ValueError("num_batches and accumulation steps must be positive")
    if batch_index < 0 or batch_index >= num_batches:
        raise IndexError("batch_index is outside the dataloader")
    group_start = (batch_index // steps) * steps
    group_size = min(steps, num_batches - group_start)
    is_boundary = batch_index - group_start + 1 == group_size
    return group_size, is_boundary


def record_distributed_batch(config, resolved):
    """Record resolved semantics only for configs that explicitly opt in."""
    if not bool(config.get("accelerate_preserve_global_batch_size", False)):
        return
    config.update(
        {
            "requested_global_batch_size": resolved.requested_global,
            "effective_per_process_batch_size": resolved.per_process,
            "effective_global_batch_size": resolved.effective_global,
            "accelerate_num_processes": resolved.num_processes,
            "gradient_accumulation_steps": (
                resolved.gradient_accumulation_steps
            ),
        }
    )
