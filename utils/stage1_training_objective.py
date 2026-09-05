"""DDP-safe Stage-1 objective wrappers.

DistributedDataParallel must own the complete forward graph that produces the
loss.  Randomized multiple shooting performs several calls into the DDLP model,
so invoking it on ``accelerator.unwrap_model(model)`` would bypass DDP's forward
bookkeeping.  This wrapper keeps those calls inside the module prepared by
Accelerate while exposing the ordinary DDLP forward for native epochs.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from utils.interleaved_shooting import interleaved_forward_and_loss


def _detach_tree(value):
    """Detach diagnostic outputs without disturbing the differentiable loss."""
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {key: _detach_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_tree(item) for item in value)
    return value


class Stage1TrainingObjective(nn.Module):
    """Own an ObjectDynamicsDLP and its interleaved shooting objective."""

    def __init__(self, model: nn.Module, resolved_shooting_config: Mapping):
        super().__init__()
        self.model = model
        self.resolved_shooting_config = dict(resolved_shooting_config)

    def forward(self, *args, objective_mode="native_forward", **kwargs):
        if objective_mode == "native_forward":
            return self.model(*args, **kwargs)
        if objective_mode != "interleaved":
            raise ValueError(f"unknown Stage-1 objective mode: {objective_mode}")

        video = kwargs.pop("video")
        model_output, losses = interleaved_forward_and_loss(
            self.model,
            video,
            resolved_config=self.resolved_shooting_config,
            **kwargs,
        )
        loss = losses["loss"]
        detached_losses = _detach_tree(losses)
        detached_losses["loss"] = loss
        return _detach_tree(model_output), detached_losses


def unwrap_stage1_model(accelerator, prepared_module):
    """Return the inner ObjectDynamicsDLP from a prepared Stage-1 module."""
    module = accelerator.unwrap_model(prepared_module)
    if isinstance(module, Stage1TrainingObjective):
        return module.model
    return module
