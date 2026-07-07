from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn

from utils.util_func import reparameterize


@dataclass
class MotionPriorOutput:
    """Common output of all factorized position priors."""

    mu_q: torch.Tensor
    logvar_q: torch.Tensor
    velocity: Optional[torch.Tensor] = None
    diagnostics: Dict[str, torch.Tensor] = field(default_factory=dict)

    def as_dict(self):
        output = {
            "mu": self.mu_q,
            "logvar": self.logvar_q,
            "velocity": self.velocity,
            "diagnostics": self.diagnostics,
        }
        output.update(self.diagnostics)
        return output


def coordinate_scale(image_size):
    """Map DDLP's [-1, 1] coordinates to centered pixel coordinates."""
    return float(image_size) / 2.0


def normalized_to_pixel_coordinates(q, image_size):
    return q * coordinate_scale(image_size)


def pixel_to_normalized_coordinates(p, image_size):
    return p / coordinate_scale(image_size)


def finite_difference_velocity(position, dt=1.0):
    """Backward finite difference for [B,T,K,2] position histories."""
    if position.ndim != 4 or position.shape[-1] != 2:
        raise ValueError(
            f"Expected positions [B,T,K,2], got {tuple(position.shape)}"
        )
    dt = float(dt)
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    velocity = torch.zeros_like(position)
    if position.shape[1] > 1:
        velocity[:, 1:] = (position[:, 1:] - position[:, :-1]) / dt
    return velocity


def integrate_acceleration(position, velocity, acceleration, dt=1.0):
    dt = float(dt)
    velocity_next = velocity + acceleration * dt
    position_next = position + velocity_next * dt
    return position_next, velocity_next


def integrate_velocity_increment(position, velocity, delta_velocity, dt=1.0):
    dt = float(dt)
    velocity_next = velocity + delta_velocity
    position_next = position + velocity_next * dt
    return position_next, velocity_next


class PositionMotionPrior(nn.Module):
    """Base interface for factorized position-only motion priors."""

    predicts_position = True
    predicts_attributes = False

    def __init__(self, *, block_size, image_size, dt=1.0):
        super().__init__()
        self.block_size = int(block_size)
        self.image_size = int(image_size)
        self.dt = float(dt)
        if self.block_size < 2:
            raise ValueError("Position priors require block_size >= 2")
        if self.dt <= 0:
            raise ValueError("dt must be positive")

    def sample(
        self,
        q,
        steps,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
        deterministic=True,
    ):
        q_out = q
        for _ in range(int(steps)):
            context = q_out[:, -self.block_size :]
            prior = self(
                context,
                scale=scale,
                content=content,
                environment_tokens=environment_tokens,
            )
            mu_next = prior["mu"][:, -1:]
            logvar_next = prior["logvar"][:, -1:]
            q_next = (
                mu_next
                if deterministic
                else reparameterize(mu_next, logvar_next)
            )
            q_out = torch.cat([q_out, q_next], dim=1)
        return q_out
