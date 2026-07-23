import torch
import torch.nn as nn

from modules.dynamics_modules import ParticleTransformer
from utils.variance_utils import bounded_logvar_from_raw

from .base import PositionMotionPrior, finite_difference_velocity


class AbsolutePositionTransformerPrior(PositionMotionPrior):
    """Position-only absolute-coordinate PINT control used by cell E."""

    def __init__(
        self,
        *,
        block_size,
        image_size=64,
        hidden_dim=128,
        n_head=4,
        n_layer=3,
        dropout=0.0,
        max_delta=1.0,
        std_min_px=0.1,
        std_init_px=0.5,
        std_max_px=4.0,
    ):
        super().__init__(
            block_size=block_size, image_size=image_size, dt=1.0
        )
        self.max_delta = float(max_delta)
        self.input_projection = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.transformer = ParticleTransformer(
            n_embed=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            block_size=block_size,
            output_dim=hidden_dim,
            attn_pdrop=dropout,
            resid_pdrop=dropout,
            hidden_dim_multiplier=4,
            positional_bias=True,
            activation="gelu",
            max_particles=None,
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        self.image_size = int(image_size)
        self.std_min_px = float(std_min_px)
        self.std_init_px = float(std_init_px)
        self.std_max_px = float(std_max_px)

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del scale, content, environment_tokens
        velocity = finite_difference_velocity(q_history, 1.0)
        hidden = self.input_projection(
            torch.cat([q_history, velocity], dim=-1)
        )
        hidden = self.transformer(
            hidden.permute(0, 2, 1, 3)
        ).permute(0, 2, 1, 3)
        raw_delta, raw_logvar = self.output(hidden).chunk(2, dim=-1)
        delta = self.max_delta * torch.tanh(raw_delta)
        logvar = bounded_logvar_from_raw(
            raw_logvar,
            image_size=self.image_size,
            std_min_px=self.std_min_px,
            std_init_px=self.std_init_px,
            std_max_px=self.std_max_px,
        )
        mu = q_history + delta
        return {
            "mu": mu,
            "logvar": logvar,
            "velocity": velocity + delta,
            "diagnostics": {
                "delta_q": delta,
                "position_bound_violation": torch.relu(
                    mu.abs() - 1.0
                ),
            },
        }


class PositionOnlyNativeDeltaPrior(PositionMotionPrior):
    """Position-only q -> delta-q Transformer prior, matching native DDLP style.

    Unlike ``AbsolutePositionTransformerPrior``, this prior does not append an
    explicit finite-difference velocity channel.  It keeps the native DDLP
    residual prediction pattern while factorizing the prior down to positions.
    """

    def __init__(
        self,
        *,
        block_size,
        image_size=64,
        hidden_dim=128,
        n_head=4,
        n_layer=3,
        dropout=0.0,
        max_delta=1.0,
        std_min_px=0.1,
        std_init_px=0.5,
        std_max_px=4.0,
    ):
        super().__init__(
            block_size=block_size, image_size=image_size, dt=1.0
        )
        self.max_delta = float(max_delta)
        self.input_projection = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.transformer = ParticleTransformer(
            n_embed=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            block_size=block_size,
            output_dim=hidden_dim,
            attn_pdrop=dropout,
            resid_pdrop=dropout,
            hidden_dim_multiplier=4,
            positional_bias=True,
            activation="gelu",
            max_particles=None,
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        self.image_size = int(image_size)
        self.std_min_px = float(std_min_px)
        self.std_init_px = float(std_init_px)
        self.std_max_px = float(std_max_px)

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del scale, content, environment_tokens
        if q_history.ndim != 4 or q_history.shape[-1] != 2:
            raise ValueError(
                f"Expected q_history [B,T,K,2], got {tuple(q_history.shape)}"
            )
        hidden = self.input_projection(q_history)
        hidden = self.transformer(
            hidden.permute(0, 2, 1, 3)
        ).permute(0, 2, 1, 3)
        raw_delta, raw_logvar = self.output(hidden).chunk(2, dim=-1)
        delta = self.max_delta * torch.tanh(raw_delta)
        logvar = bounded_logvar_from_raw(
            raw_logvar,
            image_size=self.image_size,
            std_min_px=self.std_min_px,
            std_init_px=self.std_init_px,
            std_max_px=self.std_max_px,
        )
        mu = q_history + delta
        return {
            "mu": mu,
            "logvar": logvar,
            "diagnostics": {
                "delta_q": delta,
                "position_bound_violation": torch.relu(
                    mu.abs() - 1.0
                ),
            },
        }
