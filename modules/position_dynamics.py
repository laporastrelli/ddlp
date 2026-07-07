import torch
import torch.nn as nn

from modules.dynamics_modules import ParticleTransformer
from utils.util_func import reparameterize
from utils.variance_utils import bounded_logvar_from_raw


class V2ModeBPositionPrior(nn.Module):
    """Translation-invariant, position-only relational dynamics prior."""

    def __init__(
        self,
        *,
        block_size,
        relation_dim=64,
        hidden_dim=128,
        n_head=4,
        n_layer=3,
        dropout=0.0,
        temporal_relative_bias=True,
        particle_index_bias=False,
        max_delta=1.0,
        image_size=64,
        std_min_px=0.1,
        std_init_px=0.5,
        std_max_px=4.0,
    ):
        super().__init__()
        if particle_index_bias:
            raise ValueError("v2_mode_b forbids particle-index attention bias")
        if hidden_dim % n_head != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by n_head={n_head}"
            )
        self.block_size = int(block_size)
        self.max_delta = float(max_delta)
        self.image_size = int(image_size)
        self.std_min_px = float(std_min_px)
        self.std_init_px = float(std_init_px)
        self.std_max_px = float(std_max_px)
        self.temporal_relative_bias = bool(temporal_relative_bias)
        self.particle_index_bias = False

        self.phi_rel = nn.Sequential(
            nn.Linear(4, relation_dim),
            nn.GELU(),
            nn.Linear(relation_dim, relation_dim),
            nn.GELU(),
        )
        self.phi_self = nn.Sequential(
            nn.Linear(2 + relation_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.transformer = ParticleTransformer(
            n_embed=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            block_size=self.block_size,
            output_dim=hidden_dim,
            attn_pdrop=dropout,
            resid_pdrop=dropout,
            hidden_dim_multiplier=4,
            positional_bias=self.temporal_relative_bias,
            activation="gelu",
            max_particles=None,
        )
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    @staticmethod
    def _velocity(q):
        velocity = torch.zeros_like(q)
        if q.shape[1] > 1:
            velocity[:, 1:] = q[:, 1:] - q[:, :-1]
        return velocity

    def relational_tokens(self, q):
        if q.ndim != 4 or q.shape[-1] != 2:
            raise ValueError(f"Expected q [B,T,K,2], got {tuple(q.shape)}")
        _, _, n_particles, _ = q.shape
        velocity = self._velocity(q)

        q_i = q.unsqueeze(3)
        q_j = q.unsqueeze(2)
        v_i = velocity.unsqueeze(3)
        v_j = velocity.unsqueeze(2)
        relative_position = q_j - q_i
        relative_velocity = v_j - v_i
        relation_input = torch.cat(
            [relative_position, relative_velocity], dim=-1
        )
        relation_features = self.phi_rel(relation_input)

        if n_particles > 1:
            pair_mask = ~torch.eye(
                n_particles, device=q.device, dtype=torch.bool
            )
            pair_mask = pair_mask.view(1, 1, n_particles, n_particles, 1)
            relation_features = relation_features * pair_mask
            relation_summary = relation_features.sum(dim=3) / float(
                n_particles - 1
            )
        else:
            relation_summary = torch.zeros_like(relation_features[:, :, :, 0])

        return self.phi_self(
            torch.cat([velocity, relation_summary], dim=-1)
        )

    def forward(self, q):
        tokens = self.relational_tokens(q)
        transformed = self.transformer(tokens.permute(0, 2, 1, 3))
        stats = self.output_head(transformed.permute(0, 2, 1, 3))
        raw_delta, raw_logvar = stats.chunk(2, dim=-1)
        delta_mu = self.max_delta * torch.tanh(raw_delta)
        logvar_next = bounded_logvar_from_raw(
            raw_logvar,
            image_size=self.image_size,
            std_min_px=self.std_min_px,
            std_init_px=self.std_init_px,
            std_max_px=self.std_max_px,
        )
        return {
            "delta_mu": delta_mu,
            "mu": q + delta_mu,
            "logvar": logvar_next,
        }

    def sample(self, q, steps, deterministic=True):
        q_out = q
        for _ in range(int(steps)):
            q_context = q_out[:, -self.block_size :]
            prior = self(q_context)
            mu_next = prior["mu"][:, -1:]
            logvar_next = prior["logvar"][:, -1:]
            q_next = (
                mu_next
                if deterministic
                else reparameterize(mu_next, logvar_next)
            )
            q_out = torch.cat([q_out, q_next], dim=1)
        return q_out
