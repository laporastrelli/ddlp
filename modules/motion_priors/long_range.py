import torch
import torch.nn as nn

from .base import (
    MotionPriorOutput,
    PositionMotionPrior,
    finite_difference_velocity,
    integrate_acceleration,
    normalized_to_pixel_coordinates,
    pixel_to_normalized_coordinates,
)
from .relational_blocks import (
    GaussianPositionHead,
    PairFeatureEncoder,
    SpatialTemporalInteractionLayer,
)
from .velocity_smoothing import build_velocity_smoother


class GenericLongRangeAccelerationTransformerPrior(PositionMotionPrior):
    """Relative long-range prior with an explicit acceleration integrator.

    Individual velocity is used only by the deterministic integrator. It is
    deliberately excluded from the learned node and edge self features.
    """

    def __init__(
        self,
        *,
        block_size,
        image_size=64,
        edge_dim=64,
        hidden_dim=128,
        n_head=4,
        n_layer=3,
        dropout=0.0,
        aggregation="gated_sum",
        dt=1.0,
        content_dim=0,
        content_embed_dim=16,
        acceleration_bound_enabled=False,
        max_acceleration_px=1.0,
        std_min_px=0.1,
        std_init_px=0.5,
        std_max_px=4.0,
        velocity_smoother_type="none",
        velocity_smoother_mode="residual",
        velocity_smoother_d_model=64,
        velocity_smoother_d_state=64,
        velocity_smoother_n_layers=1,
        velocity_smoother_dropout=0.0,
        velocity_smoother_residual_init=0.0,
        velocity_smoother_fir_window=3,
    ):
        super().__init__(
            block_size=block_size, image_size=image_size, dt=dt
        )
        self.velocity_smoother = build_velocity_smoother(
            velocity_smoother_type,
            mode=velocity_smoother_mode,
            d_model=velocity_smoother_d_model,
            d_state=velocity_smoother_d_state,
            n_layers=velocity_smoother_n_layers,
            dropout=velocity_smoother_dropout,
            residual_init=velocity_smoother_residual_init,
            fir_window=velocity_smoother_fir_window,
        )
        self.acceleration_bound_enabled = bool(
            acceleration_bound_enabled
        )
        self.max_acceleration_px = float(max_acceleration_px)
        if self.max_acceleration_px <= 0:
            raise ValueError("max_acceleration_px must be positive")
        self.content_dim = int(content_dim)
        self.content_embed_dim = (
            int(content_embed_dim) if self.content_dim > 0 else 0
        )
        self.content_projection = (
            nn.Sequential(
                nn.Linear(self.content_dim, self.content_embed_dim),
                nn.GELU(),
            )
            if self.content_dim > 0
            else None
        )

        # r_ij (2), distance (1), u_ij (2), radial velocity (1).
        pair_input_dim = 6 + 2 * self.content_embed_dim
        self.pair_encoder = PairFeatureEncoder(pair_input_dim, edge_dim)
        self.edge_to_node = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [
                SpatialTemporalInteractionLayer(
                    hidden_dim,
                    edge_dim,
                    n_head,
                    block_size,
                    dropout=dropout,
                    aggregation=aggregation,
                )
                for _ in range(int(n_layer))
            ]
        )
        pair_hidden_dim = 2 * hidden_dim + edge_dim
        self.pair_gate = nn.Sequential(
            nn.Linear(pair_hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.pair_acceleration = nn.Sequential(
            nn.Linear(pair_hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.pair_acceleration[-1].weight)
        nn.init.zeros_(self.pair_acceleration[-1].bias)
        self.position_distribution = GaussianPositionHead(
            hidden_dim,
            image_size=image_size,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
        )

    def _content_sequence(self, content, q):
        if self.content_projection is None:
            return None
        batch, time, particles = q.shape[:3]
        if content is None:
            return torch.zeros(
                batch,
                time,
                particles,
                self.content_embed_dim,
                device=q.device,
                dtype=q.dtype,
            )
        if content.ndim == 3:
            content = content[:, None].expand(-1, time, -1, -1)
        elif content.ndim == 4:
            if content.shape[1] == 1:
                content = content.expand(-1, time, -1, -1)
            elif content.shape[1] != time:
                content = content[:, -1:].expand(-1, time, -1, -1)
        else:
            raise ValueError(
                "content must have shape [B,K,C] or [B,T,K,C]"
            )
        return self.content_projection(content)

    def _pair_features(self, q, velocity, content):
        q_i = q.unsqueeze(3)
        q_j = q.unsqueeze(2)
        v_i = velocity.unsqueeze(3)
        v_j = velocity.unsqueeze(2)
        relative_position = q_j - q_i
        relative_velocity = v_j - v_i
        distance = relative_position.square().sum(-1, keepdim=True).add(
            1e-8
        ).sqrt()
        direction = relative_position / distance
        radial_velocity = (
            relative_velocity * direction
        ).sum(-1, keepdim=True)
        features = [
            relative_position,
            distance,
            relative_velocity,
            radial_velocity,
        ]
        if content is not None:
            particles = q.shape[2]
            content_i = content.unsqueeze(3).expand(
                -1, -1, -1, particles, -1
            )
            content_j = content.unsqueeze(2).expand(
                -1, -1, particles, -1, -1
            )
            features.extend([content_i, content_j])
        return torch.cat(features, dim=-1)

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del scale, environment_tokens
        if q_history.ndim != 4 or q_history.shape[-1] != 2:
            raise ValueError(
                f"Expected q_history [B,T,K,2], got {tuple(q_history.shape)}"
            )
        pixel_position = normalized_to_pixel_coordinates(
            q_history, self.image_size
        )
        raw_velocity = finite_difference_velocity(pixel_position, self.dt)
        velocity, smoother_diagnostics = self.velocity_smoother(
            pixel_position,
            raw_velocity_px=raw_velocity,
        )
        content_sequence = self._content_sequence(content, q_history)
        pair_features = self._pair_features(
            pixel_position, velocity, content_sequence
        )
        edges = self.pair_encoder(pair_features)

        particles = q_history.shape[2]
        pair_mask = ~torch.eye(
            particles, dtype=torch.bool, device=q_history.device
        )
        mask = pair_mask.view(1, 1, particles, particles, 1)
        node_hidden = (
            self.edge_to_node(edges) * mask
        ).sum(dim=3) / float(max(1, particles - 1))

        attention_gates = None
        for layer in self.layers:
            node_hidden, attention_gates = layer(
                node_hidden, edges, pair_mask=pair_mask
            )

        hidden_i = node_hidden.unsqueeze(3).expand(
            -1, -1, -1, particles, -1
        )
        hidden_j = node_hidden.unsqueeze(2).expand(
            -1, -1, particles, -1, -1
        )
        pair_hidden = torch.cat([hidden_i, hidden_j, edges], dim=-1)
        interaction_gate = torch.sigmoid(self.pair_gate(pair_hidden))
        pair_acceleration_raw = self.pair_acceleration(pair_hidden)
        if self.acceleration_bound_enabled:
            pair_acceleration = self.max_acceleration_px * torch.tanh(
                pair_acceleration_raw
            )
        else:
            pair_acceleration = pair_acceleration_raw
        pair_acceleration = (
            pair_acceleration * interaction_gate * mask
        )
        acceleration = pair_acceleration.sum(dim=3)

        position_next, velocity_next = integrate_acceleration(
            pixel_position, velocity, acceleration, self.dt
        )
        mu_q = pixel_to_normalized_coordinates(
            position_next, self.image_size
        )
        logvar_q = self.position_distribution(node_hidden)
        bound_violation = torch.relu(mu_q.abs() - 1.0)
        output = MotionPriorOutput(
            mu_q=mu_q,
            logvar_q=logvar_q,
            velocity=velocity_next,
            diagnostics={
                **smoother_diagnostics,
                "acceleration_px": acceleration,
                "pair_acceleration_px": pair_acceleration,
                "interaction_gate": interaction_gate,
                "attention_gate": attention_gates,
                "position_bound_violation": bound_violation,
            },
        )
        return output.as_dict()
