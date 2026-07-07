import torch
import torch.nn as nn

from .base import (
    MotionPriorOutput,
    PositionMotionPrior,
    finite_difference_velocity,
    integrate_velocity_increment,
    normalized_to_pixel_coordinates,
    pixel_to_normalized_coordinates,
)
from .environment import EnvironmentCrossTransformer, StaticEnvironmentEncoder
from .physical_attributes import StaticGeometryAdapter
from .relational_blocks import (
    GaussianPositionHead,
    PairFeatureEncoder,
    SpatialTemporalInteractionLayer,
)


class ObjectInteractionTransformer(nn.Module):
    def __init__(
        self,
        *,
        block_size,
        edge_dim,
        hidden_dim,
        n_head,
        n_layer,
        dropout=0.0,
        content_dim=0,
        content_embed_dim=16,
    ):
        super().__init__()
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
        # r (2), distance, u (2), radial velocity, R_i, R_j.
        self.pair_encoder = PairFeatureEncoder(
            8 + 2 * self.content_embed_dim, edge_dim
        )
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
                    aggregation="gated_sum",
                )
                for _ in range(int(n_layer))
            ]
        )
        pair_hidden_dim = 2 * hidden_dim + edge_dim
        self.contact_gate = nn.Sequential(
            nn.Linear(pair_hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.velocity_message = nn.Sequential(
            nn.Linear(pair_hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.velocity_message[-1].weight)
        nn.init.zeros_(self.velocity_message[-1].bias)

    def forward(self, position, velocity, radius, content=None):
        batch, time, particles = position.shape[:3]
        q_i = position.unsqueeze(3)
        q_j = position.unsqueeze(2)
        v_i = velocity.unsqueeze(3)
        v_j = velocity.unsqueeze(2)
        relative_position = q_j - q_i
        relative_velocity = v_j - v_i
        distance = relative_position.square().sum(-1, keepdim=True).add(
            1e-8
        ).sqrt()
        radial_velocity = (
            relative_velocity * relative_position / distance
        ).sum(-1, keepdim=True)
        radius_time = radius[:, None].expand(-1, time, -1, -1)
        radius_i = radius_time.unsqueeze(3).expand(
            -1, -1, -1, particles, -1
        )
        radius_j = radius_time.unsqueeze(2).expand(
            -1, -1, particles, -1, -1
        )
        raw_features = [
            relative_position,
            distance,
            relative_velocity,
            radial_velocity,
            radius_i,
            radius_j,
        ]
        if self.content_projection is not None:
            if content is None:
                content = torch.zeros(
                    batch,
                    time,
                    particles,
                    self.content_dim,
                    device=position.device,
                    dtype=position.dtype,
                )
            elif content.ndim == 3:
                content = content[:, None].expand(
                    -1, time, -1, -1
                )
            elif content.shape[1] != time:
                content = content[:, -1:].expand(
                    -1, time, -1, -1
                )
            content = self.content_projection(content)
            content_i = content.unsqueeze(3).expand(
                -1, -1, -1, particles, -1
            )
            content_j = content.unsqueeze(2).expand(
                -1, -1, particles, -1, -1
            )
            raw_features.extend([content_i, content_j])
        raw_edge = torch.cat(raw_features, dim=-1)
        edges = self.pair_encoder(raw_edge)
        pair_mask = ~torch.eye(
            particles, dtype=torch.bool, device=position.device
        )
        mask = pair_mask.view(1, 1, particles, particles, 1)
        hidden = (
            self.edge_to_node(edges) * mask
        ).sum(dim=3) / float(max(1, particles - 1))
        attention_gate = None
        for layer in self.layers:
            hidden, attention_gate = layer(
                hidden, edges, pair_mask=pair_mask
            )

        hidden_i = hidden.unsqueeze(3).expand(
            -1, -1, -1, particles, -1
        )
        hidden_j = hidden.unsqueeze(2).expand(
            -1, -1, particles, -1, -1
        )
        pair_hidden = torch.cat([hidden_i, hidden_j, edges], dim=-1)
        contact_gate = torch.sigmoid(self.contact_gate(pair_hidden)) * mask
        message = self.velocity_message(pair_hidden)
        pair_delta_velocity = contact_gate * message * mask
        delta_velocity = pair_delta_velocity.sum(dim=3)
        return {
            "delta_velocity": delta_velocity,
            "pair_delta_velocity": pair_delta_velocity,
            "contact_gate": contact_gate,
            "attention_gate": attention_gate,
            "hidden": hidden,
        }


class FreeCollisionPositionPrior(PositionMotionPrior):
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
        dt=1.0,
        fixed_scale_value=0.25,
        environment_grid_size=8,
        environment_enabled=True,
        cdim=3,
        content_dim=0,
        content_embed_dim=16,
        std_min_px=0.1,
        std_init_px=0.5,
        std_max_px=4.0,
    ):
        super().__init__(
            block_size=block_size, image_size=image_size, dt=dt
        )
        self.object_interactor = ObjectInteractionTransformer(
            block_size=block_size,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            content_dim=content_dim,
            content_embed_dim=content_embed_dim,
        )
        self.geometry_adapter = StaticGeometryAdapter(
            image_size=image_size,
            fixed_scale_value=fixed_scale_value,
        )
        self.environment_enabled = bool(environment_enabled)
        if self.environment_enabled:
            self.environment_encoder = StaticEnvironmentEncoder(
                cdim=cdim,
                token_dim=hidden_dim,
                grid_size=environment_grid_size,
                image_size=image_size,
            )
            self.environment_interactor = EnvironmentCrossTransformer(
                object_dim=hidden_dim,
                environment_dim=hidden_dim,
                hidden_dim=hidden_dim,
                n_head=n_head,
            )
        else:
            self.environment_encoder = None
            self.environment_interactor = None
        self.position_distribution = GaussianPositionHead(
            hidden_dim,
            image_size=image_size,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
        )

    def encode_environment(self, frames, background_masks=None):
        if self.environment_encoder is None:
            return None
        return self.environment_encoder(frames, background_masks)

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        if q_history.ndim != 4 or q_history.shape[-1] != 2:
            raise ValueError(
                f"Expected q_history [B,T,K,2], got {tuple(q_history.shape)}"
            )
        batch, _, particles = q_history.shape[:3]
        pixel_position = normalized_to_pixel_coordinates(
            q_history, self.image_size
        )
        velocity = finite_difference_velocity(pixel_position, self.dt)
        radius = self.geometry_adapter(
            scale,
            batch_size=batch,
            n_particles=particles,
            device=q_history.device,
            dtype=q_history.dtype,
        )
        object_output = self.object_interactor(
            pixel_position, velocity, radius, content=content
        )
        delta_velocity_object = object_output["delta_velocity"]
        if self.environment_interactor is None or environment_tokens is None:
            delta_velocity_environment = torch.zeros_like(
                delta_velocity_object
            )
        else:
            delta_velocity_environment = self.environment_interactor(
                object_output["hidden"],
                pixel_position,
                velocity,
                radius,
                environment_tokens,
            )
        delta_velocity = (
            delta_velocity_object + delta_velocity_environment
        )
        position_next, velocity_next = integrate_velocity_increment(
            pixel_position, velocity, delta_velocity, self.dt
        )
        mu_q = pixel_to_normalized_coordinates(
            position_next, self.image_size
        )
        logvar_q = self.position_distribution(object_output["hidden"])
        output = MotionPriorOutput(
            mu_q=mu_q,
            logvar_q=logvar_q,
            velocity=velocity_next,
            diagnostics={
                "delta_velocity_object_px": delta_velocity_object,
                "delta_velocity_environment_px": delta_velocity_environment,
                "pair_delta_velocity_px": object_output[
                    "pair_delta_velocity"
                ],
                "interaction_gate": object_output["contact_gate"],
                "attention_gate": object_output["attention_gate"],
                "position_bound_violation": torch.relu(
                    mu_q.abs() - 1.0
                ),
            },
        )
        return output.as_dict()
