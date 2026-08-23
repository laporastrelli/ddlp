import math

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
from .velocity_smoothing import build_velocity_smoother


def _bounded_scalar_logit(min_value, max_value, init_value):
    min_value = float(min_value)
    max_value = float(max_value)
    init_value = float(init_value)
    if not min_value < max_value:
        raise ValueError("eta_min_px must be smaller than eta_max_px")
    ratio = (init_value - min_value) / (max_value - min_value)
    ratio = min(max(ratio, 1e-4), 1.0 - 1e-4)
    return math.log(ratio / (1.0 - ratio))


class BoundedResidualTransition(nn.Module):
    """Norm-bounded residual position update in pixel coordinates.

    The raw residual vector is interpreted only as a direction/magnitude cue.
    The actual correction is bounded by ``eta_px`` when enabled, otherwise by
    one pixel:

        p_next = p + v * dt + eta * gate * u / (1 + ||u||)
    """

    def __init__(
        self,
        *,
        hidden_dim,
        use_eta=True,
        eta_mode="learned_global",
        eta_min_px=0.0,
        eta_max_px=3.0,
        eta_init_px=1.0,
        eps=1e-8,
    ):
        super().__init__()
        self.use_eta = bool(use_eta)
        self.eta_mode = str(eta_mode).strip().lower()
        if self.eta_mode not in {"learned_global", "fixed_global"}:
            raise ValueError(
                "collision bounded residual eta_mode must be "
                "'learned_global' or 'fixed_global', got "
                f"{eta_mode!r}"
            )
        self.eta_min_px = float(eta_min_px)
        self.eta_max_px = float(eta_max_px)
        self.eta_init_px = float(eta_init_px)
        self.eps = float(eps)
        if self.eps <= 0:
            raise ValueError("eps must be positive")
        if not self.eta_min_px < self.eta_max_px:
            raise ValueError("eta_min_px must be smaller than eta_max_px")
        if not self.eta_min_px <= self.eta_init_px <= self.eta_max_px:
            raise ValueError(
                "eta_init_px must lie inside [eta_min_px, eta_max_px]"
            )

        self.gate_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)

        if self.use_eta and self.eta_mode == "learned_global":
            self.raw_eta = nn.Parameter(
                torch.tensor(
                    _bounded_scalar_logit(
                        self.eta_min_px,
                        self.eta_max_px,
                        self.eta_init_px,
                    ),
                    dtype=torch.float32,
                )
            )
        else:
            self.register_parameter("raw_eta", None)

    def eta_px(self, reference):
        if not self.use_eta:
            return reference.new_tensor(1.0)
        if self.eta_mode == "fixed_global":
            return reference.new_tensor(self.eta_init_px)
        return self.eta_min_px + (
            self.eta_max_px - self.eta_min_px
        ) * torch.sigmoid(self.raw_eta.to(reference.device))

    def forward(
        self,
        position_px,
        velocity_px,
        raw_residual_px,
        object_hidden,
        *,
        dt=1.0,
    ):
        raw_norm = raw_residual_px.norm(dim=-1, keepdim=True)
        bounded_direction = raw_residual_px / (1.0 + raw_norm + self.eps)
        gate = torch.sigmoid(self.gate_head(object_hidden))
        eta = self.eta_px(raw_residual_px)
        residual_step = gate * bounded_direction
        if self.use_eta:
            residual_step = eta * residual_step
        position_next = position_px + velocity_px * float(dt) + residual_step
        velocity_next = (position_next - position_px) / float(dt)
        diagnostics = {
            "bounded_residual_raw_px": raw_residual_px,
            "bounded_residual_unit_px": bounded_direction,
            "bounded_residual_gate": gate,
            "bounded_residual_eta_px": eta,
            "bounded_residual_step_px": residual_step,
        }
        return position_next, velocity_next, diagnostics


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
        use_velocity_features=True,
        use_scale_features=True,
        use_content_features=True,
    ):
        super().__init__()
        self.use_velocity_features = bool(use_velocity_features)
        self.use_scale_features = bool(use_scale_features)
        self.use_content_features = bool(use_content_features)
        self.content_dim = (
            int(content_dim) if self.use_content_features else 0
        )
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
        pair_input_dim = 3  # relative position (2) and distance (1).
        if self.use_velocity_features:
            pair_input_dim += 3  # relative velocity (2) and radial velocity.
        if self.use_scale_features:
            pair_input_dim += 2  # R_i and R_j.
        pair_input_dim += 2 * self.content_embed_dim
        self.pair_input_dim = pair_input_dim
        self.pair_encoder = PairFeatureEncoder(
            self.pair_input_dim, edge_dim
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

    def forward(
        self,
        position,
        velocity=None,
        radius=None,
        content=None,
    ):
        batch, time, particles = position.shape[:3]
        if self.use_velocity_features and velocity is None:
            raise ValueError(
                "velocity is required when collision velocity features "
                "are enabled"
            )
        if self.use_scale_features and radius is None:
            raise ValueError(
                "radius is required when collision scale features are enabled"
            )
        q_i = position.unsqueeze(3)
        q_j = position.unsqueeze(2)
        relative_position = q_j - q_i
        distance = relative_position.square().sum(-1, keepdim=True).add(
            1e-8
        ).sqrt()
        raw_features = [relative_position, distance]
        if self.use_velocity_features:
            v_i = velocity.unsqueeze(3)
            v_j = velocity.unsqueeze(2)
            relative_velocity = v_j - v_i
            radial_velocity = (
                relative_velocity * relative_position / distance
            ).sum(-1, keepdim=True)
            raw_features.extend([relative_velocity, radial_velocity])
        if self.use_scale_features:
            radius_time = radius[:, None].expand(-1, time, -1, -1)
            radius_i = radius_time.unsqueeze(3).expand(
                -1, -1, -1, particles, -1
            )
            radius_j = radius_time.unsqueeze(2).expand(
                -1, -1, particles, -1, -1
            )
            raw_features.extend([radius_i, radius_j])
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
        velocity_smoother_type="none",
        velocity_smoother_mode="residual",
        velocity_smoother_d_model=64,
        velocity_smoother_d_state=64,
        velocity_smoother_n_layers=1,
        velocity_smoother_dropout=0.0,
        velocity_smoother_residual_init=0.0,
        velocity_smoother_fir_window=3,
        collision_transition_mode="velocity_increment",
        collision_bounded_residual_use_eta=True,
        collision_bounded_residual_eta_mode="learned_global",
        collision_bounded_residual_eta_min_px=0.0,
        collision_bounded_residual_eta_max_px=3.0,
        collision_bounded_residual_eta_init_px=1.0,
        collision_use_scale_features=True,
        collision_use_content_features=True,
        collision_use_velocity_features=True,
        max_delta=1.0,
    ):
        super().__init__(
            block_size=block_size, image_size=image_size, dt=dt
        )
        self.collision_transition_mode = str(
            collision_transition_mode
        ).strip().lower()
        if self.collision_transition_mode not in {
            "velocity_increment",
            "bounded_residual",
            "position_delta",
        }:
            raise ValueError(
                "collision_transition_mode must be 'velocity_increment' "
                ", 'bounded_residual', or 'position_delta', got "
                f"{collision_transition_mode!r}"
            )
        self.collision_use_scale_features = bool(
            collision_use_scale_features
        )
        self.collision_use_content_features = bool(
            collision_use_content_features
        )
        self.collision_use_velocity_features = bool(
            collision_use_velocity_features
        )
        self.max_delta = float(max_delta)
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
        self.object_interactor = ObjectInteractionTransformer(
            block_size=block_size,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            content_dim=content_dim,
            content_embed_dim=content_embed_dim,
            use_velocity_features=self.collision_use_velocity_features,
            use_scale_features=self.collision_use_scale_features,
            use_content_features=self.collision_use_content_features,
        )
        self.bounded_residual_transition = None
        if self.collision_transition_mode == "bounded_residual":
            self.bounded_residual_transition = BoundedResidualTransition(
                hidden_dim=hidden_dim,
                use_eta=collision_bounded_residual_use_eta,
                eta_mode=collision_bounded_residual_eta_mode,
                eta_min_px=collision_bounded_residual_eta_min_px,
                eta_max_px=collision_bounded_residual_eta_max_px,
                eta_init_px=collision_bounded_residual_eta_init_px,
            )
        self.geometry_adapter = (
            StaticGeometryAdapter(
                image_size=image_size,
                fixed_scale_value=fixed_scale_value,
            )
            if self.collision_use_scale_features
            else None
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
                use_velocity_features=(
                    self.collision_use_velocity_features
                ),
                use_scale_features=self.collision_use_scale_features,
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
        transition_uses_velocity = self.collision_transition_mode in {
            "velocity_increment",
            "bounded_residual",
        }
        if self.collision_use_velocity_features or transition_uses_velocity:
            raw_velocity = finite_difference_velocity(
                pixel_position, self.dt
            )
            velocity, smoother_diagnostics = self.velocity_smoother(
                pixel_position,
                raw_velocity_px=raw_velocity,
            )
        else:
            velocity = None
            smoother_diagnostics = {}
        radius = None
        if self.geometry_adapter is not None:
            radius = self.geometry_adapter(
                scale,
                batch_size=batch,
                n_particles=particles,
                device=q_history.device,
                dtype=q_history.dtype,
            )
        prior_content = (
            content if self.collision_use_content_features else None
        )
        object_output = self.object_interactor(
            pixel_position,
            velocity if self.collision_use_velocity_features else None,
            radius,
            content=prior_content,
        )
        raw_motion_object = object_output["delta_velocity"]
        if self.environment_interactor is None or environment_tokens is None:
            raw_motion_environment = torch.zeros_like(
                raw_motion_object
            )
        else:
            raw_motion_environment = self.environment_interactor(
                object_output["hidden"],
                pixel_position,
                velocity if self.collision_use_velocity_features else None,
                radius,
                environment_tokens,
            )
        raw_motion = raw_motion_object + raw_motion_environment
        transition_mode_id = {
            "velocity_increment": 0.0,
            "bounded_residual": 1.0,
            "position_delta": 2.0,
        }[self.collision_transition_mode]
        transition_diagnostics = {
            "collision_transition_mode": q_history.new_tensor(
                transition_mode_id
            )
        }
        if self.collision_transition_mode == "velocity_increment":
            position_next, velocity_next = integrate_velocity_increment(
                pixel_position, velocity, raw_motion, self.dt
            )
        elif self.collision_transition_mode == "bounded_residual":
            (
                position_next,
                velocity_next,
                transition_diagnostics_extra,
            ) = self.bounded_residual_transition(
                pixel_position,
                velocity,
                raw_motion,
                object_output["hidden"],
                dt=self.dt,
            )
            transition_diagnostics.update(transition_diagnostics_extra)
        else:
            delta_q = self.max_delta * torch.tanh(raw_motion)
            mu_q = q_history + delta_q
            position_next = normalized_to_pixel_coordinates(
                mu_q, self.image_size
            )
            velocity_next = (
                position_next - pixel_position
            ) / float(self.dt)
            transition_diagnostics.update(
                {
                    "delta_q": delta_q,
                    "delta_q_object_raw": raw_motion_object,
                    "delta_q_environment_raw": raw_motion_environment,
                }
            )
        if self.collision_transition_mode != "position_delta":
            mu_q = pixel_to_normalized_coordinates(
                position_next, self.image_size
            )
        logvar_q = self.position_distribution(object_output["hidden"])
        motion_diagnostics = {}
        if self.collision_transition_mode == "position_delta":
            motion_diagnostics.update(
                {
                    "pair_delta_q_raw": object_output[
                        "pair_delta_velocity"
                    ],
                }
            )
        else:
            motion_diagnostics.update(
                {
                    "delta_velocity_object_px": raw_motion_object,
                    "delta_velocity_environment_px": (
                        raw_motion_environment
                    ),
                    "delta_velocity_px": raw_motion,
                    "pair_delta_velocity_px": object_output[
                        "pair_delta_velocity"
                    ],
                }
            )
        output = MotionPriorOutput(
            mu_q=mu_q,
            logvar_q=logvar_q,
            velocity=velocity_next,
            diagnostics={
                **smoother_diagnostics,
                **motion_diagnostics,
                **transition_diagnostics,
                "interaction_gate": object_output["contact_gate"],
                "attention_gate": object_output["attention_gate"],
                "position_bound_violation": torch.relu(
                    mu_q.abs() - 1.0
                ),
            },
        )
        return output.as_dict()
