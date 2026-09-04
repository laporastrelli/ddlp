import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.dynamics_modules import ParticleTransformer
from utils.scale_utils import scale_logits_to_norm, validate_scale_bounds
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

    @staticmethod
    def _validate_q_history(q_history):
        if q_history.ndim != 4 or q_history.shape[-1] != 2:
            raise ValueError(
                f"Expected q_history [B,T,K,2], got {tuple(q_history.shape)}"
            )

    def _predict_from_hidden(
        self,
        q_history,
        hidden,
        diagnostics=None,
        particle_attention_bias=None,
        attention_bias_start_layer=0,
    ):
        hidden = self.transformer(
            hidden.permute(0, 2, 1, 3),
            particle_attention_bias=particle_attention_bias,
            attention_bias_start_layer=attention_bias_start_layer,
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
        output_diagnostics = {
            "delta_q": delta,
            "position_bound_violation": torch.relu(mu.abs() - 1.0),
        }
        if diagnostics is not None:
            output_diagnostics.update(diagnostics)
        return {
            "mu": mu,
            "logvar": logvar,
            "diagnostics": output_diagnostics,
        }

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del scale, content, environment_tokens
        self._validate_q_history(q_history)
        return self._predict_from_hidden(
            q_history,
            self.input_projection(q_history),
        )


class PositionVelocityNativeDeltaPrior(PositionOnlyNativeDeltaPrior):
    """PINT velocity-update prior conditioned on position and velocity.

    Velocity is a deterministic backward finite difference of the inferred
    position history.  PINT predicts a bounded velocity increment rather than
    a position increment, giving the transition

        v_{t+1} = v_t + delta_v_t,
        q_{t+1} = q_t + v_{t+1} * dt.

    The predictive variance remains a variance over ``q_{t+1}``, which keeps
    this prior compatible with DDLP's position-posterior KL.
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
        dt=1.0,
    ):
        super().__init__(
            block_size=block_size,
            image_size=image_size,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            max_delta=max_delta,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
        )
        self.dt = float(dt)
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        # Each token contains q_t and the causal finite-difference v_t.
        self.input_projection = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del scale, content, environment_tokens
        self._validate_q_history(q_history)
        velocity = finite_difference_velocity(q_history, self.dt)
        hidden = self.input_projection(
            torch.cat([q_history, velocity], dim=-1)
        )
        hidden = self.transformer(
            hidden.permute(0, 2, 1, 3)
        ).permute(0, 2, 1, 3)
        raw_delta_velocity, raw_logvar = self.output(hidden).chunk(
            2, dim=-1
        )
        delta_velocity = self.max_delta * torch.tanh(raw_delta_velocity)
        velocity_next = velocity + delta_velocity
        mu = q_history + velocity_next * self.dt
        logvar = bounded_logvar_from_raw(
            raw_logvar,
            image_size=self.image_size,
            std_min_px=self.std_min_px,
            std_init_px=self.std_init_px,
            std_max_px=self.std_max_px,
        )
        return {
            "mu": mu,
            "logvar": logvar,
            "velocity": velocity_next,
            "diagnostics": {
                "velocity": velocity,
                "delta_velocity": delta_velocity,
                "velocity_next": velocity_next,
                "position_bound_violation": torch.relu(mu.abs() - 1.0),
            },
        }


class ScaleConditionedNativeDeltaPrior(PositionOnlyNativeDeltaPrior):
    """Native residual position prior conditioned on static 2-D object scale.

    ``scale`` follows DDLP's latent/logit convention and must have shape
    ``[B,K,2]``.  Both spatial scale coordinates are retained; no
    shape-specific scalar summary is constructed.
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
        scale_min=None,
        scale_max=None,
    ):
        super().__init__(
            block_size=block_size,
            image_size=image_size,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            max_delta=max_delta,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
        )
        self.scale_min, self.scale_max = validate_scale_bounds(
            scale_min, scale_max
        )
        self.scale_projection = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.scale_projection[-1].weight)
        nn.init.zeros_(self.scale_projection[-1].bias)

    def _scale_conditioned_hidden(self, q_history, scale):
        self._validate_q_history(q_history)
        if scale is None:
            raise ValueError(
                "ScaleConditionedNativeDeltaPrior requires static scale "
                "logits with shape [B,K,2]"
            )
        expected_scale_shape = (
            q_history.shape[0],
            q_history.shape[2],
            2,
        )
        if scale.ndim != 3 or tuple(scale.shape) != expected_scale_shape:
            raise ValueError(
                "Expected static scale logits [B,K,2] matching q_history, "
                f"got {tuple(scale.shape)} for q_history "
                f"{tuple(q_history.shape)}"
            )
        scale_norm = scale_logits_to_norm(
            scale,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
        )
        position_hidden = self.input_projection(q_history)
        scale_hidden = self.scale_projection(scale_norm).unsqueeze(1)
        return position_hidden + scale_hidden, scale_norm

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del content, environment_tokens
        hidden, scale_norm = self._scale_conditioned_hidden(
            q_history, scale
        )
        return self._predict_from_hidden(
            q_history,
            hidden,
            diagnostics={"scale_norm": scale_norm},
        )


class ScaleContentConditionedNativeDeltaPrior(
    ScaleConditionedNativeDeltaPrior
):
    """Native residual position prior conditioned on static scale and content.

    ``scale`` must contain DDLP scale logits with shape ``[B,K,2]`` and
    ``content`` must contain the slot-aligned static content aggregate with
    shape ``[B,K,content_dim]``.  Both conditioning tensors are broadcast over
    the position-history time dimension before the particle Transformer.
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
        scale_min=None,
        scale_max=None,
        content_dim,
    ):
        super().__init__(
            block_size=block_size,
            image_size=image_size,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            max_delta=max_delta,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
            scale_min=scale_min,
            scale_max=scale_max,
        )
        self.content_dim = int(content_dim)
        if self.content_dim < 1:
            raise ValueError(
                "ScaleContentConditionedNativeDeltaPrior requires "
                "content_dim >= 1"
            )
        self.content_projection = nn.Sequential(
            nn.Linear(self.content_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.content_projection[-1].weight)
        nn.init.zeros_(self.content_projection[-1].bias)

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del environment_tokens
        hidden, scale_norm = self._scale_conditioned_hidden(
            q_history, scale
        )
        if content is None:
            raise ValueError(
                "ScaleContentConditionedNativeDeltaPrior requires static "
                "content with shape [B,K,content_dim]"
            )
        expected_content_shape = (
            q_history.shape[0],
            q_history.shape[2],
            self.content_dim,
        )
        if (
            content.ndim != 3
            or tuple(content.shape) != expected_content_shape
        ):
            raise ValueError(
                "Expected static content [B,K,content_dim] matching "
                f"q_history, got {tuple(content.shape)} for q_history "
                f"{tuple(q_history.shape)} and "
                f"content_dim={self.content_dim}"
            )
        content_hidden = self.content_projection(content).unsqueeze(1)
        return self._predict_from_hidden(
            q_history,
            hidden + content_hidden,
            diagnostics={
                "scale_norm": scale_norm,
                "content_static": content,
            },
        )


class StaticPairAttentionBias(nn.Module):
    """Build bounded per-head static biases for particle-pair attention."""

    def __init__(
        self,
        *,
        attribute_dim,
        hidden_dim,
        n_head,
        symmetric=True,
        max_abs=1.0,
    ):
        super().__init__()
        self.attribute_dim = int(attribute_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_head = int(n_head)
        self.symmetric = bool(symmetric)
        self.max_abs = float(max_abs)
        if self.attribute_dim < 1:
            raise ValueError("attribute_dim must be positive")
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if self.n_head < 1:
            raise ValueError("n_head must be positive")
        if self.max_abs <= 0.0:
            raise ValueError("max_abs must be positive")

        self.network = nn.Sequential(
            nn.Linear(2 * self.attribute_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.n_head),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, attributes):
        if (
            attributes.ndim != 3
            or attributes.shape[-1] != self.attribute_dim
        ):
            raise ValueError(
                "Expected static attributes [B,K,"
                f"{self.attribute_dim}], got "
                f"{tuple(attributes.shape)}"
            )
        particles = attributes.shape[1]
        receiver = attributes[:, :, None, :].expand(
            -1, -1, particles, -1
        )
        sender = attributes[:, None, :, :].expand(
            -1, particles, -1, -1
        )
        if self.symmetric:
            pair_features = torch.cat(
                [
                    receiver + sender,
                    (receiver - sender).abs(),
                ],
                dim=-1,
            )
        else:
            pair_features = torch.cat(
                [receiver, sender],
                dim=-1,
            )
        raw_bias = self.network(pair_features)
        bias = self.max_abs * torch.tanh(raw_bias)
        off_diagonal = (
            ~torch.eye(
                particles,
                device=attributes.device,
                dtype=torch.bool,
            )
        ).view(1, particles, particles, 1)
        bias = bias * off_diagonal.to(dtype=bias.dtype)
        return bias.permute(0, 3, 1, 2).contiguous()


class TemporalPairAttentionBias(nn.Module):
    """Build bounded per-head biases between pairs of attribute tokens.

    The input descriptor is token-wise, ``c[t, i]``.  Consequently the
    returned bias can distinguish both the query time/particle ``(t, i)``
    and key time/particle ``(r, j)``.  As in the static B+ adapter, the
    sum/absolute-difference representation is symmetric under exchanging
    the two complete tokens.  When ``directional_depth_index`` is supplied,
    a second ordered MLP receives ``[c_receiver, c_sender,
    d_receiver-d_sender]``.  Same-particle interactions are left to the
    native temporal attention path.
    """

    def __init__(
        self,
        *,
        attribute_dim,
        hidden_dim,
        n_head,
        symmetric=True,
        max_abs=1.0,
        directional_depth_index=None,
        directional_max_abs=1.0,
    ):
        super().__init__()
        self.attribute_dim = int(attribute_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_head = int(n_head)
        self.symmetric = bool(symmetric)
        self.max_abs = float(max_abs)
        self.directional_depth_index = (
            None
            if directional_depth_index is None
            else int(directional_depth_index)
        )
        self.directional_max_abs = float(directional_max_abs)
        if self.attribute_dim < 1:
            raise ValueError("attribute_dim must be positive")
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if self.n_head < 1:
            raise ValueError("n_head must be positive")
        if self.max_abs <= 0.0:
            raise ValueError("max_abs must be positive")
        if self.directional_depth_index is not None:
            if not 0 <= self.directional_depth_index < self.attribute_dim:
                raise ValueError(
                    "directional_depth_index must identify an attribute "
                    f"dimension, got {self.directional_depth_index} for "
                    f"attribute_dim={self.attribute_dim}"
                )
            if self.directional_max_abs <= 0.0:
                raise ValueError("directional_max_abs must be positive")

        self.network = nn.Sequential(
            nn.Linear(2 * self.attribute_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.n_head),
        )
        # B++ starts as the native B prior and learns the new path gradually.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        if self.directional_depth_index is None:
            self.directional_network = None
        else:
            self.directional_network = nn.Sequential(
                nn.Linear(
                    2 * self.attribute_dim + 1,
                    self.hidden_dim,
                ),
                nn.GELU(),
                nn.Linear(self.hidden_dim, self.n_head),
            )
            nn.init.zeros_(self.directional_network[-1].weight)
            nn.init.zeros_(self.directional_network[-1].bias)

    def forward_components(self, attributes):
        if (
            attributes.ndim != 4
            or attributes.shape[-1] != self.attribute_dim
        ):
            raise ValueError(
                "Expected temporal attributes [B,T,K,"
                f"{self.attribute_dim}], got {tuple(attributes.shape)}"
            )
        particles = attributes.shape[2]
        # Transformer attention is laid out [B,H,K,T,K,T], so build the
        # receiver/sender token grid in that order.
        particle_major = attributes.permute(0, 2, 1, 3)
        receiver = particle_major[:, :, :, None, None, :]
        sender = particle_major[:, None, None, :, :, :]
        if self.symmetric:
            pair_features = torch.cat(
                [
                    receiver + sender,
                    (receiver - sender).abs(),
                ],
                dim=-1,
            )
        else:
            receiver, sender = torch.broadcast_tensors(receiver, sender)
            pair_features = torch.cat([receiver, sender], dim=-1)
        raw_bias = self.network(pair_features)
        symmetric_bias = self.max_abs * torch.tanh(raw_bias)
        if self.directional_network is None:
            directional_bias = torch.zeros_like(symmetric_bias)
        else:
            receiver_full, sender_full = torch.broadcast_tensors(
                receiver, sender
            )
            depth_slice = slice(
                self.directional_depth_index,
                self.directional_depth_index + 1,
            )
            signed_depth_difference = (
                receiver_full[..., depth_slice]
                - sender_full[..., depth_slice]
            )
            directional_features = torch.cat(
                [
                    receiver_full,
                    sender_full,
                    signed_depth_difference,
                ],
                dim=-1,
            )
            directional_bias = self.directional_max_abs * torch.tanh(
                self.directional_network(directional_features)
            )
        off_diagonal = (
            ~torch.eye(
                particles,
                device=attributes.device,
                dtype=torch.bool,
            )
        ).view(1, particles, 1, particles, 1, 1)
        off_diagonal = off_diagonal.to(dtype=symmetric_bias.dtype)
        symmetric_bias = symmetric_bias * off_diagonal
        directional_bias = directional_bias * off_diagonal

        def attention_layout(value):
            return value.permute(0, 5, 1, 2, 3, 4).contiguous()

        symmetric_bias = attention_layout(symmetric_bias)
        directional_bias = attention_layout(directional_bias)
        return (
            symmetric_bias + directional_bias,
            symmetric_bias,
            directional_bias,
        )

    def forward(self, attributes):
        total_bias, _, _ = self.forward_components(attributes)
        return total_bias


class _PairBiasNativeDeltaPrior(PositionOnlyNativeDeltaPrior):
    """Shared q-only residual path with a static particle-pair bias adapter."""

    def __init__(
        self,
        *,
        pair_attribute_dim,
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
        pair_bias_hidden_dim=64,
        pair_bias_symmetric=True,
        pair_bias_max_abs=1.0,
        pair_bias_num_layers=2,
        pair_bias_detach_static=True,
    ):
        super().__init__(
            block_size=block_size,
            image_size=image_size,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            max_delta=max_delta,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
        )
        requested_pair_bias_num_layers = int(pair_bias_num_layers)
        if requested_pair_bias_num_layers < 1:
            raise ValueError(
                "pair_bias_num_layers must be positive, got "
                f"{requested_pair_bias_num_layers}"
            )
        # "Last two blocks" naturally means every block when a compact model
        # has fewer than two. This keeps the default usable in small ablations.
        self.pair_bias_num_layers = min(
            requested_pair_bias_num_layers,
            int(n_layer),
        )
        self.pair_bias_start_layer = (
            int(n_layer) - self.pair_bias_num_layers
        )
        self.pair_bias_detach_static = bool(
            pair_bias_detach_static
        )
        self.pair_bias_encoder = StaticPairAttentionBias(
            attribute_dim=pair_attribute_dim,
            hidden_dim=pair_bias_hidden_dim,
            n_head=n_head,
            symmetric=pair_bias_symmetric,
            max_abs=pair_bias_max_abs,
        )

    @staticmethod
    def _validate_static_attribute(
        value,
        *,
        name,
        q_history,
        feature_dim,
    ):
        if value is None:
            raise ValueError(
                f"{name} pair-bias prior requires static {name} "
                f"with shape [B,K,{feature_dim}]"
            )
        expected = (
            q_history.shape[0],
            q_history.shape[2],
            feature_dim,
        )
        if value.ndim != 3 or tuple(value.shape) != expected:
            raise ValueError(
                f"Expected static {name} [B,K,{feature_dim}] "
                f"matching q_history, got {tuple(value.shape)} "
                f"for q_history {tuple(q_history.shape)}"
            )
        return value

    def _predict_with_pair_bias(
        self,
        q_history,
        attributes,
        diagnostics,
    ):
        pair_attention_bias = self.pair_bias_encoder(attributes)
        pair_diagnostics = {
            **diagnostics,
            "pair_attention_bias": pair_attention_bias,
            "pair_attention_bias_abs_mean": (
                pair_attention_bias.abs().mean()
            ),
            "pair_attention_bias_abs_max": (
                pair_attention_bias.abs().amax()
            ),
        }
        return self._predict_from_hidden(
            q_history,
            self.input_projection(q_history),
            diagnostics=pair_diagnostics,
            particle_attention_bias=pair_attention_bias,
            attention_bias_start_layer=self.pair_bias_start_layer,
        )


class ScalePairBiasNativeDeltaPrior(_PairBiasNativeDeltaPrior):
    """Q-only native delta prior with bounded static scale pair biases."""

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
        scale_min=None,
        scale_max=None,
        pair_bias_hidden_dim=64,
        pair_bias_symmetric=True,
        pair_bias_max_abs=1.0,
        pair_bias_num_layers=2,
        pair_bias_detach_static=True,
    ):
        super().__init__(
            pair_attribute_dim=2,
            block_size=block_size,
            image_size=image_size,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            max_delta=max_delta,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
            pair_bias_hidden_dim=pair_bias_hidden_dim,
            pair_bias_symmetric=pair_bias_symmetric,
            pair_bias_max_abs=pair_bias_max_abs,
            pair_bias_num_layers=pair_bias_num_layers,
            pair_bias_detach_static=pair_bias_detach_static,
        )
        self.scale_min, self.scale_max = validate_scale_bounds(
            scale_min, scale_max
        )

    def _normalized_scale(self, q_history, scale):
        scale = self._validate_static_attribute(
            scale,
            name="scale logits",
            q_history=q_history,
            feature_dim=2,
        )
        return scale_logits_to_norm(
            scale,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
        )

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del content, environment_tokens
        self._validate_q_history(q_history)
        scale_norm = self._normalized_scale(q_history, scale)
        attributes = (
            scale_norm.detach()
            if self.pair_bias_detach_static
            else scale_norm
        )
        return self._predict_with_pair_bias(
            q_history,
            attributes,
            diagnostics={"scale_norm": scale_norm},
        )


class ScaleContentPairBiasNativeDeltaPrior(
    _PairBiasNativeDeltaPrior
):
    """Q-only native delta prior with static scale/content pair biases."""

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
        scale_min=None,
        scale_max=None,
        content_dim,
        pair_bias_hidden_dim=64,
        pair_bias_symmetric=True,
        pair_bias_max_abs=1.0,
        pair_bias_num_layers=2,
        pair_bias_detach_static=True,
        pair_bias_content_norm="layernorm",
    ):
        self.content_dim = int(content_dim)
        if self.content_dim < 1:
            raise ValueError(
                "ScaleContentPairBiasNativeDeltaPrior requires "
                "content_dim >= 1"
            )
        self.pair_bias_content_norm = str(
            pair_bias_content_norm
        ).strip().lower()
        if self.pair_bias_content_norm not in {
            "layernorm",
            "none",
        }:
            raise ValueError(
                "pair_bias_content_norm must be 'layernorm' or "
                f"'none', got {pair_bias_content_norm!r}"
            )
        super().__init__(
            pair_attribute_dim=2 + self.content_dim,
            block_size=block_size,
            image_size=image_size,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            max_delta=max_delta,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
            pair_bias_hidden_dim=pair_bias_hidden_dim,
            pair_bias_symmetric=pair_bias_symmetric,
            pair_bias_max_abs=pair_bias_max_abs,
            pair_bias_num_layers=pair_bias_num_layers,
            pair_bias_detach_static=pair_bias_detach_static,
        )
        self.scale_min, self.scale_max = validate_scale_bounds(
            scale_min, scale_max
        )

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        environment_tokens=None,
    ):
        del environment_tokens
        self._validate_q_history(q_history)
        scale = self._validate_static_attribute(
            scale,
            name="scale logits",
            q_history=q_history,
            feature_dim=2,
        )
        content = self._validate_static_attribute(
            content,
            name="content",
            q_history=q_history,
            feature_dim=self.content_dim,
        )
        scale_norm = scale_logits_to_norm(
            scale,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
        )
        if self.pair_bias_content_norm == "layernorm":
            content_norm = F.layer_norm(
                content,
                (self.content_dim,),
            )
        else:
            content_norm = content
        attributes = torch.cat(
            [scale_norm, content_norm],
            dim=-1,
        )
        if self.pair_bias_detach_static:
            attributes = attributes.detach()
        return self._predict_with_pair_bias(
            q_history,
            attributes,
            diagnostics={
                "scale_norm": scale_norm,
                "content_static": content,
                "content_pair_bias_normalized": content_norm,
            },
        )


class AllForegroundPairBiasNativeDeltaPrior(
    _PairBiasNativeDeltaPrior
):
    """Q-only native-delta prior with an all-foreground pair bias.

    ``pair_attributes`` contains the static, normalized concatenation of
    scale, appearance, depth, and object-on/transparency attributes.  It is
    deliberately assembled outside this module so teacher-forced training
    and autoregressive rollout share exactly the same burn-in summary.
    """

    requires_pair_attributes = True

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
        content_dim,
        pair_bias_hidden_dim=64,
        pair_bias_symmetric=True,
        pair_bias_max_abs=1.0,
        pair_bias_num_layers=2,
        pair_bias_detach_static=True,
        pair_bias_content_norm="layernorm",
    ):
        self.content_dim = int(content_dim)
        if self.content_dim < 1:
            raise ValueError(
                "AllForegroundPairBiasNativeDeltaPrior requires "
                "content_dim >= 1"
            )
        self.pair_attribute_dim = self.content_dim + 4
        self.pair_bias_content_norm = str(
            pair_bias_content_norm
        ).strip().lower()
        if self.pair_bias_content_norm != "layernorm":
            raise ValueError(
                "AllForegroundPairBiasNativeDeltaPrior requires "
                "pair_bias_content_norm='layernorm' because its external "
                "attribute builder uses per-slot layer normalization"
            )
        super().__init__(
            pair_attribute_dim=self.pair_attribute_dim,
            block_size=block_size,
            image_size=image_size,
            hidden_dim=hidden_dim,
            n_head=n_head,
            n_layer=n_layer,
            dropout=dropout,
            max_delta=max_delta,
            std_min_px=std_min_px,
            std_init_px=std_init_px,
            std_max_px=std_max_px,
            pair_bias_hidden_dim=pair_bias_hidden_dim,
            pair_bias_symmetric=pair_bias_symmetric,
            pair_bias_max_abs=pair_bias_max_abs,
            pair_bias_num_layers=pair_bias_num_layers,
            pair_bias_detach_static=pair_bias_detach_static,
        )

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        pair_attributes=None,
        environment_tokens=None,
    ):
        del scale, content, environment_tokens
        self._validate_q_history(q_history)
        attributes = self._validate_static_attribute(
            pair_attributes,
            name="all-foreground attributes",
            q_history=q_history,
            feature_dim=self.pair_attribute_dim,
        )
        if self.pair_bias_detach_static:
            attributes = attributes.detach()
        return self._predict_with_pair_bias(
            q_history,
            attributes,
            diagnostics={
                "pair_attributes_static": attributes,
            },
        )


class TemporalAllForegroundPairBiasNativeDeltaPrior(
    AllForegroundPairBiasNativeDeltaPrior
):
    """B++: native-delta motion with token-wise foreground pair biases.

    ``pair_attributes[b, t, i]`` contains the contemporaneous scale,
    appearance, depth, and presence descriptor for the position token
    ``q_history[b, t, i]``.  The total bias is the sum of the symmetric
    token-pair term and an ordered depth-aware term using the signed
    normalized-depth difference.  Autoregressive sampling must therefore
    alternate one motion step with one attribute step;
    ``ObjectDynamicsDLP.sample`` implements that protocol when it sees the
    marker below.
    """

    requires_temporal_pair_attributes = True
    requires_interleaved_attribute_rollout = True

    def __init__(
        self,
        *,
        pair_bias_hidden_dim=64,
        pair_bias_symmetric=True,
        pair_bias_max_abs=1.0,
        pair_bias_directional_max_abs=1.0,
        **kwargs,
    ):
        super().__init__(
            pair_bias_hidden_dim=pair_bias_hidden_dim,
            pair_bias_symmetric=pair_bias_symmetric,
            pair_bias_max_abs=pair_bias_max_abs,
            **kwargs,
        )
        self.pair_bias_encoder = TemporalPairAttentionBias(
            attribute_dim=self.pair_attribute_dim,
            hidden_dim=pair_bias_hidden_dim,
            n_head=self.transformer.blocks[0].attn.n_head,
            symmetric=pair_bias_symmetric,
            max_abs=pair_bias_max_abs,
            directional_depth_index=2 + self.content_dim,
            directional_max_abs=pair_bias_directional_max_abs,
        )

    def _predict_with_pair_bias(
        self,
        q_history,
        attributes,
        diagnostics,
    ):
        (
            pair_attention_bias,
            symmetric_bias,
            directional_bias,
        ) = self.pair_bias_encoder.forward_components(attributes)
        pair_diagnostics = {
            **diagnostics,
            "pair_attention_bias": pair_attention_bias,
            "pair_attention_bias_symmetric": symmetric_bias,
            "pair_attention_bias_directional_depth": directional_bias,
            "pair_attention_bias_abs_mean": (
                pair_attention_bias.abs().mean()
            ),
            "pair_attention_bias_abs_max": (
                pair_attention_bias.abs().amax()
            ),
        }
        return self._predict_from_hidden(
            q_history,
            self.input_projection(q_history),
            diagnostics=pair_diagnostics,
            particle_attention_bias=pair_attention_bias,
            attention_bias_start_layer=self.pair_bias_start_layer,
        )

    def forward(
        self,
        q_history,
        *,
        scale=None,
        content=None,
        pair_attributes=None,
        environment_tokens=None,
    ):
        del scale, content, environment_tokens
        self._validate_q_history(q_history)
        expected = (
            q_history.shape[0],
            q_history.shape[1],
            q_history.shape[2],
            self.pair_attribute_dim,
        )
        if pair_attributes is None:
            raise ValueError(
                "Temporal all-foreground pair-bias prior requires "
                f"pair_attributes with shape {expected}"
            )
        if (
            pair_attributes.ndim != 4
            or tuple(pair_attributes.shape) != expected
        ):
            raise ValueError(
                "Expected temporal all-foreground attributes "
                f"[B,T,K,{self.pair_attribute_dim}] matching q_history, "
                f"got {tuple(pair_attributes.shape)} for "
                f"q_history {tuple(q_history.shape)}"
            )
        attributes = (
            pair_attributes.detach()
            if self.pair_bias_detach_static
            else pair_attributes
        )
        return self._predict_with_pair_bias(
            q_history,
            attributes,
            diagnostics={
                "pair_attributes_history": attributes,
            },
        )
