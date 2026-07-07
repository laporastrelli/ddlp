import torch
import torch.nn as nn
from torch.distributions import Beta

from modules.dynamics_modules import DynamicsDLP
from utils.util_func import reparameterize


def normalize_attribute_prior_type(value):
    if value is None:
        return "static_broadcast"
    value = str(value).strip().lower()
    aliases = {
        "none": "static_broadcast",
        "static": "static_broadcast",
        "static_broadcast": "static_broadcast",
        "all": "all_native",
        "all_native": "all_native",
        "legacy_all": "all_native",
        "content_background": "content_background",
        "content_bg": "content_background",
        "cb": "content_background",
    }
    if value not in aliases:
        raise ValueError(f"Unknown attribute prior type: {value}")
    return aliases[value]


class AttributeDynamicsDLP(nn.Module):
    """Legacy attribute dynamics conditioned on an externally supplied q path.

    The wrapped DynamicsDLP position head is intentionally ignored. Position is
    always supplied by the selected factorized motion prior.
    """

    def __init__(
        self,
        features_dim,
        bg_features_dim,
        hidden_dim,
        projection_dim,
        *,
        mode,
        n_head,
        n_layer,
        block_size,
        dropout=0.0,
        positional_bias=True,
        max_particles=None,
        use_depth=True,
        use_transparency=True,
        use_scale=True,
        fixed_scale_value=None,
    ):
        super().__init__()
        self.mode = normalize_attribute_prior_type(mode)
        if self.mode == "static_broadcast":
            raise ValueError(
                "AttributeDynamicsDLP should not be built for static_broadcast"
            )
        self.core = DynamicsDLP(
            features_dim,
            bg_features_dim,
            hidden_dim=hidden_dim,
            projection_dim=projection_dim,
            n_head=n_head,
            n_layer=n_layer,
            block_size=block_size,
            dropout=dropout,
            predict_delta=True,
            positional_bias=positional_bias,
            max_particles=max_particles,
            use_depth=use_depth,
            use_transparency=use_transparency,
            use_scale=use_scale,
            fixed_scale_value=fixed_scale_value,
        )
        self.block_size = int(block_size)
        self.predict_all_native = self.mode == "all_native"

    @property
    def predicted_fields(self):
        if self.predict_all_native:
            return {
                "features",
                "background",
                "scale",
                "depth",
                "presence",
            }
        return {"features", "background"}

    def forward(
        self,
        q,
        scale,
        obj_on,
        depth,
        features,
        background,
    ):
        output = self.core(q, scale, obj_on, depth, features, background)
        if not self.predict_all_native:
            output["mu_scale"] = None
            output["logvar_scale"] = None
            output["mu_depth"] = None
            output["logvar_depth"] = None
            output["obj_on_a"] = None
            output["obj_on_b"] = None
        return output

    @staticmethod
    def _sample_gaussian(mu, logvar, deterministic):
        return mu if deterministic else reparameterize(mu, logvar)

    def sample_with_positions(
        self,
        q,
        scale,
        obj_on,
        depth,
        features,
        background,
        *,
        steps,
        deterministic,
    ):
        context_length = q.shape[1] - int(steps)
        if context_length < 1:
            raise ValueError("q must include conditioning positions")
        for step in range(int(steps)):
            end = context_length + step
            start = max(0, end - self.block_size)
            output = self.forward(
                q[:, start:end],
                scale[:, start:end],
                obj_on[:, start:end],
                depth[:, start:end],
                features[:, start:end],
                background[:, start:end],
            )
            mu_features = output["mu_features"][:, -1:]
            logvar_features = output["logvar_features"][:, -1:]
            next_features = self._sample_gaussian(
                mu_features, logvar_features, deterministic
            )
            mu_background = output["mu_bg_features"][:, -1:]
            logvar_background = output["logvar_bg_features"][:, -1:]
            next_background = self._sample_gaussian(
                mu_background, logvar_background, deterministic
            )

            if self.predict_all_native:
                mu_scale = output["mu_scale"][:, -1:]
                logvar_scale = output["logvar_scale"][:, -1:]
                next_scale = self._sample_gaussian(
                    mu_scale, logvar_scale, deterministic
                )
                mu_depth = output["mu_depth"][:, -1:]
                logvar_depth = output["logvar_depth"][:, -1:]
                next_depth = self._sample_gaussian(
                    mu_depth, logvar_depth, deterministic
                )
                alpha = output["obj_on_a"][:, -1:].clamp_min(1e-5)
                beta = output["obj_on_b"][:, -1:].clamp_min(1e-5)
                next_obj_on = (
                    alpha / (alpha + beta)
                    if deterministic
                    else Beta(alpha, beta).sample()
                )
            else:
                next_scale = scale[:, -1:]
                next_depth = depth[:, -1:]
                next_obj_on = obj_on[:, -1:]

            features = torch.cat([features, next_features], dim=1)
            background = torch.cat(
                [background, next_background], dim=1
            )
            scale = torch.cat([scale, next_scale], dim=1)
            depth = torch.cat([depth, next_depth], dim=1)
            obj_on = torch.cat([obj_on, next_obj_on], dim=1)
        return scale, obj_on, depth, features, background
