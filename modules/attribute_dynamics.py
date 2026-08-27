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
        history_length=None,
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
        self.use_depth = bool(use_depth)
        self.use_transparency = bool(use_transparency)
        self.use_scale = bool(use_scale)
        self.history_length = (
            self.block_size
            if history_length is None
            else int(history_length)
        )
        if self.history_length not in {1, self.block_size}:
            raise ValueError(
                "history_length currently supports first-order (1) or the "
                f"full context ({self.block_size}); got "
                f"{self.history_length}"
            )
        self.predict_all_native = self.mode == "all_native"

    @property
    def predicted_fields(self):
        fields = {"features", "background"}
        if not self.predict_all_native:
            return fields
        if self.use_scale:
            fields.add("scale")
        if self.use_depth:
            fields.add("depth")
        if self.use_transparency:
            fields.add("presence")
        return fields

    def forward(
        self,
        q,
        scale,
        obj_on,
        depth,
        features,
        background,
    ):
        inputs = (q, scale, obj_on, depth, features, background)
        sequence_length = q.shape[1]
        if self.history_length == 1 and sequence_length > 1:
            # Predict every t + 1 from t alone. Folding time into the batch
            # retains cross-particle attention but prevents temporal attention.
            batch_size = q.shape[0]

            def fold_time(value):
                return value.reshape(
                    batch_size * sequence_length,
                    1,
                    *value.shape[2:],
                )

            output = self.core(*(fold_time(value) for value in inputs))
            output = {
                key: (
                    None
                    if value is None
                    else value.reshape(
                        batch_size,
                        sequence_length,
                        *value.shape[2:],
                    )
                )
                for key, value in output.items()
            }
        else:
            output = self.core(*inputs)
        if not self.predict_all_native or not self.use_scale:
            output["mu_scale"] = None
            output["logvar_scale"] = None
        if not self.predict_all_native or not self.use_depth:
            output["mu_depth"] = None
            output["logvar_depth"] = None
        if not self.predict_all_native or not self.use_transparency:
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
            start = max(0, end - self.history_length)
            # The motion prior has already generated q[:, end]. Align each
            # attribute-history token at r with target position q[:, r + 1],
            # so the final output conditions on the contemporaneous m_end.
            output = self.forward(
                q[:, start + 1 : end + 1],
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
                if self.use_scale:
                    mu_scale = output["mu_scale"][:, -1:]
                    logvar_scale = output["logvar_scale"][:, -1:]
                    next_scale = self._sample_gaussian(
                        mu_scale, logvar_scale, deterministic
                    )
                else:
                    next_scale = scale[:, -1:]
                if self.use_depth:
                    mu_depth = output["mu_depth"][:, -1:]
                    logvar_depth = output["logvar_depth"][:, -1:]
                    next_depth = self._sample_gaussian(
                        mu_depth, logvar_depth, deterministic
                    )
                else:
                    next_depth = torch.zeros_like(depth[:, -1:])
                if self.use_transparency:
                    alpha = output["obj_on_a"][:, -1:].clamp_min(1e-5)
                    beta = output["obj_on_b"][:, -1:].clamp_min(1e-5)
                    next_obj_on = (
                        alpha / (alpha + beta)
                        if deterministic
                        else Beta(alpha, beta).sample()
                    )
                else:
                    next_obj_on = torch.ones_like(obj_on[:, -1:])
            else:
                next_scale = scale[:, -1:]
                next_depth = (
                    depth[:, -1:]
                    if self.use_depth
                    else torch.zeros_like(depth[:, -1:])
                )
                next_obj_on = (
                    obj_on[:, -1:]
                    if self.use_transparency
                    else torch.ones_like(obj_on[:, -1:])
                )

            features = torch.cat([features, next_features], dim=1)
            background = torch.cat(
                [background, next_background], dim=1
            )
            scale = torch.cat([scale, next_scale], dim=1)
            depth = torch.cat([depth, next_depth], dim=1)
            obj_on = torch.cat([obj_on, next_obj_on], dim=1)
        return scale, obj_on, depth, features, background
