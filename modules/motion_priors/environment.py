import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import coordinate_scale


class StaticEnvironmentEncoder(nn.Module):
    """Encode burn-in background evidence into spatial environment tokens."""

    def __init__(self, cdim=3, token_dim=64, grid_size=8, image_size=64):
        super().__init__()
        self.grid_size = int(grid_size)
        self.image_size = int(image_size)
        self.encoder = nn.Sequential(
            nn.Conv2d(cdim + 2, 32, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, token_dim, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, frames, background_masks=None):
        if frames.ndim != 5:
            raise ValueError("frames must have shape [B,T,C,H,W]")
        burnin = frames
        if background_masks is not None:
            if background_masks.ndim == 4:
                background_masks = background_masks.unsqueeze(2)
            burnin = burnin * background_masks
        image = burnin.mean(dim=1)
        batch, _, height, width = image.shape
        y = torch.linspace(
            -1.0, 1.0, height, device=image.device, dtype=image.dtype
        )
        x = torch.linspace(
            -1.0, 1.0, width, device=image.device, dtype=image.dtype
        )
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        coordinates = torch.stack([yy, xx], dim=0)[None].expand(
            batch, -1, -1, -1
        )
        features = self.encoder(torch.cat([image, coordinates], dim=1))
        features = F.adaptive_avg_pool2d(
            features, (self.grid_size, self.grid_size)
        )
        tokens = features.flatten(2).transpose(1, 2)

        grid = F.adaptive_avg_pool2d(
            coordinates, (self.grid_size, self.grid_size)
        )
        grid = grid.flatten(2).transpose(1, 2)
        grid = grid * coordinate_scale(self.image_size)
        return {"features": tokens, "coordinates_px": grid}


class EnvironmentCrossTransformer(nn.Module):
    def __init__(
        self,
        object_dim,
        environment_dim,
        hidden_dim,
        n_head,
        use_velocity_features=True,
        use_scale_features=True,
    ):
        super().__init__()
        if hidden_dim % n_head:
            raise ValueError("hidden_dim must be divisible by n_head")
        self.n_head = int(n_head)
        self.head_dim = hidden_dim // self.n_head
        self.use_velocity_features = bool(use_velocity_features)
        self.use_scale_features = bool(use_scale_features)
        object_state_dim = int(object_dim)
        if self.use_velocity_features:
            object_state_dim += 2
        if self.use_scale_features:
            object_state_dim += 1
        edge_dim = 3 + int(self.use_scale_features)
        self.object_state = nn.Linear(object_state_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(environment_dim, hidden_dim)
        self.value = nn.Linear(environment_dim, hidden_dim)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_head),
        )
        self.edge_value = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(
        self,
        object_hidden,
        position_px,
        velocity_px,
        radius_px,
        environment_tokens,
    ):
        if environment_tokens is None:
            return torch.zeros_like(position_px)
        if self.use_velocity_features and velocity_px is None:
            raise ValueError(
                "velocity_px is required when environment velocity "
                "features are enabled"
            )
        if self.use_scale_features and radius_px is None:
            raise ValueError(
                "radius_px is required when environment scale features "
                "are enabled"
            )
        env = environment_tokens["features"]
        coordinates = environment_tokens["coordinates_px"]
        batch, time, particles, _ = object_hidden.shape
        env_count = env.shape[1]

        radius = None
        object_state_features = [object_hidden]
        if self.use_velocity_features:
            object_state_features.append(velocity_px)
        if self.use_scale_features:
            radius = radius_px[:, None].expand(-1, time, -1, -1)
            object_state_features.append(radius)
        object_state = torch.cat(object_state_features, dim=-1)
        object_state = self.object_state(object_state)
        query = self.query(object_state).view(
            batch, time, particles, self.n_head, self.head_dim
        )
        key = self.key(env).view(
            batch, env_count, self.n_head, self.head_dim
        )
        value = self.value(env).view(
            batch, env_count, self.n_head, self.head_dim
        )

        relative = (
            coordinates[:, None, None]
            - position_px[:, :, :, None]
        )
        distance = relative.square().sum(-1, keepdim=True).add(1e-8).sqrt()
        edge_features = [relative, distance]
        if self.use_scale_features:
            radius_edge = radius[:, :, :, None].expand(
                -1, -1, -1, env_count, -1
            )
            edge_features.append(radius_edge)
        edge = torch.cat(edge_features, dim=-1)
        logits = torch.einsum("btihd,bnhd->btinh", query, key)
        logits = logits / math.sqrt(self.head_dim)
        logits = logits + self.edge_bias(edge)
        gate = torch.sigmoid(logits)

        env_value = value[:, None, None].expand(
            -1, time, particles, -1, -1, -1
        )
        edge_value = self.edge_value(edge).view(
            batch,
            time,
            particles,
            env_count,
            self.n_head,
            self.head_dim,
        )
        message = gate[..., None] * (env_value + edge_value)
        aggregated = message.sum(dim=3).reshape(
            batch, time, particles, -1
        )
        return self.output(aggregated)
