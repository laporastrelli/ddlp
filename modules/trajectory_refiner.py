"""One-shot residual refinement for native-delta DDLP trajectories."""

from __future__ import annotations

import math

import torch
from torch import nn


REFINER_MODES = {"causal_one_shot", "bidirectional_one_shot"}


def _sinusoidal_encoding(length, dimension, *, device, dtype):
    positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    frequencies = torch.exp(
        torch.arange(0, dimension, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, dimension))
    )
    encoding = torch.zeros(length, dimension, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(positions * frequencies)
    if dimension > 1:
        encoding[:, 1::2] = torch.cos(
            positions * frequencies[: encoding[:, 1::2].shape[1]]
        )
    return encoding.to(dtype=dtype)


class AxialRefinerBlock(nn.Module):
    """Permutation-equivariant object attention plus temporal attention."""

    def __init__(self, hidden_dim, heads, dropout=0.0):
        super().__init__()
        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.spatial_attention = nn.MultiheadAttention(
            hidden_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_norm = nn.LayerNorm(hidden_dim)
        self.temporal_attention = nn.MultiheadAttention(
            hidden_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ff_norm = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

    def forward(self, tokens, temporal_mask=None):
        if tokens.ndim != 4:
            raise ValueError(
                f"Expected refiner tokens [B,H,K,D], got {tuple(tokens.shape)}"
            )
        batch, horizon, objects, hidden = tokens.shape

        spatial = tokens.reshape(batch * horizon, objects, hidden)
        spatial_input = self.spatial_norm(spatial)
        spatial_update, _ = self.spatial_attention(
            spatial_input,
            spatial_input,
            spatial_input,
            need_weights=False,
        )
        tokens = (spatial + spatial_update).reshape(
            batch, horizon, objects, hidden
        )

        temporal = tokens.transpose(1, 2).reshape(
            batch * objects, horizon, hidden
        )
        temporal_input = self.temporal_norm(temporal)
        temporal_update, _ = self.temporal_attention(
            temporal_input,
            temporal_input,
            temporal_input,
            attn_mask=temporal_mask,
            need_weights=False,
        )
        tokens = (temporal + temporal_update).reshape(
            batch, objects, horizon, hidden
        ).transpose(1, 2)
        return tokens + self.feed_forward(self.ff_norm(tokens))


class TrajectoryResidualRefiner(nn.Module):
    """Shared Stage-C/Stage-D network whose only difference is its time mask."""

    def __init__(
        self,
        input_dim,
        hidden_dim=256,
        layers=4,
        heads=8,
        mode="causal_one_shot",
        dropout=0.0,
    ):
        super().__init__()
        mode = str(mode).strip().lower()
        if mode not in REFINER_MODES:
            raise ValueError(
                f"Unknown refiner mode {mode!r}; expected {sorted(REFINER_MODES)}"
            )
        if int(hidden_dim) % int(heads) != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        if int(layers) < 1:
            raise ValueError("layers must be positive")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.layers = int(layers)
        self.heads = int(heads)
        self.mode = mode
        self.dropout = float(dropout)

        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.input_norm = nn.LayerNorm(self.hidden_dim)
        self.blocks = nn.ModuleList(
            [
                AxialRefinerBlock(
                    self.hidden_dim,
                    self.heads,
                    dropout=self.dropout,
                )
                for _ in range(self.layers)
            ]
        )
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.residual_head = nn.Linear(self.hidden_dim, 2)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    @property
    def architecture(self):
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "layers": self.layers,
            "heads": self.heads,
            "mode": self.mode,
            "dropout": self.dropout,
        }

    def _temporal_mask(self, horizon, device):
        if self.mode == "bidirectional_one_shot":
            return None
        return torch.triu(
            torch.ones(horizon, horizon, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(self, features):
        if features.ndim != 4 or features.shape[-1] != self.input_dim:
            raise ValueError(
                "Expected features [B,H,K,input_dim], got "
                f"{tuple(features.shape)} for input_dim={self.input_dim}"
            )
        horizon = int(features.shape[1])
        tokens = self.input_projection(features)
        tokens = self.input_norm(
            tokens
            + _sinusoidal_encoding(
                horizon,
                self.hidden_dim,
                device=tokens.device,
                dtype=tokens.dtype,
            )[None, :, None, :]
        )
        temporal_mask = self._temporal_mask(horizon, tokens.device)
        for block in self.blocks:
            tokens = block(tokens, temporal_mask=temporal_mask)
        return self.residual_head(self.output_norm(tokens))


def build_refiner_from_checkpoint(checkpoint, *, mode=None):
    architecture = dict(checkpoint["refiner_architecture"])
    if mode is not None:
        architecture["mode"] = mode
    refiner = TrajectoryResidualRefiner(**architecture)
    refiner.load_state_dict(checkpoint["refiner_state_dict"])
    return refiner
