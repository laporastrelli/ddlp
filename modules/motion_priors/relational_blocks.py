import math

import torch
import torch.nn as nn

from utils.variance_utils import bounded_logvar_from_raw


class PairFeatureEncoder(nn.Module):
    def __init__(self, input_dim, edge_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, edge_dim),
            nn.GELU(),
            nn.Linear(edge_dim, edge_dim),
            nn.GELU(),
        )

    def forward(self, pair_features):
        return self.net(pair_features)


class EdgeConditionedTransformerBlock(nn.Module):
    """Multi-head node attention with edge-conditioned logits and values."""

    def __init__(
        self,
        hidden_dim,
        edge_dim,
        n_head,
        *,
        dropout=0.0,
        aggregation="gated_sum",
    ):
        super().__init__()
        if hidden_dim % n_head:
            raise ValueError("hidden_dim must be divisible by n_head")
        if aggregation not in {"gated_sum", "normalized_gated"}:
            raise ValueError(f"Unknown edge aggregation: {aggregation}")
        self.hidden_dim = int(hidden_dim)
        self.n_head = int(n_head)
        self.head_dim = self.hidden_dim // self.n_head
        self.aggregation = aggregation

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Linear(edge_dim, n_head)
        self.edge_value = nn.Linear(edge_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, nodes, edges, pair_mask=None):
        # nodes [B,T,K,D], edges [B,T,K,K,E]
        batch, time, particles, _ = nodes.shape
        x = self.norm1(nodes)
        q = self.q_proj(x).view(
            batch, time, particles, self.n_head, self.head_dim
        )
        k = self.k_proj(x).view(
            batch, time, particles, self.n_head, self.head_dim
        )
        v = self.v_proj(x).view(
            batch, time, particles, self.n_head, self.head_dim
        )

        logits = torch.einsum("btihd,btjhd->btijh", q, k)
        logits = logits / math.sqrt(self.head_dim)
        logits = logits + self.edge_bias(edges)
        gates = torch.sigmoid(logits)

        edge_values = self.edge_value(edges).view(
            batch,
            time,
            particles,
            particles,
            self.n_head,
            self.head_dim,
        )
        source_values = v[:, :, None].expand(
            -1, -1, particles, -1, -1, -1
        )
        messages = gates[..., None] * (source_values + edge_values)

        if pair_mask is None:
            pair_mask = ~torch.eye(
                particles, dtype=torch.bool, device=nodes.device
            )
        mask = pair_mask.view(1, 1, particles, particles, 1)
        gates = gates * mask
        messages = messages * mask[..., None]

        aggregated = messages.sum(dim=3)
        if self.aggregation == "normalized_gated":
            denominator = gates.sum(dim=3).clamp_min(1e-6)[..., None]
            aggregated = aggregated / denominator

        aggregated = aggregated.reshape(batch, time, particles, self.hidden_dim)
        nodes = nodes + self.dropout(self.out_proj(aggregated))
        nodes = nodes + self.ffn(self.norm2(nodes))
        return nodes, gates


class TemporalParticleTransformer(nn.Module):
    """Causal temporal attention applied independently to tracked slots."""

    def __init__(
        self,
        hidden_dim,
        n_head,
        block_size,
        *,
        dropout=0.0,
    ):
        super().__init__()
        self.block_size = int(block_size)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.block_size, hidden_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_head,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, nodes):
        batch, time, particles, hidden = nodes.shape
        if time > self.block_size:
            raise ValueError(
                f"time={time} exceeds block_size={self.block_size}"
            )
        sequence = nodes.permute(0, 2, 1, 3).reshape(
            batch * particles, time, hidden
        )
        sequence = sequence + self.position_embedding[:, :time]
        causal_mask = torch.triu(
            torch.ones(time, time, dtype=torch.bool, device=nodes.device),
            diagonal=1,
        )
        sequence = self.transformer(sequence, mask=causal_mask)
        sequence = self.norm(sequence)
        return sequence.view(batch, particles, time, hidden).permute(0, 2, 1, 3)


class SpatialTemporalInteractionLayer(nn.Module):
    def __init__(
        self,
        hidden_dim,
        edge_dim,
        n_head,
        block_size,
        *,
        dropout=0.0,
        aggregation="gated_sum",
    ):
        super().__init__()
        self.spatial = EdgeConditionedTransformerBlock(
            hidden_dim,
            edge_dim,
            n_head,
            dropout=dropout,
            aggregation=aggregation,
        )
        self.temporal = TemporalParticleTransformer(
            hidden_dim,
            n_head,
            block_size,
            dropout=dropout,
        )

    def forward(self, nodes, edges, pair_mask=None):
        nodes, gates = self.spatial(nodes, edges, pair_mask=pair_mask)
        nodes = self.temporal(nodes)
        return nodes, gates


class VectorOutputHead(nn.Module):
    def __init__(self, hidden_dim, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, hidden):
        return self.net(hidden)


class GaussianPositionHead(nn.Module):
    def __init__(
        self,
        hidden_dim,
        *,
        image_size,
        std_min_px=0.1,
        std_init_px=0.5,
        std_max_px=4.0,
    ):
        super().__init__()
        self.raw_logvar = VectorOutputHead(hidden_dim, output_dim=2)
        self.image_size = int(image_size)
        self.std_min_px = float(std_min_px)
        self.std_init_px = float(std_init_px)
        self.std_max_px = float(std_max_px)

    def forward(self, hidden):
        return bounded_logvar_from_raw(
            self.raw_logvar(hidden),
            image_size=self.image_size,
            std_min_px=self.std_min_px,
            std_init_px=self.std_init_px,
            std_max_px=self.std_max_px,
        )
