import torch
import torch.nn as nn

from .base import coordinate_scale


class StaticGeometryAdapter(nn.Module):
    """Convert a static DDLP scale latent to an approximate pixel radius."""

    def __init__(self, image_size, fixed_scale_value=0.25):
        super().__init__()
        self.image_size = int(image_size)
        self.fixed_scale_value = float(fixed_scale_value)

    def forward(self, scale, *, batch_size, n_particles, device, dtype):
        if scale is None:
            radius_norm = torch.full(
                (batch_size, n_particles, 1),
                self.fixed_scale_value / 2.0,
                device=device,
                dtype=dtype,
            )
        else:
            if scale.ndim == 4:
                scale = scale.mean(dim=1)
            if scale.ndim != 3:
                raise ValueError(
                    f"Expected scale [B,K,2] or [B,T,K,2], got {tuple(scale.shape)}"
                )
            # DDLP represents scale as logits in the dynamics path.
            scale_norm = torch.sigmoid(scale)
            radius_norm = 0.25 * scale_norm.mean(dim=-1, keepdim=True)
        return radius_norm * coordinate_scale(self.image_size)
