"""
Shared scale-latent conversion helpers.
"""

import math

import torch


def validate_scale_bounds(scale_min=None, scale_max=None):
    if (scale_min is None) != (scale_max is None):
        raise ValueError("scale_min and scale_max must be configured together")
    if scale_min is None:
        return None, None
    scale_min = float(scale_min)
    scale_max = float(scale_max)
    if not (0.0 < scale_min < scale_max < 1.0):
        raise ValueError(
            f"Expected 0 < scale_min < scale_max < 1, got scale_min={scale_min}, scale_max={scale_max}"
        )
    return scale_min, scale_max


def scale_logits_to_norm(scale_logits, scale_min=None, scale_max=None):
    scale_min, scale_max = validate_scale_bounds(scale_min, scale_max)
    scale_norm = torch.sigmoid(scale_logits)
    if scale_min is None:
        return scale_norm
    return scale_min + (scale_max - scale_min) * scale_norm


def norm_scale_to_logits(scale_value, scale_min=None, scale_max=None, eps=1e-6):
    scale_min, scale_max = validate_scale_bounds(scale_min, scale_max)
    if torch.is_tensor(scale_value):
        if scale_min is not None:
            scale_value = (scale_value - scale_min) / (scale_max - scale_min)
        scale_value = scale_value.clamp(eps, 1.0 - eps)
        return torch.log(scale_value / (1.0 - scale_value))
    if scale_min is not None:
        scale_value = (float(scale_value) - scale_min) / (scale_max - scale_min)
    scale_value = min(max(float(scale_value), eps), 1.0 - eps)
    return math.log(scale_value / (1.0 - scale_value))


def normalize_scale_for_spatial_transform(
    z_scale,
    *,
    scale_min=None,
    scale_max=None,
    scale_normalized=False,
):
    if scale_normalized:
        return z_scale
    return scale_logits_to_norm(z_scale, scale_min=scale_min, scale_max=scale_max)
