import math

import torch


def validate_pixel_std_bounds(std_min_px, std_init_px, std_max_px):
    std_min_px = float(std_min_px)
    std_init_px = float(std_init_px)
    std_max_px = float(std_max_px)
    if not (0.0 < std_min_px < std_init_px < std_max_px):
        raise ValueError(
            "Expected 0 < std_min_px < std_init_px < std_max_px, got "
            f"{std_min_px}, {std_init_px}, {std_max_px}"
        )
    return std_min_px, std_init_px, std_max_px


def pixel_std_to_latent_logvar(std_px, image_size):
    if int(image_size) <= 1:
        raise ValueError(f"image_size must be greater than one, got {image_size}")
    std_latent = 2.0 * float(std_px) / float(int(image_size) - 1)
    return 2.0 * math.log(std_latent)


def bounded_logvar_parameters(image_size, std_min_px, std_init_px, std_max_px):
    std_min_px, std_init_px, std_max_px = validate_pixel_std_bounds(
        std_min_px, std_init_px, std_max_px
    )
    logvar_min = pixel_std_to_latent_logvar(std_min_px, image_size)
    logvar_init = pixel_std_to_latent_logvar(std_init_px, image_size)
    logvar_max = pixel_std_to_latent_logvar(std_max_px, image_size)
    init_fraction = (logvar_init - logvar_min) / (logvar_max - logvar_min)
    init_fraction = min(max(init_fraction, 1e-6), 1.0 - 1e-6)
    raw_bias = math.log(init_fraction / (1.0 - init_fraction))
    return logvar_min, logvar_init, logvar_max, raw_bias


def bounded_logvar_from_raw(
    raw_logvar,
    *,
    image_size,
    std_min_px,
    std_init_px,
    std_max_px,
):
    logvar_min, _, logvar_max, raw_bias = bounded_logvar_parameters(
        image_size, std_min_px, std_init_px, std_max_px
    )
    return logvar_min + (logvar_max - logvar_min) * torch.sigmoid(
        raw_logvar + raw_bias
    )
