#!/usr/bin/env python3
"""Synthetic Stage-0 unit tests for crop and decoder translation equivariance."""

import argparse
import os
import sys
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models import ObjectDynamicsDLP  # noqa: E402
from utils.util_func import spatial_transform  # noqa: E402


def parse_deltas(deltas_px: str) -> List[Tuple[int, int]]:
    out = []
    for tok in deltas_px.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        dx_s, dy_s = [x.strip() for x in tok.split(",")]
        out.append((int(dx_s), int(dy_s)))
    if not out:
        raise ValueError("No deltas were parsed.")
    return out


def delta_px_to_norm_yx(dx_px: int, dy_px: int, h: int, w: int) -> torch.Tensor:
    # align_corners=True
    dx_norm = 2.0 * float(dx_px) / float(w - 1)
    dy_norm = 2.0 * float(dy_px) / float(h - 1)
    return torch.tensor([dy_norm, dx_norm], dtype=torch.float32)


def translate_pixels(x: torch.Tensor, dx_px: int, dy_px: int) -> torch.Tensor:
    b, c, h, w = x.shape
    theta = torch.zeros((b, 2, 3), dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    # affine_grid/grid_sample uses inverse warping; negate signs so positive
    # dx/dy moves visible content right/down in image space.
    theta[:, 0, 2] = -2.0 * float(dx_px) / float(w - 1)
    theta[:, 1, 2] = -2.0 * float(dy_px) / float(h - 1)
    grid = F.affine_grid(theta, x.shape, align_corners=True)
    return F.grid_sample(
        x,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


def decode_gaussians(
    q_yx: torch.Tensor,
    colors_rgb: torch.Tensor,
    h: int,
    w: int,
    sigma_px: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    q_yx: [B, K, 2] in normalized coordinates [-1, 1], order [y, x].
    colors_rgb: [K, 3] in [0, 1].
    Returns:
      rgb: [B, 3, H, W]
      alpha_per_obj: [B, K, H, W]
    """
    b, k, _ = q_yx.shape
    y_lin = torch.linspace(-1.0, 1.0, h, device=q_yx.device)
    x_lin = torch.linspace(-1.0, 1.0, w, device=q_yx.device)
    yy, xx = torch.meshgrid(y_lin, x_lin, indexing="ij")
    yy = yy[None, None]
    xx = xx[None, None]

    qy = q_yx[..., 0][:, :, None, None]
    qx = q_yx[..., 1][:, :, None, None]

    sigma_y = 2.0 * sigma_px / float(max(1, h - 1))
    sigma_x = 2.0 * sigma_px / float(max(1, w - 1))
    dist2 = ((yy - qy) / sigma_y) ** 2 + ((xx - qx) / sigma_x) ** 2
    alpha = torch.exp(-0.5 * dist2)  # [B, K, H, W]
    alpha = alpha.clamp(0.0, 1.0)

    colors = colors_rgb[None, :, :, None, None]  # [1, K, 3, 1, 1]
    rgb_per_obj = alpha[:, :, None] * colors  # [B, K, 3, H, W]
    rgb = rgb_per_obj.sum(dim=1).clamp(0.0, 1.0)
    return rgb, alpha


def crop_patches(x: torch.Tensor, q_yx: torch.Tensor, patch_size: int) -> torch.Tensor:
    b, c, h, w = x.shape
    k = q_yx.shape[1]
    x_rep = x.unsqueeze(1).repeat(1, k, 1, 1, 1).view(-1, c, h, w)
    z_pos = q_yx.reshape(-1, 2)
    z_scale = (float(patch_size) / float(h)) * torch.ones_like(z_pos)
    out_dims = (b * k, c, patch_size, patch_size)
    crops = spatial_transform(x_rep, z_pos, z_scale, out_dims, inverse=False)
    return crops.view(b, k, c, patch_size, patch_size)


def centroid_from_alpha(alpha: torch.Tensor) -> torch.Tensor:
    # alpha: [B, K, H, W]
    b, k, h, w = alpha.shape
    y_grid = torch.arange(h, device=alpha.device, dtype=alpha.dtype)[None, None, :, None]
    x_grid = torch.arange(w, device=alpha.device, dtype=alpha.dtype)[None, None, None, :]
    mass = alpha.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-8)
    cy = (alpha * y_grid).sum(dim=(-1, -2), keepdim=True) / mass
    cx = (alpha * x_grid).sum(dim=(-1, -2), keepdim=True) / mass
    return torch.cat([cx, cy], dim=-1).squeeze(-2).squeeze(-2)  # [B, K, 2] as [x, y]


def run_crop_test(args: argparse.Namespace, q_yx: torch.Tensor, rgb: torch.Tensor) -> None:
    print("\n[CROP EQUIVARIANCE]")
    base_crops = crop_patches(rgb, q_yx, patch_size=args.patch_size)
    for dx, dy in parse_deltas(args.deltas_px):
        delta_norm = delta_px_to_norm_yx(dx, dy, args.height, args.width).to(q_yx.device)
        q_shift = q_yx + delta_norm[None, None]
        rgb_shift = translate_pixels(rgb, dx, dy)
        crops_shift = crop_patches(rgb_shift, q_shift, patch_size=args.patch_size)
        e_crop_l1 = torch.mean(torch.abs(crops_shift - base_crops)).item()
        e_crop_mse = torch.mean((crops_shift - base_crops) ** 2).item()
        print(
            f"  delta=({dx:+d},{dy:+d}) "
            f"E_crop_L1={e_crop_l1:.8f} E_crop_MSE={e_crop_mse:.8f}"
        )


def run_decoder_test(args: argparse.Namespace, q_yx: torch.Tensor, colors_rgb: torch.Tensor) -> None:
    print("\n[DECODER EQUIVARIANCE]")
    rgb0, alpha0 = decode_gaussians(
        q_yx, colors_rgb=colors_rgb, h=args.height, w=args.width, sigma_px=args.sigma_px
    )
    centroid0 = centroid_from_alpha(alpha0)
    for dx, dy in parse_deltas(args.deltas_px):
        delta_norm = delta_px_to_norm_yx(dx, dy, args.height, args.width).to(q_yx.device)
        q_shift = q_yx + delta_norm[None, None]
        rgb_delta, alpha_delta = decode_gaussians(
            q_shift, colors_rgb=colors_rgb, h=args.height, w=args.width, sigma_px=args.sigma_px
        )
        rgb_ref = translate_pixels(rgb0, dx, dy)

        e_dec_l1 = torch.mean(torch.abs(rgb_delta - rgb_ref)).item()
        e_dec_mse = torch.mean((rgb_delta - rgb_ref) ** 2).item()

        centroid_delta = centroid_from_alpha(alpha_delta)
        centroid_err = centroid_delta - centroid0 - torch.tensor(
            [float(dx), float(dy)], device=centroid_delta.device, dtype=centroid_delta.dtype
        )[None, None]
        centroid_err_abs = centroid_err.abs()
        cmax = float(centroid_err_abs.max().item())
        cmean = float(centroid_err_abs.mean().item())

        print(
            f"  delta=({dx:+d},{dy:+d}) "
            f"E_dec_L1={e_dec_l1:.8f} E_dec_MSE={e_dec_mse:.8f} "
            f"centroid_err_mean={cmean:.6f}px centroid_err_max={cmax:.6f}px"
        )


class FixedObjectDecoder(nn.Module):
    def __init__(self, patch_rgba: torch.Tensor):
        super().__init__()
        self.register_buffer("patch_rgba", patch_rgba)

    def forward(self, z_features: torch.Tensor) -> torch.Tensor:
        b = z_features.shape[0]
        return self.patch_rgba.unsqueeze(0).expand(b, -1, -1, -1)


def make_non_degenerate_rgba_patch(patch_size: int) -> torch.Tensor:
    y_lin = torch.linspace(-1.0, 1.0, patch_size)
    x_lin = torch.linspace(-1.0, 1.0, patch_size)
    yy, xx = torch.meshgrid(y_lin, x_lin, indexing="ij")
    alpha = torch.exp(-0.5 * (xx ** 2 + yy ** 2) / (0.33 ** 2)).clamp(0.0, 1.0)
    rgb_r = ((xx + 1.0) * 0.5).clamp(0.0, 1.0)
    rgb_g = ((yy + 1.0) * 0.5).clamp(0.0, 1.0)
    rgb_b = (1.0 - 0.5 * (rgb_r + rgb_g)).clamp(0.0, 1.0)
    return torch.stack([alpha, rgb_r, rgb_g, rgb_b], dim=0)


def run_model_decoder_test(args: argparse.Namespace, q_yx: torch.Tensor) -> None:
    print("\n[MODEL DECODER EQUIVARIANCE]")
    device = torch.device("cpu")
    model = ObjectDynamicsDLP(
        cdim=3,
        enc_channels=(16, 32, 64),
        prior_channels=(16, 32, 64),
        image_size=args.height,
        n_kp=1,
        pad_mode="replicate",
        sigma=1.0,
        dropout=0.0,
        patch_size=8,
        n_kp_enc=args.num_objects,
        n_kp_prior=max(args.num_objects, 4),
        learned_feature_dim=3,
        kp_range=(-1, 1),
        kp_activation="tanh",
        anchor_s=float(args.patch_size) / float(args.height),
        predict_delta=True,
        timestep_horizon=10,
        use_correlation_heatmaps=True,
        use_depth=False,
        use_transparency=False,
        use_scale=False,
        fixed_scale_value=float(args.patch_size) / float(args.height),
        use_recentering=True,
        recenter_weight_mode="alpha",
        use_fg_derived_bg_mask=True,
        use_additive_composition=False,
        composition_mode="premult_alpha",
        content_mode="framewise_debug",
        use_fixed_background=True,
        fixed_bg_value=0.0,
        learn_fixed_background=False,
    ).to(device)
    model.eval()

    patch_rgba = make_non_degenerate_rgba_patch(args.patch_size).to(device)
    model.fg_module.object_dec = FixedObjectDecoder(patch_rgba).to(device)

    b = q_yx.shape[0]
    k = q_yx.shape[1]
    z = q_yx.to(device)
    z_features = torch.zeros((b * k, model.learned_feature_dim), dtype=torch.float32, device=device)
    z_bg = torch.zeros((b, model.bg_learned_feature_dim), dtype=torch.float32, device=device)
    obj_on = torch.ones((b, k), dtype=torch.float32, device=device)
    z_depth = torch.zeros((b, k, 1), dtype=torch.float32, device=device)
    z_scale = torch.zeros((b, k, 2), dtype=torch.float32, device=device)

    with torch.no_grad():
        dec0 = model.decode_all(z=z, z_features=z_features, z_bg=z_bg, obj_on=obj_on, z_depth=z_depth, z_scale=z_scale)
    rec0 = dec0["rec"]
    c0 = centroid_from_alpha(dec0["alpha_masks"].squeeze(2))

    for dx, dy in parse_deltas(args.deltas_px):
        delta_norm = delta_px_to_norm_yx(dx, dy, args.height, args.width).to(device)
        z_shift = z + delta_norm[None, None]
        with torch.no_grad():
            dec_delta = model.decode_all(
                z=z_shift, z_features=z_features, z_bg=z_bg, obj_on=obj_on, z_depth=z_depth, z_scale=z_scale
            )
        rec_delta = dec_delta["rec"]
        rec_ref = translate_pixels(rec0, dx, dy)

        e_dec_l1 = torch.mean(torch.abs(rec_delta - rec_ref)).item()
        e_dec_mse = torch.mean((rec_delta - rec_ref) ** 2).item()

        c1 = centroid_from_alpha(dec_delta["alpha_masks"].squeeze(2))
        cerr = c1 - c0 - torch.tensor([float(dx), float(dy)], dtype=c1.dtype, device=c1.device)[None, None]
        cmean = float(cerr.abs().mean().item())
        cmax = float(cerr.abs().max().item())
        print(
            f"  delta=({dx:+d},{dy:+d}) "
            f"E_model_dec_L1={e_dec_l1:.8f} E_model_dec_MSE={e_dec_mse:.8f} "
            f"centroid_err_mean={cmean:.6f}px centroid_err_max={cmax:.6f}px"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_objects", type=int, default=3)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--sigma_px", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=["crop", "decoder", "model_decoder", "both", "all"],
        default="both",
    )
    parser.add_argument(
        "--deltas_px",
        default="1,0;0,1;2,0;0,2;4,0;0,4;8,0;0,8;4,4;-4,0;0,-4",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Keep object centers away from boundaries so large shifts stay in-frame.
    q_low, q_high = -0.45, 0.45
    q_yx = q_low + (q_high - q_low) * torch.rand(
        args.batch_size, args.num_objects, 2, dtype=torch.float32
    )
    colors_rgb = torch.tensor(
        [
            [38.0 / 255.0, 139.0 / 255.0, 210.0 / 255.0],
            [255.0 / 255.0, 0.0, 0.0],
            [34.0 / 255.0, 139.0 / 255.0, 34.0 / 255.0],
            [255.0 / 255.0, 140.0 / 255.0, 0.0],
        ],
        dtype=torch.float32,
    )[: args.num_objects]

    rgb, _ = decode_gaussians(
        q_yx, colors_rgb=colors_rgb, h=args.height, w=args.width, sigma_px=args.sigma_px
    )

    print("=" * 80)
    print("STAGE-0 SYNTHETIC EQUIVARIANCE TEST")
    print("=" * 80)
    print(f"batch_size={args.batch_size}, num_objects={args.num_objects}, image={args.height}x{args.width}")
    print(f"patch_size={args.patch_size}, sigma_px={args.sigma_px}, deltas={args.deltas_px}")

    if args.mode in ("crop", "both", "all"):
        run_crop_test(args, q_yx=q_yx, rgb=rgb)
    if args.mode in ("decoder", "both", "all"):
        run_decoder_test(args, q_yx=q_yx, colors_rgb=colors_rgb)
    if args.mode in ("model_decoder", "all"):
        run_model_decoder_test(args, q_yx=q_yx)


if __name__ == "__main__":
    main()
