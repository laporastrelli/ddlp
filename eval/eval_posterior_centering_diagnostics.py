#!/usr/bin/env python3
"""
Evaluate whether posterior keypoints are centered on rendered objects.

The diagnostic uses two-body/three-body HDF5 ground-truth positions when
available. Dataset positions are assumed to be pixel-space [x, y], while DDLP
latents are [y, x] in kp_range coordinates.
"""

import argparse
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from datasets.get_dataset import get_video_dataset
from models import ObjectDynamicsDLP
from utils.model_config import stage6_position_model_kwargs

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover - fallback is used when scipy is absent
    linear_sum_assignment = None


def _load_config(checkpoint_dir):
    path = os.path.join(checkpoint_dir, "hparams.json")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        return json.load(f)


def _resolve_checkpoint_path(checkpoint_dir, config, explicit_path=None, checkpoint_kind="latest"):
    if explicit_path is not None:
        return explicit_path

    save_dir = os.path.join(checkpoint_dir, "saves")
    stem = f"{config['ds']}_ddlp{config['run_prefix']}"
    preferred = {
        "latest": f"{stem}.pth",
        "best": f"{stem}_best.pth",
        "best_lpips": f"{stem}_best_lpips.pth",
    }
    if checkpoint_kind not in preferred:
        raise ValueError(f"unknown checkpoint kind: {checkpoint_kind}")

    candidate = os.path.join(save_dir, preferred[checkpoint_kind])
    if os.path.exists(candidate):
        return candidate

    fallback = os.path.join(save_dir, f"{stem}.pth")
    if os.path.exists(fallback):
        return fallback

    candidates = [os.path.join(save_dir, p) for p in os.listdir(save_dir) if p.endswith(".pth")]
    if not candidates:
        raise FileNotFoundError(f"no .pth checkpoint found under {save_dir}")
    return sorted(candidates)[0]


def _build_model(config, device):
    return ObjectDynamicsDLP(
        cdim=config["ch"],
        enc_channels=config["enc_channels"],
        prior_channels=config["prior_channels"],
        image_size=config["image_size"],
        n_kp=config["n_kp"],
        learned_feature_dim=config["learned_feature_dim"],
        pad_mode=config["pad_mode"],
        sigma=config["sigma"],
        dropout=config["dropout"],
        patch_size=config["patch_size"],
        n_kp_enc=config["n_kp_enc"],
        n_kp_prior=config["n_kp_prior"],
        kp_range=tuple(config["kp_range"]),
        kp_activation=config["kp_activation"],
        anchor_s=config["anchor_s"],
        use_resblock=config.get("use_resblock", False),
        timestep_horizon=config["timestep_horizon"],
        predict_delta=config["predict_delta"],
        scale_std=config["scale_std"],
        offset_std=config["offset_std"],
        obj_on_alpha=config["obj_on_alpha"],
        obj_on_beta=config["obj_on_beta"],
        pint_layers=config.get("pint_layers", 2),
        pint_heads=config.get("pint_heads", 4),
        pint_dim=config.get("pint_dim", 128),
        use_correlation_heatmaps=config.get("use_correlation_heatmaps", False),
        enable_enc_attn=config.get("enable_enc_attn", False),
        filtering_heuristic=config.get("filtering_heuristic", "variance"),
        use_depth=config.get("use_depth", True),
        use_transparency=config.get("use_transparency", True),
        use_scale=config.get("use_scale", True),
        fixed_scale_value=config.get("fixed_scale_value", config["anchor_s"]),
        scale_mode=config.get("scale_mode", "framewise_debug"),
        scale_decode_mode=config.get("scale_decode_mode", "spatial_transform_only"),
        scale_moment_factor=config.get("scale_moment_factor", None),
        scale_moment_eps=config.get("scale_moment_eps", 1e-6),
        scale_moment_detach=config.get("scale_moment_detach", True),
        scale_min=config.get("scale_min", None),
        scale_max=config.get("scale_max", None),
        use_recentering=config.get("use_recentering", False),
        recenter_update_position=config.get("recenter_update_position", True),
        recenter_weight_mode=config.get("recenter_weight_mode", "alpha"),
        use_fg_derived_bg_mask=config.get("use_fg_derived_bg_mask", True),
        use_sequence_shared_bg=config.get("use_sequence_shared_bg", False),
        use_additive_composition=config.get("use_additive_composition", False),
        composition_mode=config.get("composition_mode", "legacy_depth"),
        content_mode=config.get("content_mode", "framewise_debug"),
        use_fixed_background=config.get("use_fixed_background", False),
        fixed_bg_value=float(config.get("fixed_bg_value", 1.0)),
        learn_fixed_background=bool(config.get("learn_fixed_background", True)),
        learn_fixed_RGB_background=bool(config.get("learn_fixed_RGB_background", False)),
        proposal_type=config.get("proposal_type", "patch"),
        proposal_selection_method=config.get("proposal_selection_method", None),
        n_proposal_candidates=config.get("n_proposal_candidates", None),
        proposal_nms_iou_thresh=config.get("proposal_nms_iou_thresh", 0.1),
        proposal_nms_box_size_px=config.get("proposal_nms_box_size_px", None),
        proposal_soft_tau=config.get("proposal_soft_tau", 0.1),
        proposal_soft_sinkhorn_iters=config.get("proposal_soft_sinkhorn_iters", 5),
        proposal_entmax_alpha=config.get("proposal_entmax_alpha", 1.5),
        proposal_entmax_tau=config.get("proposal_entmax_tau", 0.1),
        proposal_soft_nms_gamma=config.get("proposal_soft_nms_gamma", 4.0),
        proposal_soft_nms_sigma_px=config.get("proposal_soft_nms_sigma_px", 12.0),
        proposal_slot_attention_iters=config.get("proposal_slot_attention_iters", 3),
        proposal_slot_attention_dim=config.get("proposal_slot_attention_dim", 64),
        proposal_slot_attention_tau=config.get("proposal_slot_attention_tau", 1.0),
        proposal_slot_attention_use_position=config.get("proposal_slot_attention_use_position", True),
        proposal_slot_attention_use_variance=config.get("proposal_slot_attention_use_variance", True),
        proposal_slot_attention_use_score=config.get("proposal_slot_attention_use_score", True),
        proposal_heatmap_temperature=config.get("proposal_heatmap_temperature", 1.0),
        proposal_backbone=config.get("proposal_backbone", "dilated_fcn"),
        proposal_entropy_loss_weight=config.get("proposal_entropy_loss_weight", 0.0),
        proposal_diversity_loss_weight=config.get("proposal_diversity_loss_weight", 0.0),
        proposal_mask_activation=config.get("proposal_mask_activation", "softplus"),
        proposal_min_mass=config.get("proposal_min_mass", 1e-3),
        proposal_min_mass_loss_weight=config.get("proposal_min_mass_loss_weight", 0.0),
        proposal_area_loss_weight=config.get("proposal_area_loss_weight", 0.0),
        proposal_overlap_loss_weight=config.get("proposal_overlap_loss_weight", 0.0),
        **stage6_position_model_kwargs(config),
    ).to(device)


def _load_model(config, checkpoint_dir, args, device):
    model = _build_model(config, device)
    checkpoint_path = _resolve_checkpoint_path(
        checkpoint_dir, config,
        explicit_path=args.checkpoint_path,
        checkpoint_kind=args.checkpoint_kind,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if (
        isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
    ) else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    epoch = checkpoint.get("epoch", None) if isinstance(checkpoint, dict) else None
    return model, checkpoint_path, epoch


def _gt_xy_pixels_to_latent_yx(gt_xy, image_size, kp_range):
    gt_xy = gt_xy.float()
    kp_min = float(kp_range[0])
    kp_span = float(kp_range[1]) - kp_min
    x_latent = gt_xy[..., 0] / float(image_size - 1) * kp_span + kp_min
    y_latent = gt_xy[..., 1] / float(image_size - 1) * kp_span + kp_min
    return torch.stack([y_latent, x_latent], dim=-1)


def _latent_delta_to_pixels(delta_yx, image_size, kp_range):
    kp_span = float(kp_range[1]) - float(kp_range[0])
    return delta_yx * (float(image_size - 1) / kp_span)


def _as_sequence(tensor, batch_size, timesteps):
    if tensor is None:
        return None
    if tensor.dim() >= 4 and tensor.shape[0] == batch_size:
        return tensor[:, :timesteps]
    if tensor.dim() >= 3 and tensor.shape[0] == batch_size * timesteps:
        return tensor.reshape(batch_size, timesteps, *tensor.shape[1:])
    if tensor.dim() >= 3 and tensor.shape[0] == batch_size:
        return tensor[:, :timesteps]
    raise ValueError(
        f"cannot reshape tensor with shape {tuple(tensor.shape)} "
        f"to [B={batch_size}, T={timesteps}, ...]"
    )


def _select_posterior(model_output, posterior_source):
    if posterior_source == "z":
        return model_output["z"]
    if posterior_source == "mu_tot":
        return model_output["z_base"] + model_output["mu_offset"]
    if posterior_source == "z_base":
        return model_output["z_base"]
    raise ValueError(f"unknown posterior source: {posterior_source}")


def _hungarian_match(cost):
    num_pred, num_gt = cost.shape
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(cost)
        row_for_gt = np.full(num_gt, -1, dtype=np.int64)
        for row, col in zip(rows, cols):
            row_for_gt[col] = row
        return row_for_gt

    best_cost = None
    best_rows = None
    for rows in itertools.permutations(range(num_pred), num_gt):
        value = sum(cost[rows[j], j] for j in range(num_gt))
        if best_cost is None or value < best_cost:
            best_cost = value
            best_rows = rows
    return np.asarray(best_rows, dtype=np.int64)


def _rgb_crop_centroid_offset_px(crops, eps=1e-8):
    """Return crop-local foreground centroid offsets in pixels, [N, 2] y/x."""
    if crops.numel() == 0:
        return torch.empty(0, 2, device=crops.device, dtype=crops.dtype), torch.empty(
            0, device=crops.device, dtype=torch.bool
        )
    if crops.shape[1] < 3:
        rgb = crops
    else:
        rgb = crops[:, -3:]
    fg_weight = (1.0 - rgb).abs().amax(dim=1).clamp_min(0.0)
    mass = fg_weight.sum(dim=(-2, -1))
    height, width = fg_weight.shape[-2:]
    y_axis = torch.linspace(
        -0.5 * (height - 1), 0.5 * (height - 1), height,
        device=crops.device, dtype=crops.dtype,
    ).view(1, height, 1)
    x_axis = torch.linspace(
        -0.5 * (width - 1), 0.5 * (width - 1), width,
        device=crops.device, dtype=crops.dtype,
    ).view(1, 1, width)
    valid = mass > eps
    denom = mass.clamp_min(eps)
    mu_y = (fg_weight * y_axis).sum(dim=(-2, -1)) / denom
    mu_x = (fg_weight * x_axis).sum(dim=(-2, -1)) / denom
    return torch.stack([mu_y, mu_x], dim=-1), valid


def _append_stats(acc, prefix, values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        acc[prefix] = None
        return
    acc[prefix] = {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "count": int(values.size),
    }


def _summarize(records, num_objects, timesteps, hist_max_px, hist_bins):
    if not records:
        return {
            "num_matched_points": 0,
            "summary": {},
            "per_object": [],
            "per_timestep": [],
            "histogram_l2_px": {"bin_edges": [], "counts": []},
        }

    signed = np.stack([r["signed_error_px"] for r in records], axis=0)
    l2 = np.linalg.norm(signed, axis=-1)
    crop = np.stack([r["crop_centroid_offset_px"] for r in records if r["crop_valid"]], axis=0) \
        if any(r["crop_valid"] for r in records) else None

    summary = {
        "num_matched_points": int(len(records)),
        "mean_l2_px": float(l2.mean()),
        "median_l2_px": float(np.median(l2)),
        "p90_l2_px": float(np.percentile(l2, 90)),
        "p95_l2_px": float(np.percentile(l2, 95)),
        "mean_abs_y_px": float(np.abs(signed[:, 0]).mean()),
        "mean_abs_x_px": float(np.abs(signed[:, 1]).mean()),
        "signed_mean_y_px": float(signed[:, 0].mean()),
        "signed_mean_x_px": float(signed[:, 1].mean()),
    }
    if crop is not None:
        summary.update({
            "crop_centroid_mean_abs_y_px": float(np.abs(crop[:, 0]).mean()),
            "crop_centroid_mean_abs_x_px": float(np.abs(crop[:, 1]).mean()),
            "crop_centroid_signed_mean_y_px": float(crop[:, 0].mean()),
            "crop_centroid_signed_mean_x_px": float(crop[:, 1].mean()),
            "crop_centroid_mean_l2_px": float(np.linalg.norm(crop, axis=-1).mean()),
            "crop_centroid_valid_count": int(crop.shape[0]),
        })
    else:
        summary["crop_centroid_valid_count"] = 0

    per_object = []
    for obj_idx in range(num_objects):
        vals = [r for r in records if r["object_index"] == obj_idx]
        obj_summary = {"object_index": int(obj_idx), "count": int(len(vals))}
        if vals:
            obj_signed = np.stack([r["signed_error_px"] for r in vals], axis=0)
            obj_l2 = np.linalg.norm(obj_signed, axis=-1)
            obj_summary.update({
                "mean_l2_px": float(obj_l2.mean()),
                "median_l2_px": float(np.median(obj_l2)),
                "signed_mean_y_px": float(obj_signed[:, 0].mean()),
                "signed_mean_x_px": float(obj_signed[:, 1].mean()),
                "mean_abs_y_px": float(np.abs(obj_signed[:, 0]).mean()),
                "mean_abs_x_px": float(np.abs(obj_signed[:, 1]).mean()),
            })
        per_object.append(obj_summary)

    per_timestep = []
    for timestep in range(timesteps):
        vals = [r for r in records if r["timestep"] == timestep]
        step_summary = {"timestep": int(timestep), "count": int(len(vals))}
        if vals:
            step_signed = np.stack([r["signed_error_px"] for r in vals], axis=0)
            step_l2 = np.linalg.norm(step_signed, axis=-1)
            step_summary.update({
                "mean_l2_px": float(step_l2.mean()),
                "median_l2_px": float(np.median(step_l2)),
                "signed_mean_y_px": float(step_signed[:, 0].mean()),
                "signed_mean_x_px": float(step_signed[:, 1].mean()),
            })
        per_timestep.append(step_summary)

    counts, edges = np.histogram(l2, bins=hist_bins, range=(0.0, hist_max_px))
    return {
        "num_matched_points": int(len(records)),
        "summary": summary,
        "per_object": per_object,
        "per_timestep": per_timestep,
        "histogram_l2_px": {
            "bin_edges": [float(v) for v in edges.tolist()],
            "counts": [int(v) for v in counts.tolist()],
            "overflow_count": int((l2 > hist_max_px).sum()),
        },
    }


def _evaluate(model, config, args, device):
    split = "val" if args.split == "valid" else args.split
    dataset = get_video_dataset(
        config["ds"], config["root"],
        seq_len=config["timestep_horizon"] + 1,
        mode=split,
        image_size=config["image_size"],
    )
    dataloader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=("cuda" in str(device)),
        drop_last=False,
    )
    records = []
    skipped_frames = 0
    processed_videos = 0
    processed_batches = 0
    num_objects_seen = None
    timesteps_seen = None

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if args.num_batches is not None and batch_idx >= args.num_batches:
                break
            processed_batches += 1
            x = batch[0].to(device)
            gt_xy = batch[1].to(device)
            in_camera = batch[4].to(device) if len(batch) > 4 else torch.ones_like(gt_xy[..., 0])

            batch_size, seq_len = x.shape[:2]
            model_output = model(
                x, x_prior=x,
                deterministic=bool(config.get("deterministic_model", False)),
                warmup=False,
                noisy=False,
                bg_masks_from_fg=False,
                forward_dyn=False,
                train_enc_prior=bool(config.get("train_enc_prior", True)),
                num_static_frames=int(config.get("num_static_frames", 4)),
                apply_bg_shuffle=False,
                use_tracking_encoder=(str(config.get("sequence_encoder_mode", "")).strip().lower() == "tracking"),
                run_dynamics=False,
            )
            posterior_raw = _select_posterior(model_output, args.posterior_source)
            # Some model paths flatten sequence outputs as [B*T, ...].
            effective_timesteps = min(
                seq_len,
                gt_xy.shape[1],
                posterior_raw.shape[0] // batch_size if posterior_raw.shape[0] != batch_size else posterior_raw.shape[1],
            )
            posterior = _as_sequence(posterior_raw, batch_size, effective_timesteps)
            crops = _as_sequence(
                model_output.get("cropped_objects_original"), batch_size, effective_timesteps
            )
            gt_latent = _gt_xy_pixels_to_latent_yx(
                gt_xy[:, :effective_timesteps], config["image_size"], config["kp_range"]
            )
            visible = in_camera[:, :effective_timesteps] > 0.5

            crop_offsets = None
            crop_valid = None
            if crops is not None:
                flat_crops = crops.reshape(-1, *crops.shape[-3:])
                flat_offsets, flat_valid = _rgb_crop_centroid_offset_px(flat_crops)
                crop_offsets = flat_offsets.reshape(*crops.shape[:3], 2)
                crop_valid = flat_valid.reshape(*crops.shape[:3])

            num_objects_seen = int(gt_latent.shape[2])
            timesteps_seen = int(effective_timesteps)
            processed_videos += batch_size

            for b in range(batch_size):
                for t in range(effective_timesteps):
                    valid_gt = visible[b, t]
                    if args.require_all_visible and not bool(valid_gt.all().item()):
                        skipped_frames += 1
                        continue
                    gt_indices = torch.where(valid_gt)[0]
                    if gt_indices.numel() == 0:
                        skipped_frames += 1
                        continue

                    pred_bt = posterior[b, t]
                    gt_bt = gt_latent[b, t, gt_indices]
                    cost = torch.cdist(pred_bt.unsqueeze(0), gt_bt.unsqueeze(0))[0].detach().cpu().numpy()
                    pred_rows_for_gt = _hungarian_match(cost)
                    for local_gt_idx, pred_slot in enumerate(pred_rows_for_gt):
                        if pred_slot < 0:
                            continue
                        object_index = int(gt_indices[local_gt_idx].item())
                        signed_px = _latent_delta_to_pixels(
                            pred_bt[pred_slot] - gt_latent[b, t, object_index],
                            config["image_size"],
                            config["kp_range"],
                        ).detach().cpu().numpy()
                        crop_offset_px = np.asarray([np.nan, np.nan], dtype=np.float32)
                        is_crop_valid = False
                        if crop_offsets is not None:
                            crop_offset_px = crop_offsets[b, t, pred_slot].detach().cpu().numpy()
                            is_crop_valid = bool(crop_valid[b, t, pred_slot].item())
                        records.append({
                            "batch_index": int(batch_idx),
                            "batch_item": int(b),
                            "timestep": int(t),
                            "object_index": object_index,
                            "pred_slot": int(pred_slot),
                            "signed_error_px": signed_px.astype(np.float32),
                            "crop_centroid_offset_px": crop_offset_px.astype(np.float32),
                            "crop_valid": is_crop_valid,
                        })

    payload = _summarize(
        records,
        num_objects=num_objects_seen or 0,
        timesteps=timesteps_seen or 0,
        hist_max_px=args.hist_max_px,
        hist_bins=args.hist_bins,
    )
    payload.update({
        "split": split,
        "processed_videos": int(processed_videos),
        "processed_batches": int(processed_batches),
        "skipped_frames": int(skipped_frames),
        "posterior_source": args.posterior_source,
        "require_all_visible": bool(args.require_all_visible),
    })
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="Measure posterior keypoint centering against HDF5 object centers."
    )
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--checkpoint_kind", default="latest", choices=["latest", "best", "best_lpips"])
    parser.add_argument("--split", default="val", choices=["train", "val", "valid", "test"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_batches", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--posterior_source", default="z", choices=["z", "mu_tot", "z_base"])
    parser.add_argument("--require_all_visible", action="store_true", default=True)
    parser.add_argument("--allow_partial_visible", action="store_false", dest="require_all_visible")
    parser.add_argument("--hist_max_px", type=float, default=20.0)
    parser.add_argument("--hist_bins", type=int, default=40)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--output_json", default=None)
    args = parser.parse_args()

    config = _load_config(args.checkpoint_dir)
    if args.device is None:
        device_name = config.get("device", "cuda:0")
    else:
        device_name = args.device
    if "cuda" in str(device_name) and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    model, checkpoint_path, checkpoint_epoch = _load_model(config, args.checkpoint_dir, args, device)
    result = _evaluate(model, config, args, device)
    result.update({
        "checkpoint_dir": args.checkpoint_dir,
        "checkpoint_path": checkpoint_path,
        "checkpoint_epoch": checkpoint_epoch,
        "config": {
            "ds": config.get("ds"),
            "root": config.get("root"),
            "run_prefix": config.get("run_prefix"),
            "n_kp_enc": config.get("n_kp_enc"),
            "topk": config.get("topk"),
            "proposal_selection_method": config.get("proposal_selection_method", "legacy"),
            "use_recentering": config.get("use_recentering"),
            "recenter_update_position": config.get("recenter_update_position", True),
            "recenter_weight_mode": config.get("recenter_weight_mode", "alpha"),
            "use_scale": config.get("use_scale"),
            "fixed_scale_value": config.get("fixed_scale_value"),
            "learn_fixed_background": config.get("learn_fixed_background"),
            "learn_fixed_RGB_background": config.get("learn_fixed_RGB_background"),
        },
    })

    output_dir = args.output_dir or os.path.join(args.checkpoint_dir, "posterior_centering_diagnostics")
    os.makedirs(output_dir, exist_ok=True)
    if args.output_json is None:
        checkpoint_stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
        output_json = os.path.join(
            output_dir,
            f"{checkpoint_stem}_{result['split']}_{args.posterior_source}_centering.json",
        )
    else:
        output_json = args.output_json
    with open(output_json, "w") as f:
        json.dump(result, f, indent=2)

    summary = result["summary"]
    print(f"Saved posterior-centering diagnostics to {output_json}")
    print(
        "summary: "
        f"mean_l2_px={summary.get('mean_l2_px', float('nan')):.3f}, "
        f"median_l2_px={summary.get('median_l2_px', float('nan')):.3f}, "
        f"signed_mean_y_px={summary.get('signed_mean_y_px', float('nan')):.3f}, "
        f"signed_mean_x_px={summary.get('signed_mean_x_px', float('nan')):.3f}, "
        f"crop_centroid_mean_l2_px={summary.get('crop_centroid_mean_l2_px', float('nan')):.3f}"
    )


if __name__ == "__main__":
    main()
