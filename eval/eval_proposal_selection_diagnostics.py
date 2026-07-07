#!/usr/bin/env python3
"""
Diagnose dense proposal coverage, proposal selection, and posterior slot collapse.
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - visual output is optional
    plt = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from datasets.get_dataset import get_video_dataset
from models import ObjectDynamicsDLP
from utils.model_config import stage6_position_model_kwargs
from modules.proposal_selection import (
    proposal_scores_from_variance,
    select_soft_nms_entmax,
    select_topk_variance,
    select_variance_nms,
    soft_assign_proposals,
)


def _load_config(checkpoint_dir):
    path = os.path.join(checkpoint_dir, "hparams.json")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        return json.load(f)


def _resolve_checkpoint_path(checkpoint_dir, config, explicit_path=None):
    if explicit_path is not None:
        return explicit_path
    save_dir = os.path.join(checkpoint_dir, "saves")
    run_path = os.path.join(save_dir, f"{config['ds']}_ddlp{config['run_prefix']}.pth")
    if os.path.exists(run_path):
        return run_path
    best_path = os.path.join(save_dir, f"{config['ds']}_ddlp{config['run_prefix']}_best.pth")
    if os.path.exists(best_path):
        return best_path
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
        fixed_bg_value=config.get("fixed_bg_value", 1.0),
        learn_fixed_background=config.get("learn_fixed_background", True),
        learn_fixed_RGB_background=config.get("learn_fixed_RGB_background", False),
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


def _gt_xy_to_norm_yx(pos_xy, image_size):
    x = pos_xy[..., 0].float() / (image_size - 1) * 2.0 - 1.0
    y = pos_xy[..., 1].float() / (image_size - 1) * 2.0 - 1.0
    return torch.stack([y, x], dim=-1)


def _norm_dist_to_px(dist, image_size):
    return dist * ((image_size - 1) / 2.0)


def _coverage_metrics(points, gt, image_size, threshold_px):
    if points.numel() == 0:
        return {
            "coverage_recall": 0.0,
            "unique_gt_covered": 0.0,
            "duplicate_slot_rate": 1.0,
            "point_to_gt_px": float("inf"),
            "gt_to_point_px": float("inf"),
        }
    dist = torch.cdist(points, gt)
    point_to_gt = _norm_dist_to_px(dist.min(dim=-1).values, image_size)
    gt_to_point = _norm_dist_to_px(dist.min(dim=-2).values, image_size)
    covered = gt_to_point <= threshold_px
    assignment = dist.argmin(dim=-1)
    duplicate_flags = []
    target_unique = min(points.shape[1], gt.shape[1])
    for row in assignment.detach().cpu():
        duplicate_flags.append(float(len(set(int(v) for v in row.tolist())) < target_unique))
    return {
        "coverage_recall": covered.float().mean().item(),
        "unique_gt_covered": covered.float().sum(dim=-1).mean().item(),
        "duplicate_slot_rate": float(np.mean(duplicate_flags)),
        "point_to_gt_px": point_to_gt.mean().item(),
        "gt_to_point_px": gt_to_point.mean().item(),
    }


def _nearest_dense_rank_metrics(kp_dense, var_dense, gt, image_size):
    scores = proposal_scores_from_variance(var_dense)
    order = torch.argsort(scores, dim=-1, descending=True)
    ranks = torch.empty_like(order)
    rank_values = torch.arange(order.shape[1], device=order.device).view(1, -1).expand_as(order)
    ranks.scatter_(dim=-1, index=order, src=rank_values)
    dist = torch.cdist(kp_dense, gt)
    nearest_idx = dist.argmin(dim=1)
    nearest_ranks = torch.gather(ranks, dim=1, index=nearest_idx)
    nearest_px = _norm_dist_to_px(dist.min(dim=1).values, image_size)
    return {
        "nearest_dense_rank_mean": nearest_ranks.float().mean().item(),
        "nearest_dense_rank_max": nearest_ranks.float().max().item(),
        "nearest_dense_px_mean": nearest_px.mean().item(),
    }


def _select_method(method, kp_dense, var_dense, config, queries=None, model=None):
    k = int(config["n_kp_enc"])
    method = method.strip().lower()
    if method == "current_firstk":
        kp_prior, _ = select_topk_variance(kp_dense, var_dense, int(config["n_kp_prior"]))
        return kp_prior[:, :k]
    if method in ("topk_variance", "variance"):
        selected, _ = select_topk_variance(kp_dense, var_dense, k)
        return selected
    if method == "variance_nms":
        selected, _ = select_variance_nms(
            kp_dense, var_dense, k, image_size=config["image_size"],
            box_size_px=config.get("proposal_nms_box_size_px", int(round(config["anchor_s"] * config["image_size"]))),
            iou_thresh=config.get("proposal_nms_iou_thresh", 0.1),
        )
        return selected
    if method in ("soft_nms_entmax", "entmax_nms", "differentiable_nms"):
        selected, _, _ = select_soft_nms_entmax(
            kp_dense, var_dense, k, image_size=config["image_size"],
            tau=config.get("proposal_entmax_tau", 0.1),
            alpha=config.get("proposal_entmax_alpha", 1.5),
            gamma=config.get("proposal_soft_nms_gamma", 4.0),
            sigma_px=config.get("proposal_soft_nms_sigma_px", 12.0),
        )
        return selected
    if method in ("slot_attention", "proposal_slot_attention"):
        if model is None:
            raise ValueError("slot_attention diagnostics require a loaded model")
        if model.proposal_selection_method not in ("slot_attention", "proposal_slot_attention"):
            raise ValueError(
                "slot_attention diagnostics require a checkpoint whose "
                "proposal_selection_method is slot_attention"
            )
        selected, _, _ = model._select_dense_proposals(kp_dense, var_dense)
        return selected
    if method == "soft_assignment":
        if queries is None:
            queries, _ = select_variance_nms(
                kp_dense, var_dense, k, image_size=config["image_size"],
                box_size_px=config.get("proposal_nms_box_size_px", int(round(config["anchor_s"] * config["image_size"]))),
                iou_thresh=config.get("proposal_nms_iou_thresh", 0.1),
            )
        scores = proposal_scores_from_variance(var_dense)
        selected, _ = soft_assign_proposals(
            kp_dense, scores, queries,
            tau=config.get("proposal_soft_tau", 0.1),
            sinkhorn_iters=config.get("proposal_soft_sinkhorn_iters", 5),
        )
        return selected
    raise ValueError(f"unknown method: {method}")


def _add_metrics(accumulator, name, metrics):
    for key, value in metrics.items():
        accumulator[f"{name}/{key}"].append(float(value))


def _save_overlay(path, image, gt, kp_dense, var_dense, selected_by_method, posterior):
    if plt is None:
        return
    img_np = image.detach().cpu().permute(1, 2, 0).numpy()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img_np)
    image_size = image.shape[-1]

    def to_xy(points):
        pts = points.detach().cpu()
        x = (pts[:, 1] + 1.0) * 0.5 * (image_size - 1)
        y = (pts[:, 0] + 1.0) * 0.5 * (image_size - 1)
        return x.numpy(), y.numpy()

    scores = proposal_scores_from_variance(var_dense.unsqueeze(0))[0]
    order = torch.argsort(scores, descending=True)[: min(20, kp_dense.shape[0])]
    x_dense, y_dense = to_xy(kp_dense[order])
    ax.scatter(x_dense, y_dense, s=16, c="gold", marker=".", label="dense top-20")
    x_gt, y_gt = to_xy(gt)
    ax.scatter(x_gt, y_gt, s=60, c="black", marker="x", label="gt")
    for method, selected in selected_by_method.items():
        x_sel, y_sel = to_xy(selected)
        ax.scatter(x_sel, y_sel, s=42, marker="o", facecolors="none", label=method)
    x_post, y_post = to_xy(posterior)
    ax.scatter(x_post, y_post, s=36, c="magenta", marker="+", label="posterior")
    ax.set_xlim(0, image_size - 1)
    ax.set_ylim(image_size - 1, 0)
    ax.legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--split", default="val", choices=["train", "val", "valid", "test"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_batches", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--methods", default="current_firstk,topk_variance,variance_nms,soft_assignment")
    parser.add_argument("--coverage_threshold_px", type=float, default=6.0)
    parser.add_argument("--save_visuals", type=int, default=0)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    config = _load_config(args.checkpoint_dir)
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    model = _build_model(config, device)
    checkpoint_path = _resolve_checkpoint_path(args.checkpoint_dir, config, args.checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    dataset = get_video_dataset(
        config["ds"], config["root"], seq_len=config["timestep_horizon"] + 1,
        mode=args.split, image_size=config["image_size"]
    )
    loader = DataLoader(dataset, shuffle=False, batch_size=args.batch_size, num_workers=0, drop_last=False)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    output_dir = args.output_dir or os.path.join(args.checkpoint_dir, "proposal_selection_diagnostics")
    if args.save_visuals > 0:
        os.makedirs(output_dir, exist_ok=True)

    accumulator = defaultdict(list)
    visuals_saved = 0
    processed = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= args.num_batches:
                break
            x = batch[0].to(device)
            pos = torch.as_tensor(batch[1], device=device)
            gt0 = _gt_xy_to_norm_yx(pos[:, 0], config["image_size"])

            kp_dense, var_dense = model.fg_module.encode_dense_prior(x[:, 0])
            kp_prior, _ = model.fg_module.encode_prior(
                x[:, 0], x_prior=x[:, 0],
                filtering_heuristic=config.get("filtering_heuristic", "variance"),
                return_var=True,
            )
            first_k = kp_prior[:, : config["n_kp_enc"]]

            model_output = model(
                x, x_prior=x, deterministic=True, warmup=False, noisy=False,
                forward_dyn=False, train_enc_prior=False,
                num_static_frames=config.get("num_static_frames", 4),
                use_tracking_encoder=True, run_dynamics=False,
            )
            posterior = model_output["z"].view(x.shape[0], x.shape[1], config["n_kp_enc"], 2)[:, 0]

            _add_metrics(
                accumulator, "dense_all",
                _coverage_metrics(kp_dense, gt0, config["image_size"], args.coverage_threshold_px)
            )
            _add_metrics(
                accumulator, "current_firstk",
                _coverage_metrics(first_k, gt0, config["image_size"], args.coverage_threshold_px)
            )
            _add_metrics(
                accumulator, "posterior_z",
                _coverage_metrics(posterior, gt0, config["image_size"], args.coverage_threshold_px)
            )
            _add_metrics(
                accumulator, "dense_rank",
                _nearest_dense_rank_metrics(kp_dense, var_dense, gt0, config["image_size"])
            )

            selected_cache = {}
            for method in methods:
                selected = _select_method(method, kp_dense, var_dense, config, model=model)
                selected_cache[method] = selected
                _add_metrics(
                    accumulator, method,
                    _coverage_metrics(selected, gt0, config["image_size"], args.coverage_threshold_px)
                )

            if visuals_saved < args.save_visuals:
                for local_idx in range(x.shape[0]):
                    if visuals_saved >= args.save_visuals:
                        break
                    selected_single = {
                        method: selected_cache[method][local_idx]
                        for method in selected_cache
                    }
                    out_path = os.path.join(output_dir, f"proposal_overlay_{visuals_saved:04d}.png")
                    _save_overlay(
                        out_path, x[local_idx, 0], gt0[local_idx], kp_dense[local_idx],
                        var_dense[local_idx], selected_single, posterior[local_idx]
                    )
                    visuals_saved += 1
            processed += x.shape[0]

    summary = {
        "checkpoint_dir": args.checkpoint_dir,
        "checkpoint_path": checkpoint_path,
        "split": args.split,
        "num_sequences": processed,
        "coverage_threshold_px": args.coverage_threshold_px,
        "metrics": {
            key: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
            for key, values in sorted(accumulator.items())
        },
    }
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "proposal_selection_diagnostics.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"saved summary to {summary_path}")


if __name__ == "__main__":
    main()
