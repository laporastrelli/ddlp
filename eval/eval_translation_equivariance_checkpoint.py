#!/usr/bin/env python3
"""
Evaluate translation equivariance for a DDLP/DDLP-minimal checkpoint.

Stage-0 shifted datasets are expected at:
  translation_root/
    dx+000_dy+000/{train,val,test}.hdf5
    dx+004_dy+000/{train,val,test}.hdf5
    ...
    translation_metadata.json

Implemented diagnostics follow Stage 0:
  Encoder:
    E_enc_pos_rmse_px = rmse(q_shifted_matched - (q_base + delta_model)) in pixel units
    E_enc_content_mse = mse(c_shifted_matched, c_base)
  Autoencoder:
    E_ae_equiv_mse = mse(G(E(video_shifted)), T_delta(G(E(video_base))))
  Decoder:
    E_dec = mse(G(q + delta_model, c), T_delta(G(q, c)))
    plus signed centroid-motion diagnostics from alpha masks.

Optional GIFs are written under:
  <checkpoint_root>/extraction_evaluation/<checkpoint_name>/visualizations_equivariance/
and compare:
  - base-encoded trajectory + true delta
  - shifted-video encoded trajectory
with optional inverse-shift decoder triptychs.

Optional slot diagnostics classify whether apparent trajectory jumps come from
raw tracking jumps, framewise matching instability, low-alpha inactive slots, or
raw-index equivariance failures hidden by set matching.

Optional object-filtered encoder diagnostics reduce surplus encoded particles to
the true object count using NMS/score filtering before computing object-set
translation equivariance.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None
    plt = None

# Add parent directory for local imports (matches eval_bounding_boxes.py style).
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from models import ObjectDynamicsDLP
from utils.model_config import stage6_position_model_kwargs
from utils.util_func import plot_bb_on_image_batch_from_z_scale_nms


def _ensure_visualization_dependencies() -> None:
    missing = []
    if imageio is None:
        missing.append("imageio")
    if plt is None:
        missing.append("matplotlib")
    if missing:
        raise ImportError(
            "Visualization requested but missing dependencies: "
            + ", ".join(missing)
            + ". Install them or run with --visualize_trajectories 0 --visualize_inverse_shift 0."
        )


def _extract_model_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict):
        if "model_state_dict" in checkpoint_obj:
            return checkpoint_obj["model_state_dict"]
        if "model" in checkpoint_obj:
            return checkpoint_obj["model"]
        if "state_dict" in checkpoint_obj:
            return checkpoint_obj["state_dict"]
    return checkpoint_obj


def _infer_checkpoint_stem_from_dir(checkpoint_dir: str) -> str:
    checkpoint_dir_name = os.path.basename(os.path.normpath(checkpoint_dir))
    parts = checkpoint_dir_name.split("_")
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        return "_".join(parts[2:])
    return checkpoint_dir_name


def _resolve_checkpoint_path(checkpoint_dir: str, checkpoint_name: Optional[str]) -> str:
    saves_dir = os.path.join(checkpoint_dir, "saves")
    if not os.path.isdir(saves_dir):
        raise FileNotFoundError(f"Checkpoint saves directory not found: {saves_dir}")

    checkpoint_stem = _infer_checkpoint_stem_from_dir(checkpoint_dir)
    if checkpoint_stem == "":
        raise ValueError(f"Could not infer checkpoint stem from directory: {checkpoint_dir!r}")

    checkpoint_name_str = None if checkpoint_name is None else str(checkpoint_name).strip()
    checkpoint_name_lc = None if checkpoint_name_str is None else checkpoint_name_str.lower()

    if checkpoint_name is None:
        candidate_names = [f"{checkpoint_stem}.pth"]
    elif checkpoint_name_lc in {"latest", "last", "final"}:
        candidate_names = [f"{checkpoint_stem}.pth"]
    elif checkpoint_name_lc.endswith(".pth"):
        candidate_names = [checkpoint_name_str]
    elif "best" in checkpoint_name_lc:
        candidate_names = [
            f"{checkpoint_stem}_best_lpips.pth",
            f"{checkpoint_stem}_best.pth",
            f"{checkpoint_name_str}.pth",
        ]
    else:
        candidate_names = [checkpoint_name_str, f"{checkpoint_name_str}.pth"]

    candidate_names = list(dict.fromkeys(candidate_names))
    for name in candidate_names:
        p = os.path.join(saves_dir, name)
        if os.path.exists(p):
            return p

    if checkpoint_name_lc in {"latest", "last", "final"}:
        available = [os.path.join(saves_dir, f) for f in os.listdir(saves_dir) if f.endswith(".pth")]
        if available:
            return max(available, key=lambda x: os.path.getmtime(x))

    available_pths = sorted([f for f in os.listdir(saves_dir) if f.endswith(".pth")])
    raise FileNotFoundError(
        "Checkpoint file not found.\n"
        f"  checkpoint_dir: {checkpoint_dir}\n"
        f"  requested checkpoint_name: {checkpoint_name}\n"
        f"  saves dir: {saves_dir}\n"
        f"  available .pth files: {available_pths}"
    )


def _load_hparams(checkpoint: str, hparams_path: Optional[str]) -> Tuple[Dict, str]:
    if hparams_path is not None:
        path = hparams_path
    elif os.path.isdir(checkpoint):
        path = os.path.join(checkpoint, "hparams.json")
    else:
        raise ValueError("When --checkpoint points to a .pth file, --hparams_path is required.")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        config = json.load(f)
    return config, path


def _build_model_from_config(config: Dict, device: torch.device) -> ObjectDynamicsDLP:
    model = ObjectDynamicsDLP(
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
    return model


def _load_checkpoint_into_model(
    model: ObjectDynamicsDLP,
    checkpoint: str,
    checkpoint_name: Optional[str],
    device: torch.device,
) -> Tuple[str, Dict]:
    if os.path.isdir(checkpoint):
        checkpoint_path = _resolve_checkpoint_path(checkpoint, checkpoint_name)
    else:
        checkpoint_path = checkpoint
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    ckpt_obj = torch.load(checkpoint_path, map_location=device)
    state_dict = _extract_model_state_dict(ckpt_obj)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError:
        model.load_state_dict(state_dict, strict=False)
    return checkpoint_path, ckpt_obj if isinstance(ckpt_obj, dict) else {}


def _reshape_optional_sequence_tensor(raw_output: Dict, key: str, b: int, t: int) -> Optional[torch.Tensor]:
    value = raw_output.get(key, None)
    if not torch.is_tensor(value):
        return None
    if value.shape[0] == b * t:
        return value.view(b, t, *value.shape[1:])
    if value.shape[0] == b and value.ndim >= 2 and value.shape[1] == t:
        return value
    raise RuntimeError(
        f"Could not reshape optional model output '{key}' with shape {tuple(value.shape)} "
        f"for batch={b}, timesteps={t}."
    )


def _reshape_sequence_model_output(raw_output: Dict, model: ObjectDynamicsDLP, x: torch.Tensor) -> Dict:
    b = x.shape[0]
    t = x.shape[1]
    n_kp = model.n_kp_enc

    kp_p_flat = raw_output.get("kp_p", None)
    if (
        kp_p_flat is None
        or (not torch.is_tensor(kp_p_flat))
        or kp_p_flat.ndim != 3
        or kp_p_flat.shape[0] != (b * t)
        or kp_p_flat.shape[-1] != 2
    ):
        kp_p_reshaped = (raw_output["z_base"] + raw_output["mu_offset"]).view(b, t, n_kp, 2)
    else:
        kp_p_reshaped = kp_p_flat.view(b, t, kp_p_flat.shape[1], 2)

    mu_features_flat = raw_output.get("mu_features", None)
    if not torch.is_tensor(mu_features_flat):
        mu_features_flat = raw_output["z_features"]

    out = {
        "kp_p": kp_p_reshaped,
        "z_base": raw_output["z_base"].view(b, t, n_kp, 2),
        "mu_offset": raw_output["mu_offset"].view(b, t, n_kp, 2),
        "z": raw_output["z"].view(b, t, n_kp, 2),
        "z_depth": raw_output["z_depth"].view(b, t, n_kp, 1),
        "z_scale": raw_output["z_scale"].view(b, t, n_kp, 2),
        "obj_on": raw_output["obj_on"].view(b, t, n_kp),
        "mu_features": mu_features_flat.view(b, t, n_kp, -1),
        "z_features": raw_output["z_features"].view(b, t, n_kp, -1),
        "z_bg": raw_output["z_bg"].view(b, t, -1),
    }
    for optional_key in ("mu_scale", "z_scale_decode", "logvar_offset", "alpha_masks"):
        optional_value = _reshape_optional_sequence_tensor(raw_output, optional_key, b=b, t=t)
        if optional_value is not None:
            out[optional_key] = optional_value
    scale_for_filter = out.get("z_scale_decode", out.get("mu_scale", out["z_scale"]))
    out["z_scale_decode_norm"] = model.fg_module._scale_logits_to_norm(scale_for_filter)
    return out


def _encode_sequence_model(model: ObjectDynamicsDLP, x: torch.Tensor, config: Dict) -> Dict:
    t = x.shape[1]
    horizon = int(config["timestep_horizon"])
    num_static_frames = int(config.get("num_static_frames", 4))
    train_enc_prior = bool(config.get("train_enc_prior", True))
    sequence_encoder_mode = str(config.get("sequence_encoder_mode", "legacy")).strip().lower()
    dynamics_mode = str(config.get("dynamics_mode", "scheduled")).strip().lower()
    if sequence_encoder_mode == "tracking":
        use_tracking_encoder = True
    elif sequence_encoder_mode == "framewise":
        use_tracking_encoder = False
    else:
        use_tracking_encoder = True
    run_dynamics = dynamics_mode not in {"none", "off", "false"}

    if t > horizon and t % horizon != 0:
        t_trim = (t // horizon) * horizon
        x = x[:, :t_trim]
        t = t_trim

    if t <= horizon:
        raw_output = model(
            x,
            x_prior=x,
            deterministic=True,
            forward_dyn=run_dynamics,
            train_enc_prior=train_enc_prior,
            num_static_frames=num_static_frames,
            use_tracking_encoder=use_tracking_encoder,
            run_dynamics=run_dynamics,
        )
        return _reshape_sequence_model_output(raw_output, model, x)

    all_outputs = []
    continuation_state = None
    for chunk_start in range(0, t, horizon):
        chunk_end = chunk_start + horizon
        x_chunk = x[:, chunk_start:chunk_end]
        if chunk_start == 0:
            x_prior_chunk = x_chunk
        else:
            x_prior_chunk = torch.cat([x[:, chunk_start - 1:chunk_start], x_chunk[:, :-1]], dim=1)

        chunk_out = model(
            x_chunk.contiguous(),
            x_prior=x_prior_chunk.contiguous(),
            deterministic=True,
            forward_dyn=run_dynamics,
            train_enc_prior=train_enc_prior,
            num_static_frames=num_static_frames,
            continuation_state=continuation_state,
            use_tracking_encoder=use_tracking_encoder,
            run_dynamics=run_dynamics,
        )
        continuation_state = chunk_out["continuation_state"]
        all_outputs.append(chunk_out)

    num_chunks = len(all_outputs)
    b = x.shape[0]

    def _reshape_chunks(key: str, optional: bool = False):
        chunk_tensors = []
        for chunk_idx, out in enumerate(all_outputs):
            value = out.get(key, None)
            if not torch.is_tensor(value):
                if optional:
                    return None
                raise RuntimeError(
                    f"Missing tensor output for key '{key}' in chunk {chunk_idx}. "
                    f"Got type={type(value).__name__}."
                )
            chunk_tensors.append(value)
        stacked = torch.stack(chunk_tensors, dim=0)  # [C, B*T, ...]
        rem = stacked.shape[2:]
        stacked = stacked.view(num_chunks, b, horizon, *rem).transpose(0, 1).contiguous()
        return stacked.view(b, num_chunks * horizon, *rem)

    z_base = _reshape_chunks("z_base")
    mu_offset = _reshape_chunks("mu_offset")
    z = _reshape_chunks("z")
    z_depth = _reshape_chunks("z_depth")
    z_scale = _reshape_chunks("z_scale")
    obj_on = _reshape_chunks("obj_on")
    z_features = _reshape_chunks("z_features")
    z_bg = _reshape_chunks("z_bg")
    mu_scale = _reshape_chunks("mu_scale", optional=True)
    z_scale_decode = _reshape_chunks("z_scale_decode", optional=True)
    logvar_offset = _reshape_chunks("logvar_offset", optional=True)
    alpha_masks = _reshape_chunks("alpha_masks", optional=True)

    kp_p = _reshape_chunks("kp_p", optional=True)
    if kp_p is None:
        kp_p = z_base + mu_offset

    mu_features = _reshape_chunks("mu_features", optional=True)
    if mu_features is None:
        mu_features = z_features

    out = {
        "kp_p": kp_p,
        "z_base": z_base,
        "mu_offset": mu_offset,
        "z": z,
        "z_depth": z_depth,
        "z_scale": z_scale,
        "obj_on": obj_on,
        "mu_features": mu_features,
        "z_features": z_features,
        "z_bg": z_bg,
    }
    if mu_scale is not None:
        out["mu_scale"] = mu_scale
    if z_scale_decode is not None:
        out["z_scale_decode"] = z_scale_decode
    if logvar_offset is not None:
        out["logvar_offset"] = logvar_offset
    if alpha_masks is not None:
        out["alpha_masks"] = alpha_masks
    scale_for_filter = out.get("z_scale_decode", out.get("mu_scale", out["z_scale"]))
    out["z_scale_decode_norm"] = model.fg_module._scale_logits_to_norm(scale_for_filter)
    return out


def _parse_delta_from_label(label: str) -> Tuple[int, int]:
    left, right = label.split("_")
    return int(left.replace("dx", "")), int(right.replace("dy", ""))


def _decode_content_features_for_sequence(
    model: ObjectDynamicsDLP,
    seq_out: Dict,
    num_static_frames: int,
) -> torch.Tensor:
    z_features = seq_out["z_features"]
    mu_features = seq_out.get("mu_features", z_features)
    b, t = z_features.shape[:2]
    zf_flat = z_features.reshape(-1, *z_features.shape[2:])
    muf_flat = mu_features.reshape(-1, *mu_features.shape[2:])
    if hasattr(model, "_build_decode_features"):
        zf_decode_flat, _ = model._build_decode_features(
            muf_flat, zf_flat, b, t, num_static_frames
        )
    else:
        zf_decode_flat = zf_flat
    return zf_decode_flat.view(b, t, *zf_decode_flat.shape[1:])


def _delta_px_to_model_yx(dx_px: int, dy_px: int, h: int, w: int) -> torch.Tensor:
    dx_norm = 2.0 * float(dx_px) / float(w - 1)
    dy_norm = 2.0 * float(dy_px) / float(h - 1)
    return torch.tensor([dy_norm, dx_norm], dtype=torch.float32)


def _model_yx_to_pixel_xy(q_yx: torch.Tensor, h: int, w: int) -> torch.Tensor:
    x_px = (q_yx[..., 1] + 1.0) * 0.5 * float(w - 1)
    y_px = (q_yx[..., 0] + 1.0) * 0.5 * float(h - 1)
    return torch.stack([x_px, y_px], dim=-1)


def _model_delta_yx_to_pixel_xy(delta_yx: torch.Tensor, h: int, w: int) -> torch.Tensor:
    dx_px = delta_yx[..., 1] * 0.5 * float(w - 1)
    dy_px = delta_yx[..., 0] * 0.5 * float(h - 1)
    return torch.stack([dx_px, dy_px], dim=-1)


def _translate_pixels(img: torch.Tensor, dx_px: int, dy_px: int) -> torch.Tensor:
    b, c, h, w = img.shape
    theta = torch.zeros((b, 2, 3), dtype=img.dtype, device=img.device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    # affine_grid/grid_sample uses inverse warping; negate signs so positive
    # dx/dy moves visible content right/down in image space.
    theta[:, 0, 2] = -2.0 * float(dx_px) / float(w - 1)
    theta[:, 1, 2] = -2.0 * float(dy_px) / float(h - 1)
    grid = torch.nn.functional.affine_grid(theta, img.shape, align_corners=True)
    return torch.nn.functional.grid_sample(
        img, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )


def _centroids_xy_from_alpha(alpha_masks: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    # alpha_masks: [1, N, 1, H, W]
    a = alpha_masks.squeeze(0).squeeze(1)  # [N, H, W]
    n, h, w = a.shape
    _ = n  # clarify intentional unpacking
    y_grid = torch.arange(h, device=a.device, dtype=a.dtype).view(1, h, 1)
    x_grid = torch.arange(w, device=a.device, dtype=a.dtype).view(1, 1, w)
    mass = a.sum(dim=(-1, -2))
    valid = mass > eps
    mass_safe = mass.clamp_min(eps)
    cy = (a * y_grid).sum(dim=(-1, -2)) / mass_safe
    cx = (a * x_grid).sum(dim=(-1, -2)) / mass_safe
    centroids = torch.stack([cx, cy], dim=-1)  # [N,2], xy
    return centroids, valid


def _to_image_tensor_1btchw(imgs_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    # imgs: [T,H,W,C] uint8 -> [1,T,C,H,W] float32 in [0,1]
    x = torch.from_numpy(imgs_uint8).to(device=device, dtype=torch.float32) / 255.0
    x = x.permute(0, 3, 1, 2).unsqueeze(0)
    return x


def _frame_valid_mask(in_camera_zero: np.ndarray, in_camera_delta: np.ndarray) -> np.ndarray:
    # arrays: [T,N]
    valid_zero = np.all(in_camera_zero > 0.5, axis=1)
    valid_delta = np.all(in_camera_delta > 0.5, axis=1)
    return np.logical_and(valid_zero, valid_delta)


def _trim_frames_for_model_horizon(
    valid_mask: np.ndarray,
    t_horizon: int,
    max_frames: Optional[int],
) -> np.ndarray:
    idx = np.where(valid_mask)[0]
    if len(idx) == 0:
        return idx
    if max_frames is not None:
        idx = idx[: max(0, int(max_frames))]
    if len(idx) == 0:
        return idx
    # Keep a contiguous prefix from frame 0 where possible, to match sequence encoding.
    t_end = int(idx[-1]) + 1
    if t_end > t_horizon and t_end % t_horizon != 0:
        t_end = (t_end // t_horizon) * t_horizon
    if t_end <= 0:
        return np.array([], dtype=np.int64)
    return np.arange(t_end, dtype=np.int64)


def _evaluate_zero_shift_reproduction(
    translation_root: str,
    metadata: Dict,
    splits: List[str],
    chunk_size: int = 8,
) -> Dict:
    zero_label = "dx+000_dy+000"
    report = {
        "enabled": False,
        "match_template_root": metadata.get("match_template_root", None),
        "splits": {},
    }

    template_root = metadata.get("match_template_root", None)
    if template_root is None:
        report["error"] = "metadata has no match_template_root; zero-shift template checks skipped"
        return report
    if not os.path.isdir(template_root):
        report["error"] = f"template root not found: {template_root}"
        return report

    report["enabled"] = True
    safe_all = metadata.get("safe_source_indices", {})

    for split in splits:
        split_report = {}
        report["splits"][split] = split_report

        split_safe = safe_all.get(split, {})
        if zero_label not in split_safe:
            split_report["error"] = f"missing safe_source_indices for {split}/{zero_label}"
            continue

        safe_src = [int(v) for v in split_safe[zero_label]]
        zero_h5_path = os.path.join(translation_root, zero_label, f"{split}.hdf5")
        template_h5_path = os.path.join(template_root, f"{split}.hdf5")

        if not os.path.exists(zero_h5_path):
            split_report["error"] = f"zero-shift file not found: {zero_h5_path}"
            continue
        if not os.path.exists(template_h5_path):
            split_report["error"] = f"template file not found: {template_h5_path}"
            continue

        with h5py.File(zero_h5_path, "r") as f0, h5py.File(template_h5_path, "r") as ft:
            for key in ("imgs", "positions"):
                if key not in f0 or key not in ft:
                    split_report["error"] = (
                        f"required dataset '{key}' missing in zero or template HDF5"
                    )
                    break
            if "error" in split_report:
                continue

            n_zero = int(f0["imgs"].shape[0])
            n_template = int(ft["imgs"].shape[0])
            n_safe = int(len(safe_src))
            n_shared = min(n_zero, n_safe)

            valid_rows = []
            invalid_source_indices = 0
            for row_idx in range(n_shared):
                src = safe_src[row_idx]
                if 0 <= src < n_template:
                    valid_rows.append((row_idx, src))
                else:
                    invalid_source_indices += 1

            max_position_abs_error_px = 0.0
            image_abs_sum = 0.0
            image_numel = 0
            image_max_abs_0_255 = 0.0

            for chunk_start in range(0, len(valid_rows), max(1, int(chunk_size))):
                chunk = valid_rows[chunk_start : chunk_start + max(1, int(chunk_size))]
                out_rows = np.asarray([r for r, _ in chunk], dtype=np.int64)
                tpl_rows = np.asarray([s for _, s in chunk], dtype=np.int64)

                zero_imgs = f0["imgs"][out_rows].astype(np.int16, copy=False)
                tpl_imgs = ft["imgs"][tpl_rows].astype(np.int16, copy=False)
                img_abs = np.abs(zero_imgs - tpl_imgs)
                image_abs_sum += float(np.sum(img_abs, dtype=np.float64))
                image_numel += int(img_abs.size)
                if img_abs.size > 0:
                    image_max_abs_0_255 = max(
                        image_max_abs_0_255, float(np.max(img_abs))
                    )

                zero_pos = f0["positions"][out_rows]
                tpl_pos = ft["positions"][tpl_rows]
                pos_abs = np.abs(zero_pos - tpl_pos)
                if pos_abs.size > 0:
                    max_position_abs_error_px = max(
                        max_position_abs_error_px, float(np.max(pos_abs))
                    )

            split_report["num_rows_zero_shift_dataset"] = n_zero
            split_report["num_rows_template_dataset"] = n_template
            split_report["num_rows_safe_zero_mapping"] = n_safe
            split_report["num_rows_compared"] = int(len(valid_rows))
            split_report["num_invalid_safe_source_indices"] = int(invalid_source_indices)
            split_report["num_unpaired_zero_rows"] = int(max(0, n_zero - n_shared))
            split_report["num_unpaired_safe_rows"] = int(max(0, n_safe - n_shared))
            split_report["max_position_abs_error_px"] = float(max_position_abs_error_px)
            split_report["image_mae_abs_0_255"] = float(
                image_abs_sum / max(1, image_numel)
            )
            split_report["image_max_abs_0_255"] = float(image_max_abs_0_255)

    return report


def _load_filtering_report_split(
    translation_root: str,
    delta_label: str,
    split: str,
) -> Dict:
    out = {
        "source_episodes_considered": None,
        "kept_episodes": None,
        "filtered_episodes": None,
        "kept_fraction": None,
        "filtered_fraction": None,
    }
    report_path = os.path.join(translation_root, delta_label, "filtering_report.json")
    if not os.path.exists(report_path):
        return out
    try:
        with open(report_path, "r") as f:
            report = json.load(f)
        split_stats = report.get("splits", {}).get(split, None)
        if split_stats is None:
            return out
        for k in out.keys():
            out[k] = split_stats.get(k, None)
    except Exception:
        return out
    return out


def _hungarian_assignment_pred_to_ref(pred: torch.Tensor, ref: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    cost = torch.cdist(pred, ref, p=2).detach().cpu().numpy() ** 2
    row_ind, col_ind = linear_sum_assignment(cost)
    return row_ind.astype(np.int64), col_ind.astype(np.int64)


def _tensor_chw_to_uint8(img_chw: torch.Tensor) -> np.ndarray:
    img_hwc = img_chw.detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy()
    return np.round(img_hwc * 255.0).astype(np.uint8)


def _create_trajectory_video_comparison(
    shifted_positions_xy: np.ndarray,
    expected_positions_xy: np.ndarray,
    save_path: str,
    title_prefix: Optional[str] = None,
    legend_label_first: str = "Shifted Encoded",
    legend_label_second: str = "Base + True Delta",
) -> None:
    _ensure_visualization_dependencies()

    # Reuse the visual style/pacing of eval_bounding_boxes trajectory GIFs.
    t_total = shifted_positions_xy.shape[0]
    n_shifted = shifted_positions_xy.shape[1]
    n_expected = expected_positions_xy.shape[1]

    all_pos = np.concatenate(
        [shifted_positions_xy.reshape(-1, 2), expected_positions_xy.reshape(-1, 2)],
        axis=0,
    )
    x_min, x_max = float(np.min(all_pos[:, 0])), float(np.max(all_pos[:, 0]))
    y_min, y_max = float(np.min(all_pos[:, 1])), float(np.max(all_pos[:, 1]))
    x_range = (x_max - x_min) if x_max > x_min else 1.0
    y_range = (y_max - y_min) if y_max > y_min else 1.0
    max_range = max(x_range, y_range) * 1.20
    x_center = 0.5 * (x_min + x_max)
    y_center = 0.5 * (y_min + y_max)
    x_lim = [x_center - max_range / 2.0, x_center + max_range / 2.0]
    y_lim = [y_center - max_range / 2.0, y_center + max_range / 2.0]

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.10, top=0.82)
    frames = []

    shared_colors = plt.cm.Set1(np.linspace(0.0, 1.0, max(n_shifted, n_expected, 1)))
    colors_expected = shared_colors
    colors_shifted = shared_colors

    for t in range(t_total):
        ax.clear()
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.set_xlabel("X Position (px)", fontsize=13, fontweight="bold")
        ax.set_ylabel("Y Position (px)", fontsize=13, fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.4, linewidth=0.8)

        if title_prefix is None:
            title = f"Trajectory Comparison: Frame {t + 1}/{t_total}"
        else:
            title = f"{title_prefix}\nFrame {t + 1}/{t_total}"
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)

        for i in range(n_expected):
            traj = expected_positions_xy[: t + 1, i, :]
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                "-",
                color=colors_expected[i],
                alpha=0.8,
                linewidth=3,
                label=f"{legend_label_second} {i + 1}",
            )
            ax.scatter(
                traj[-1, 0],
                traj[-1, 1],
                c=[colors_expected[i]],
                s=320,
                marker="o",
                alpha=0.95,
                edgecolors="black",
                linewidths=2.5,
                zorder=10,
            )

        for i in range(n_shifted):
            traj = shifted_positions_xy[: t + 1, i, :]
            if t > 0:
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    "--",
                    color=colors_shifted[i],
                    alpha=0.85,
                    linewidth=3,
                    label=f"{legend_label_first} {i + 1}",
                )
            ax.scatter(
                traj[-1, 0],
                traj[-1, 1],
                c=[colors_shifted[i]],
                s=320,
                marker="x",
                alpha=0.95,
                linewidths=4.5,
                zorder=11,
            )

        ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype="uint8")
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(image)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imageio.mimsave(save_path, frames, duration=100, loop=0)
    plt.close(fig)


def _create_raw_slot_trajectory_gif(
    shifted_positions_xy: np.ndarray,
    expected_positions_xy: np.ndarray,
    save_path: str,
    title_prefix: Optional[str] = None,
    alpha_values: Optional[np.ndarray] = None,
    alpha_low_threshold: float = 0.01,
) -> None:
    _ensure_visualization_dependencies()

    t_total = shifted_positions_xy.shape[0]
    n_shifted = shifted_positions_xy.shape[1]
    n_expected = expected_positions_xy.shape[1]
    all_pos = np.concatenate(
        [shifted_positions_xy.reshape(-1, 2), expected_positions_xy.reshape(-1, 2)],
        axis=0,
    )
    x_min, x_max = float(np.min(all_pos[:, 0])), float(np.max(all_pos[:, 0]))
    y_min, y_max = float(np.min(all_pos[:, 1])), float(np.max(all_pos[:, 1]))
    x_range = (x_max - x_min) if x_max > x_min else 1.0
    y_range = (y_max - y_min) if y_max > y_min else 1.0
    max_range = max(x_range, y_range) * 1.20
    x_center = 0.5 * (x_min + x_max)
    y_center = 0.5 * (y_min + y_max)
    x_lim = [x_center - max_range / 2.0, x_center + max_range / 2.0]
    y_lim = [y_center - max_range / 2.0, y_center + max_range / 2.0]

    alpha_ref = None
    if alpha_values is not None and np.size(alpha_values) > 0:
        alpha_ref = max(float(alpha_low_threshold), float(np.nanmax(alpha_values)), 1e-8)

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.10, top=0.82)
    frames = []
    colors = plt.cm.Set1(np.linspace(0.0, 1.0, max(n_shifted, n_expected, 1)))

    for t in range(t_total):
        ax.clear()
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.set_xlabel("X Position (px)", fontsize=13, fontweight="bold")
        ax.set_ylabel("Y Position (px)", fontsize=13, fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.4, linewidth=0.8)

        title = f"Raw Slot Trajectories: Frame {t + 1}/{t_total}"
        if title_prefix is not None:
            title = f"{title_prefix}\nFrame {t + 1}/{t_total}"
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)

        for i in range(n_expected):
            traj = expected_positions_xy[: t + 1, i, :]
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                "-",
                color=colors[i],
                alpha=0.65,
                linewidth=2.5,
                label=f"Base + Delta slot {i}",
            )
            ax.scatter(
                traj[-1, 0],
                traj[-1, 1],
                c=[colors[i]],
                s=220,
                marker="o",
                alpha=0.85,
                edgecolors="black",
                linewidths=1.8,
                zorder=10,
            )

        for i in range(n_shifted):
            traj = shifted_positions_xy[: t + 1, i, :]
            if alpha_ref is None:
                marker_alpha = 0.95
                marker_size = 280
            else:
                a = float(np.clip(alpha_values[t, i] / alpha_ref, 0.0, 1.0))
                marker_alpha = 0.15 + 0.85 * a
                marker_size = 110 + 260 * a
            if t > 0:
                ax.plot(
                    traj[:, 0],
                    traj[:, 1],
                    "--",
                    color=colors[i],
                    alpha=max(0.35, marker_alpha * 0.75),
                    linewidth=2.5,
                    label=f"Shifted raw slot {i}",
                )
            ax.scatter(
                traj[-1, 0],
                traj[-1, 1],
                c=[colors[i]],
                s=marker_size,
                marker="x",
                alpha=marker_alpha,
                linewidths=4.0,
                zorder=11,
            )

        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype="uint8")
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(image)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imageio.mimsave(save_path, frames, duration=100, loop=0)
    plt.close(fig)


def _create_inverse_shift_triptych_gif(
    base_rec_frames_chw: List[torch.Tensor],
    delta_rec_frames_chw: List[torch.Tensor],
    dx_px: int,
    dy_px: int,
    save_path: str,
) -> None:
    _ensure_visualization_dependencies()

    # Saves [I0 | T_-delta(I_delta) | abs(T_-delta(I_delta) - I0)].
    frames = []
    for base_chw, delta_chw in zip(base_rec_frames_chw, delta_rec_frames_chw):
        base = base_chw.unsqueeze(0)  # [1,C,H,W]
        delta = delta_chw.unsqueeze(0)
        inv = _translate_pixels(delta, dx_px=-int(dx_px), dy_px=-int(dy_px))
        diff = torch.abs(inv - base)

        panel_base = _tensor_chw_to_uint8(base[0])
        panel_inv = _tensor_chw_to_uint8(inv[0])
        panel_diff = _tensor_chw_to_uint8(diff[0])
        frame = np.concatenate([panel_base, panel_inv, panel_diff], axis=1)
        frames.append(frame)

    if not frames:
        return
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imageio.mimsave(save_path, frames, duration=100, loop=0)


def _infer_checkpoint_root(checkpoint: str) -> str:
    if os.path.isdir(checkpoint):
        return checkpoint
    ckpt_abs = os.path.abspath(checkpoint)
    parent = os.path.dirname(ckpt_abs)
    if os.path.basename(parent) == "saves":
        return os.path.dirname(parent)
    return parent


def _default_visualization_root(checkpoint: str, checkpoint_name: Optional[str]) -> str:
    checkpoint_root = _infer_checkpoint_root(checkpoint)
    checkpoint_name_tag = checkpoint_name if checkpoint_name is not None else "default"
    return os.path.join(
        checkpoint_root,
        "extraction_evaluation",
        checkpoint_name_tag,
        "visualizations_equivariance",
    )


def _summary_stats(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _slot_diag_classification(
    raw_slot_step_max_px: Optional[float],
    matched_curve_step_max_px: Optional[float],
    assignment_switch_rate: float,
    raw_index_equiv_mean_l2_px: Optional[float],
    hungarian_equiv_mean_l2_px: Optional[float],
    alpha_at_raw_jump_mean: Optional[float],
    raw_jump_threshold_px: float,
    matched_jump_threshold_px: float,
    raw_equiv_poor_threshold_px: float,
    hungarian_equiv_poor_threshold_px: float,
    alpha_low_threshold: float,
    assignment_switch_rate_threshold: float,
) -> Tuple[str, Dict[str, Optional[bool]]]:
    raw_slots_jump = (
        raw_slot_step_max_px is not None
        and raw_slot_step_max_px > raw_jump_threshold_px
    )
    matched_curve_jump = (
        matched_curve_step_max_px is not None
        and matched_curve_step_max_px > matched_jump_threshold_px
    )
    assignment_unstable = assignment_switch_rate > assignment_switch_rate_threshold
    matched_gif_jump = bool(matched_curve_jump or assignment_unstable)
    raw_index_equiv_poor = (
        raw_index_equiv_mean_l2_px is not None
        and raw_index_equiv_mean_l2_px > raw_equiv_poor_threshold_px
    )
    hungarian_equiv_poor = (
        hungarian_equiv_mean_l2_px is not None
        and hungarian_equiv_mean_l2_px > hungarian_equiv_poor_threshold_px
    )
    alpha_low_at_raw_jump = None
    if raw_slots_jump and alpha_at_raw_jump_mean is not None:
        alpha_low_at_raw_jump = alpha_at_raw_jump_mean <= alpha_low_threshold

    if raw_slots_jump:
        if alpha_low_at_raw_jump is True:
            label = "raw_slot_jump_alpha_low"
        elif alpha_low_at_raw_jump is False:
            label = "raw_slot_jump_alpha_high"
        else:
            label = "raw_slot_jump_alpha_unknown"
    elif matched_gif_jump:
        label = "raw_slots_smooth_matched_gif_jumps"
    elif raw_index_equiv_poor:
        label = "raw_slots_smooth_raw_index_equiv_poor"
    else:
        label = "raw_slots_smooth_raw_index_equiv_good"

    flags = {
        "raw_slots_jump": bool(raw_slots_jump),
        "raw_slots_smooth": bool(not raw_slots_jump),
        "matched_curve_jump": bool(matched_curve_jump),
        "assignment_unstable": bool(assignment_unstable),
        "matched_gif_jump_or_assignment_unstable": bool(matched_gif_jump),
        "raw_index_equiv_poor": bool(raw_index_equiv_poor),
        "hungarian_equiv_poor": bool(hungarian_equiv_poor),
        "alpha_low_at_raw_jump": alpha_low_at_raw_jump,
    }
    return label, flags


def _alpha_mass_from_decoder_output(decoder_out: Dict, b: int, t: int, n_kp: int) -> torch.Tensor:
    alpha = decoder_out["alpha_masks"].detach()
    if alpha.ndim != 5:
        raise RuntimeError(f"Expected alpha_masks with shape [B*T,N,1,H,W], got {tuple(alpha.shape)}")
    alpha_mass = alpha.mean(dim=(2, 3, 4))
    return alpha_mass.view(b, t, n_kp)


def _alpha_mass_from_encoded_output(out: Dict) -> Optional[torch.Tensor]:
    alpha = out.get("alpha_masks", None)
    if not torch.is_tensor(alpha):
        return None
    if alpha.ndim != 6:
        raise RuntimeError(f"Expected encoded alpha_masks with shape [B,T,N,1,H,W], got {tuple(alpha.shape)}")
    return alpha.detach().mean(dim=(3, 4, 5))


def _select_object_filter_positions(out: Dict, position_source: str) -> Tuple[torch.Tensor, str]:
    source = str(position_source).strip().lower()
    aliases = {
        "nominal": "z",
        "posterior": "z",
        "final": "z",
        "proposal": "kp_p",
        "anchor": "kp_p",
        "base": "z_base",
    }
    source = aliases.get(source, source)
    if source not in {"z", "kp_p", "z_base"}:
        raise ValueError(
            "--object_filter_position_source must be one of "
            "'z', 'nominal', 'kp_p', 'proposal', or 'z_base'."
        )
    return out[source], source


def _object_filter_scores(out: Dict, score_source: str) -> Tuple[torch.Tensor, str, Optional[torch.Tensor]]:
    source = str(score_source).strip().lower()
    alpha_mass = _alpha_mass_from_encoded_output(out)
    if source == "auto":
        if torch.is_tensor(out.get("logvar_offset", None)):
            source = "logvar_obj_on"
        elif alpha_mass is not None:
            source = "alpha_mass"
        else:
            source = "obj_on"

    if source == "logvar_obj_on":
        logvar_offset = out.get("logvar_offset", None)
        if not torch.is_tensor(logvar_offset):
            if alpha_mass is not None:
                return alpha_mass, "alpha_mass_fallback", alpha_mass
            return out["obj_on"], "obj_on_fallback", alpha_mass
        return -1.0 * logvar_offset.sum(dim=-1) * out["obj_on"], source, alpha_mass
    if source == "alpha_mass":
        if alpha_mass is None:
            return out["obj_on"], "obj_on_fallback", alpha_mass
        return alpha_mass, source, alpha_mass
    if source == "obj_on":
        return out["obj_on"], source, alpha_mass
    raise ValueError("--object_filter_score_source must be one of 'auto', 'logvar_obj_on', 'alpha_mass', or 'obj_on'.")


def _object_filter_hard_threshold(score_source_used: str, hard_thresh: Optional[float]) -> Optional[float]:
    if hard_thresh is not None:
        return float(hard_thresh)
    if score_source_used == "logvar_obj_on":
        return None
    return -float("inf")


def _tensor_index_list(value) -> List[int]:
    if torch.is_tensor(value):
        return [int(v) for v in value.detach().cpu().reshape(-1).tolist()]
    return [int(v) for v in np.asarray(value).reshape(-1).tolist()]


def _trajectory_step_stats_px(positions_yx: torch.Tensor, h: int, w: int) -> Dict:
    positions_xy = _model_yx_to_pixel_xy(positions_yx, h=h, w=w).detach().cpu().numpy()
    if positions_xy.shape[0] < 2:
        return {
            "mean": None,
            "max": None,
            "mean_by_slot": [],
            "max_by_slot": [],
        }
    steps = np.linalg.norm(np.diff(positions_xy, axis=0), axis=-1)
    return {
        "mean": float(np.mean(steps)),
        "max": float(np.max(steps)),
        "mean_by_slot": [float(v) for v in np.mean(steps, axis=0).tolist()],
        "max_by_slot": [float(v) for v in np.max(steps, axis=0).tolist()],
    }


def _alpha_selected_stats(alpha_selected: Optional[torch.Tensor]) -> Optional[Dict]:
    if alpha_selected is None:
        return None
    alpha_np = alpha_selected.detach().cpu().numpy()
    return {
        "mean": float(np.mean(alpha_np)),
        "min": float(np.min(alpha_np)),
        "max": float(np.max(alpha_np)),
        "mean_by_slot": [float(v) for v in np.mean(alpha_np, axis=0).tolist()],
        "max_by_slot": [float(v) for v in np.max(alpha_np, axis=0).tolist()],
    }


def _filter_object_slots_for_sequence(
    out: Dict,
    x: torch.Tensor,
    frame_idx: np.ndarray,
    true_num_objects: int,
    h: int,
    w: int,
    iou_thresh: float,
    score_source: str,
    position_source: str,
    hard_thresh: Optional[float],
) -> Dict:
    if true_num_objects <= 0:
        return {"ok": False, "failure_reason": "nonpositive_true_num_objects"}

    positions_all, resolved_position_source = _select_object_filter_positions(out, position_source)
    scale_all = out.get("z_scale_decode_norm", out.get("z_scale_decode", out.get("mu_scale", out["z_scale"])))
    n_slots = int(positions_all.shape[2])
    if n_slots < true_num_objects:
        return {
            "ok": False,
            "failure_reason": "encoded_slots_less_than_true_objects",
            "num_slots": n_slots,
            "true_num_objects": int(true_num_objects),
        }

    scores_all, resolved_score_source, alpha_mass = _object_filter_scores(out, score_source)
    frame_idx_list = [int(t) for t in np.asarray(frame_idx).reshape(-1).tolist()]
    if len(frame_idx_list) == 0:
        return {"ok": False, "failure_reason": "no_eval_frames"}

    nms_indices_per_t = []
    nms_counts_per_t = []
    if n_slots == true_num_objects:
        selected_indices = list(range(true_num_objects))
        nms_indices_per_t = [selected_indices[:] for _ in frame_idx_list]
        nms_counts_per_t = [true_num_objects for _ in frame_idx_list]
        filter_mode = "identity_n_slots_eq_true_objects"
    else:
        filter_mode = "nms_topk_first_eval_frame"
        nms_hard_thresh = _object_filter_hard_threshold(resolved_score_source, hard_thresh)
        for ti in frame_idx_list:
            _, nms_indices = plot_bb_on_image_batch_from_z_scale_nms(
                positions_all[0, ti].unsqueeze(0),
                scale_all[0, ti].unsqueeze(0),
                x[0, ti].unsqueeze(0),
                scores_all[0, ti].unsqueeze(0),
                iou_thresh=float(iou_thresh),
                hard_thresh=nms_hard_thresh,
                scale_normalized="z_scale_decode_norm" in out,
            )
            idx_list = _tensor_index_list(nms_indices[0]) if len(nms_indices) > 0 else []
            nms_indices_per_t.append(idx_list)
            nms_counts_per_t.append(len(idx_list))

        failure_times = [i for i, count in enumerate(nms_counts_per_t) if count < true_num_objects]
        if failure_times:
            first_failure = int(failure_times[0])
            return {
                "ok": False,
                "failure_reason": "insufficient_nms_particles_any_eval_frame",
                "first_failure_eval_index": first_failure,
                "first_failure_frame": int(frame_idx_list[first_failure]),
                "nms_counts_per_t": nms_counts_per_t,
                "num_slots": n_slots,
                "true_num_objects": int(true_num_objects),
                "score_source_used": resolved_score_source,
                "position_source_used": resolved_position_source,
            }
        selected_indices = [int(v) for v in nms_indices_per_t[0][:true_num_objects]]

    selected_set = set(selected_indices)
    survival_total = max(1, len(frame_idx_list) * true_num_objects)
    survival_count = 0
    for idx_list in nms_indices_per_t:
        idx_set = set(int(v) for v in idx_list)
        survival_count += sum(1 for idx in selected_set if idx in idx_set)

    frame_index_tensor = torch.as_tensor(frame_idx_list, device=positions_all.device, dtype=torch.long)
    selected_tensor = torch.as_tensor(selected_indices, device=positions_all.device, dtype=torch.long)
    positions_selected = positions_all[0].index_select(0, frame_index_tensor).index_select(1, selected_tensor)
    features_selected = out["z_features"][0].index_select(0, frame_index_tensor).index_select(1, selected_tensor)
    alpha_selected = None
    if alpha_mass is not None:
        alpha_selected = alpha_mass[0].index_select(0, frame_index_tensor).index_select(1, selected_tensor)

    return {
        "ok": True,
        "filter_mode": filter_mode,
        "selected_indices": [int(v) for v in selected_indices],
        "positions": positions_selected,
        "features": features_selected,
        "alpha": alpha_selected,
        "nms_counts_per_t": nms_counts_per_t,
        "nms_indices_first_frame": [int(v) for v in nms_indices_per_t[0]],
        "selected_nms_survival_rate": float(survival_count / survival_total),
        "num_slots": n_slots,
        "true_num_objects": int(true_num_objects),
        "score_source_used": resolved_score_source,
        "position_source_used": resolved_position_source,
        "slot_step_px": _trajectory_step_stats_px(positions_selected, h=h, w=w),
        "alpha_stats": _alpha_selected_stats(alpha_selected),
    }


def evaluate_equivariance(
    model: ObjectDynamicsDLP,
    config: Dict,
    translation_root: str,
    metadata: Dict,
    splits: List[str],
    eval_deltas: List[str],
    max_episodes_per_split: Optional[int],
    max_frames_per_episode: Optional[int],
    eval_encoder: bool,
    eval_decoder: bool,
    eval_autoencoder: bool,
    device: torch.device,
    visualization_root: Optional[str],
    max_visualizations_per_delta: int,
    visualize_trajectories: bool,
    visualize_inverse_shift: bool,
    slot_diagnostics: bool = False,
    visualize_slot_diagnostics: bool = False,
    slot_diag_raw_jump_threshold_px: float = 2.0,
    slot_diag_matched_jump_threshold_px: float = 2.0,
    slot_diag_raw_equiv_poor_threshold_px: float = 2.0,
    slot_diag_hungarian_equiv_poor_threshold_px: float = 2.0,
    slot_diag_alpha_low_threshold: float = 0.01,
    slot_diag_assignment_switch_rate_threshold: float = 0.05,
    object_filtered_equivariance: bool = False,
    visualize_object_filtered_equivariance: bool = False,
    object_filter_iou_thresh: float = 0.1,
    object_filter_score_source: str = "auto",
    object_filter_position_source: str = "z",
    object_filter_hard_thresh: Optional[float] = None,
    true_num_objects: Optional[int] = None,
) -> Dict:
    slot_diag_thresholds = {
        "raw_jump_threshold_px": float(slot_diag_raw_jump_threshold_px),
        "matched_jump_threshold_px": float(slot_diag_matched_jump_threshold_px),
        "raw_equiv_poor_threshold_px": float(slot_diag_raw_equiv_poor_threshold_px),
        "hungarian_equiv_poor_threshold_px": float(slot_diag_hungarian_equiv_poor_threshold_px),
        "alpha_low_threshold": float(slot_diag_alpha_low_threshold),
        "assignment_switch_rate_threshold": float(slot_diag_assignment_switch_rate_threshold),
    }
    results = {
        "encoder": {"enabled": bool(eval_encoder), "splits": {}},
        "object_filtered_encoder": {
            "enabled": bool(object_filtered_equivariance),
            "visualize": bool(visualize_object_filtered_equivariance),
            "filtering": {
                "method": "nms_topk_first_eval_frame",
                "iou_thresh": float(object_filter_iou_thresh),
                "score_source": str(object_filter_score_source),
                "position_source": str(object_filter_position_source),
                "hard_thresh": None if object_filter_hard_thresh is None else float(object_filter_hard_thresh),
                "true_num_objects_override": None if true_num_objects is None else int(true_num_objects),
            },
            "splits": {},
        },
        "autoencoder": {"enabled": bool(eval_autoencoder), "splits": {}},
        "decoder": {"enabled": bool(eval_decoder), "splits": {}},
        "trajectory_metrics": {"enabled": True, "splits": {}},
        "visualizations": {
            "enabled": bool(
                visualization_root
                and (
                    visualize_trajectories
                    or visualize_inverse_shift
                    or visualize_slot_diagnostics
                    or visualize_object_filtered_equivariance
                )
            ),
            "root": visualization_root,
            "splits": {},
        },
        "slot_diagnostics": {
            "enabled": bool(slot_diagnostics),
            "visualize": bool(visualize_slot_diagnostics),
            "thresholds": slot_diag_thresholds,
            "splits": {},
        },
    }

    if visualization_root is not None and (
        visualize_trajectories
        or visualize_inverse_shift
        or visualize_slot_diagnostics
        or visualize_object_filtered_equivariance
    ):
        os.makedirs(visualization_root, exist_ok=True)

    t_horizon = int(config["timestep_horizon"])
    num_static_frames = int(config.get("num_static_frames", 4))
    for split in splits:
        split_results_enc = {}
        split_results_ae = {}
        split_results_dec = {}
        split_results_traj = {}
        split_results_viz = {}
        split_results_slot_diag = {}
        split_results_objf = {}

        split_safe = metadata["safe_source_indices"][split]
        zero_label = "dx+000_dy+000"
        if zero_label not in split_safe:
            raise RuntimeError(f"{split}: missing {zero_label} in metadata safe_source_indices.")

        zero_h5_path = os.path.join(translation_root, zero_label, f"{split}.hdf5")
        if not os.path.exists(zero_h5_path):
            raise FileNotFoundError(zero_h5_path)

        zero_src_to_row = {int(src): i for i, src in enumerate(split_safe[zero_label])}

        with h5py.File(zero_h5_path, "r") as f0:
            for delta_label in eval_deltas:
                if delta_label == zero_label:
                    continue
                if delta_label not in split_safe:
                    continue

                delta_h5_path = os.path.join(translation_root, delta_label, f"{split}.hdf5")
                if not os.path.exists(delta_h5_path):
                    raise FileNotFoundError(delta_h5_path)

                dx_px, dy_px = _parse_delta_from_label(delta_label)
                h = int(f0["imgs"].shape[2])
                w = int(f0["imgs"].shape[3])
                delta_model = _delta_px_to_model_yx(dx_px, dy_px, h, w).to(device)

                delta_src_to_row = {int(src): i for i, src in enumerate(split_safe[delta_label])}
                shared_sources = [src for src in split_safe[zero_label] if int(src) in delta_src_to_row]
                if max_episodes_per_split is not None:
                    shared_sources = shared_sources[: max(0, int(max_episodes_per_split))]

                enc_pos_sq_sum = 0.0
                enc_pos_numel = 0
                enc_pos_l2_sum = 0.0
                enc_pos_l2_count = 0
                enc_content_sq_sum = 0.0
                enc_content_numel = 0
                enc_frame_evals = 0

                objf_sources_attempted = 0
                objf_sources_kept = 0
                objf_frame_evals = 0
                objf_pos_sq_sum = 0.0
                objf_pos_numel = 0
                objf_pos_l2_sum = 0.0
                objf_pos_l2_count = 0
                objf_raw_sq_sum = 0.0
                objf_raw_numel = 0
                objf_raw_l2_sum = 0.0
                objf_raw_l2_count = 0
                objf_global_sq_sum = 0.0
                objf_global_numel = 0
                objf_global_l2_sum = 0.0
                objf_global_l2_count = 0
                objf_content_sq_sum = 0.0
                objf_content_numel = 0
                objf_failure_counts = {}
                objf_source_records = []
                objf_viz_paths = []
                objf_viz_count = 0

                ae_mse_sum = 0.0
                ae_frame_evals = 0

                dec_l1_sum = 0.0
                dec_mse_sum = 0.0
                dec_frame_evals = 0

                dec_centroid_err_signed_x_sum = 0.0
                dec_centroid_err_signed_y_sum = 0.0
                dec_centroid_abs_sum = 0.0
                dec_centroid_sq_sum = 0.0
                dec_centroid_component_count = 0
                dec_centroid_slot_count = 0
                dec_centroid_motion_x_sum = 0.0
                dec_centroid_motion_y_sum = 0.0
                dec_centroid_max_abs = 0.0

                # Stage 1b trajectory metrics against shifted-dataset GT positions.
                traj_eval_episodes = 0
                traj_frame_evals = 0
                traj_direct_sq_sum = 0.0
                traj_direct_numel = 0
                traj_set_sq_sum = 0.0
                traj_set_numel = 0
                traj_global_sq_sum = 0.0
                traj_global_numel = 0
                traj_vel_sq_sum = 0.0
                traj_vel_numel = 0
                traj_acc_sq_sum = 0.0
                traj_acc_numel = 0
                traj_acc_pred_sq_sum = 0.0
                traj_acc_gt_sq_sum = 0.0
                traj_identity_switches = 0
                traj_identity_comparisons = 0
                traj_acc_pred_values = []
                traj_acc_gt_values = []

                viz_paths = []
                viz_count = 0
                slot_diag_records = []
                slot_diag_viz_paths = []
                slot_diag_viz_count = 0

                with h5py.File(delta_h5_path, "r") as fd:
                    for src_idx in shared_sources:
                        row0 = zero_src_to_row[int(src_idx)]
                        rowd = delta_src_to_row[int(src_idx)]

                        imgs0 = f0["imgs"][row0]  # [T,H,W,C]
                        imgsd = fd["imgs"][rowd]
                        in_cam0 = f0["in_camera"][row0]  # [T,N]
                        in_camd = fd["in_camera"][rowd]

                        valid_frames = _frame_valid_mask(in_cam0, in_camd)
                        frame_idx = _trim_frames_for_model_horizon(
                            valid_mask=valid_frames,
                            t_horizon=t_horizon,
                            max_frames=max_frames_per_episode,
                        )
                        if len(frame_idx) == 0:
                            continue

                        t_eval = int(frame_idx[-1]) + 1
                        x0 = _to_image_tensor_1btchw(imgs0[:t_eval], device=device)
                        xd = _to_image_tensor_1btchw(imgsd[:t_eval], device=device)

                        with torch.no_grad():
                            out0 = _encode_sequence_model(model, x0, config)
                            outd = _encode_sequence_model(model, xd, config)
                            zf0_decode = _decode_content_features_for_sequence(
                                model, out0, num_static_frames=num_static_frames
                            )
                            zfd_decode = _decode_content_features_for_sequence(
                                model, outd, num_static_frames=num_static_frames
                            )

                        diag_alpha_mass = None
                        if slot_diagnostics:
                            b_diag, t_diag, n_diag = outd["z"].shape[:3]
                            with torch.no_grad():
                                dec_shifted_diag = model.decode_all(
                                    z=outd["z"].reshape(-1, n_diag, 2),
                                    z_features=zfd_decode.reshape(-1, n_diag, zfd_decode.shape[-1]),
                                    z_bg=outd["z_bg"].reshape(-1, outd["z_bg"].shape[-1]),
                                    obj_on=outd["obj_on"].reshape(-1, n_diag),
                                    z_depth=outd["z_depth"].reshape(-1, n_diag, 1),
                                    z_scale=outd.get("z_scale_decode", outd["z_scale"]).reshape(-1, n_diag, 2),
                                )
                            diag_alpha_mass = _alpha_mass_from_decoder_output(
                                dec_shifted_diag, b=b_diag, t=t_diag, n_kp=n_diag
                            )[0]

                        # Stage 1b encoder metric should use final posterior position (z),
                        # not proposal anchors (kp_p).
                        q0 = out0["z"][0]  # [T,N,2], yx
                        qd = outd["z"][0]  # [T,N,2], yx
                        c0 = out0["z_features"][0]  # [T,N,C]
                        cd = outd["z_features"][0]  # [T,N,C]
                        if q0.shape[1] != c0.shape[1] or qd.shape[1] != cd.shape[1]:
                            raise RuntimeError(
                                "Position/content slot count mismatch in checkpoint evaluator: "
                                f"q0={tuple(q0.shape)}, c0={tuple(c0.shape)}, "
                                f"qd={tuple(qd.shape)}, cd={tuple(cd.shape)}"
                            )

                        # --- Stage 1b trajectory metrics (GT comparison) ---
                        gt_xy_all = fd["positions"][rowd][:t_eval].astype(np.float32, copy=False)
                        pred_xy_all = _model_yx_to_pixel_xy(qd[:t_eval], h=h, w=w).detach().cpu().numpy().astype(
                            np.float32, copy=False
                        )
                        pred_xy = pred_xy_all[frame_idx]  # [Tsel,N,2]
                        gt_xy = gt_xy_all[frame_idx]  # [Tsel,K,2]
                        t_sel = int(pred_xy.shape[0])
                        n_pred = int(pred_xy.shape[1]) if pred_xy.ndim == 3 else 0
                        n_gt = int(gt_xy.shape[1]) if gt_xy.ndim == 3 else 0

                        if object_filtered_equivariance:
                            objf_sources_attempted += 1
                            k_true = int(true_num_objects) if true_num_objects is not None else int(n_gt)
                            objf_record = {
                                "source_index": int(src_idx),
                                "true_num_objects": int(k_true),
                                "num_eval_frames": int(len(frame_idx)),
                            }
                            base_filter = _filter_object_slots_for_sequence(
                                out=out0,
                                x=x0,
                                frame_idx=frame_idx,
                                true_num_objects=k_true,
                                h=h,
                                w=w,
                                iou_thresh=float(object_filter_iou_thresh),
                                score_source=object_filter_score_source,
                                position_source=object_filter_position_source,
                                hard_thresh=object_filter_hard_thresh,
                            )
                            shifted_filter = _filter_object_slots_for_sequence(
                                out=outd,
                                x=xd,
                                frame_idx=frame_idx,
                                true_num_objects=k_true,
                                h=h,
                                w=w,
                                iou_thresh=float(object_filter_iou_thresh),
                                score_source=object_filter_score_source,
                                position_source=object_filter_position_source,
                                hard_thresh=object_filter_hard_thresh,
                            )

                            failure_reason = None
                            if not base_filter.get("ok", False):
                                failure_reason = "base_" + str(base_filter.get("failure_reason", "unknown"))
                            elif not shifted_filter.get("ok", False):
                                failure_reason = "shifted_" + str(shifted_filter.get("failure_reason", "unknown"))

                            if failure_reason is not None:
                                objf_failure_counts[failure_reason] = objf_failure_counts.get(failure_reason, 0) + 1
                                objf_record.update(
                                    {
                                        "kept": False,
                                        "failure_reason": failure_reason,
                                        "base_filter": {
                                            k: v
                                            for k, v in base_filter.items()
                                            if k
                                            in {
                                                "failure_reason",
                                                "first_failure_eval_index",
                                                "first_failure_frame",
                                                "nms_counts_per_t",
                                                "num_slots",
                                                "true_num_objects",
                                                "score_source_used",
                                                "position_source_used",
                                            }
                                        },
                                        "shifted_filter": {
                                            k: v
                                            for k, v in shifted_filter.items()
                                            if k
                                            in {
                                                "failure_reason",
                                                "first_failure_eval_index",
                                                "first_failure_frame",
                                                "nms_counts_per_t",
                                                "num_slots",
                                                "true_num_objects",
                                                "score_source_used",
                                                "position_source_used",
                                            }
                                        },
                                    }
                                )
                                objf_source_records.append(objf_record)
                            else:
                                objf_sources_kept += 1
                                q0_obj = base_filter["positions"]
                                qd_obj = shifted_filter["positions"]
                                c0_obj = base_filter["features"]
                                cd_obj = shifted_filter["features"]
                                q_expected_obj = q0_obj + delta_model.view(1, 1, 2)

                                raw_err_px = _model_delta_yx_to_pixel_xy(qd_obj - q_expected_obj, h=h, w=w)
                                objf_raw_sq_sum += float((raw_err_px ** 2).sum().item())
                                objf_raw_numel += int(raw_err_px.numel())
                                objf_raw_l2_sum += float(torch.linalg.norm(raw_err_px, dim=-1).sum().item())
                                objf_raw_l2_count += int(raw_err_px.shape[0] * raw_err_px.shape[1])

                                objf_frame_evals += int(qd_obj.shape[0])
                                objf_source_sq_sum = 0.0
                                objf_source_numel = 0
                                objf_source_l2_sum = 0.0
                                objf_source_l2_count = 0
                                objf_source_content_sq_sum = 0.0
                                objf_source_content_numel = 0
                                objf_traj_shifted_frames = []
                                objf_traj_expected_frames = []

                                for obj_t in range(qd_obj.shape[0]):
                                    pred_idx_np, ref_idx_np = _hungarian_assignment_pred_to_ref(
                                        pred=qd_obj[obj_t],
                                        ref=q_expected_obj[obj_t],
                                    )
                                    pred_idx = torch.from_numpy(pred_idx_np).to(
                                        device=qd_obj.device, dtype=torch.long
                                    )
                                    ref_idx = torch.from_numpy(ref_idx_np).to(
                                        device=qd_obj.device, dtype=torch.long
                                    )
                                    q_shifted_matched = qd_obj[obj_t][pred_idx]
                                    q_expected_matched = q_expected_obj[obj_t][ref_idx]
                                    q_err_px = _model_delta_yx_to_pixel_xy(
                                        q_shifted_matched - q_expected_matched, h=h, w=w
                                    )
                                    objf_pos_sq_sum += float((q_err_px ** 2).sum().item())
                                    objf_pos_numel += int(q_err_px.numel())
                                    objf_pos_l2_sum += float(torch.linalg.norm(q_err_px, dim=-1).sum().item())
                                    objf_pos_l2_count += int(q_err_px.shape[0])
                                    objf_source_sq_sum += float((q_err_px ** 2).sum().item())
                                    objf_source_numel += int(q_err_px.numel())
                                    objf_source_l2_sum += float(torch.linalg.norm(q_err_px, dim=-1).sum().item())
                                    objf_source_l2_count += int(q_err_px.shape[0])

                                    c_err = cd_obj[obj_t][pred_idx] - c0_obj[obj_t][ref_idx]
                                    objf_content_sq_sum += float((c_err ** 2).sum().item())
                                    objf_content_numel += int(c_err.numel())
                                    objf_source_content_sq_sum += float((c_err ** 2).sum().item())
                                    objf_source_content_numel += int(c_err.numel())

                                    if (
                                        visualization_root
                                        and visualize_object_filtered_equivariance
                                        and objf_viz_count < max_visualizations_per_delta
                                    ):
                                        objf_traj_shifted_frames.append(
                                            _model_yx_to_pixel_xy(q_shifted_matched, h=h, w=w)
                                            .detach()
                                            .cpu()
                                            .numpy()
                                        )
                                        objf_traj_expected_frames.append(
                                            _model_yx_to_pixel_xy(q_expected_matched, h=h, w=w)
                                            .detach()
                                            .cpu()
                                            .numpy()
                                        )

                                qd_obj_xy = _model_yx_to_pixel_xy(qd_obj, h=h, w=w)
                                q_expected_obj_xy = _model_yx_to_pixel_xy(q_expected_obj, h=h, w=w)
                                global_cost = (
                                    (qd_obj_xy[:, :, None, :] - q_expected_obj_xy[:, None, :, :]) ** 2
                                ).sum(dim=-1).sum(dim=0)
                                g_pred_idx_np, g_ref_idx_np = linear_sum_assignment(
                                    global_cost.detach().cpu().numpy()
                                )
                                g_pred_idx = torch.from_numpy(g_pred_idx_np.astype(np.int64)).to(
                                    device=qd_obj.device, dtype=torch.long
                                )
                                g_ref_idx = torch.from_numpy(g_ref_idx_np.astype(np.int64)).to(
                                    device=qd_obj.device, dtype=torch.long
                                )
                                global_err_px = _model_delta_yx_to_pixel_xy(
                                    qd_obj[:, g_pred_idx] - q_expected_obj[:, g_ref_idx], h=h, w=w
                                )
                                objf_global_sq_sum += float((global_err_px ** 2).sum().item())
                                objf_global_numel += int(global_err_px.numel())
                                objf_global_l2_sum += float(
                                    torch.linalg.norm(global_err_px, dim=-1).sum().item()
                                )
                                objf_global_l2_count += int(global_err_px.shape[0] * global_err_px.shape[1])

                                objf_record.update(
                                    {
                                        "kept": True,
                                        "base_selected_indices": base_filter["selected_indices"],
                                        "shifted_selected_indices": shifted_filter["selected_indices"],
                                        "base_nms_counts_per_t": base_filter["nms_counts_per_t"],
                                        "shifted_nms_counts_per_t": shifted_filter["nms_counts_per_t"],
                                        "base_nms_indices_first_frame": base_filter["nms_indices_first_frame"],
                                        "shifted_nms_indices_first_frame": shifted_filter[
                                            "nms_indices_first_frame"
                                        ],
                                        "base_selected_nms_survival_rate": base_filter[
                                            "selected_nms_survival_rate"
                                        ],
                                        "shifted_selected_nms_survival_rate": shifted_filter[
                                            "selected_nms_survival_rate"
                                        ],
                                        "base_filter_mode": base_filter["filter_mode"],
                                        "shifted_filter_mode": shifted_filter["filter_mode"],
                                        "score_source_used": shifted_filter["score_source_used"],
                                        "position_source_used": shifted_filter["position_source_used"],
                                        "framewise_hungarian_rmse_px": float(
                                            np.sqrt(objf_source_sq_sum / max(1, objf_source_numel))
                                        ),
                                        "framewise_hungarian_mean_l2_px": float(
                                            objf_source_l2_sum / max(1, objf_source_l2_count)
                                        ),
                                        "raw_index_rmse_px": float(
                                            np.sqrt(float((raw_err_px ** 2).sum().item()) / max(1, raw_err_px.numel()))
                                        ),
                                        "raw_index_mean_l2_px": float(
                                            torch.linalg.norm(raw_err_px, dim=-1).sum().item()
                                            / max(1, raw_err_px.shape[0] * raw_err_px.shape[1])
                                        ),
                                        "global_identity_rmse_px": float(
                                            np.sqrt(float((global_err_px ** 2).sum().item()) / max(1, global_err_px.numel()))
                                        ),
                                        "global_identity_mean_l2_px": float(
                                            torch.linalg.norm(global_err_px, dim=-1).sum().item()
                                            / max(1, global_err_px.shape[0] * global_err_px.shape[1])
                                        ),
                                        "content_mse": float(
                                            objf_source_content_sq_sum / max(1, objf_source_content_numel)
                                        ),
                                        "base_slot_step_px": base_filter["slot_step_px"],
                                        "shifted_slot_step_px": shifted_filter["slot_step_px"],
                                        "base_alpha": base_filter["alpha_stats"],
                                        "shifted_alpha": shifted_filter["alpha_stats"],
                                    }
                                )
                                objf_source_records.append(objf_record)

                                if (
                                    visualization_root
                                    and visualize_object_filtered_equivariance
                                    and objf_viz_count < max_visualizations_per_delta
                                    and len(objf_traj_shifted_frames) > 1
                                    and len(objf_traj_shifted_frames) == len(objf_traj_expected_frames)
                                ):
                                    delta_viz_dir = os.path.join(visualization_root, split, delta_label)
                                    os.makedirs(delta_viz_dir, exist_ok=True)
                                    objf_path = os.path.join(
                                        delta_viz_dir,
                                        f"object_filtered_trajectory_src{int(src_idx):05d}.gif",
                                    )
                                    _create_trajectory_video_comparison(
                                        shifted_positions_xy=np.stack(objf_traj_shifted_frames, axis=0),
                                        expected_positions_xy=np.stack(objf_traj_expected_frames, axis=0),
                                        save_path=objf_path,
                                        title_prefix=f"{split} {delta_label} src={int(src_idx)} object-filtered",
                                        legend_label_first="Filtered Shifted Encoded",
                                        legend_label_second="Filtered Base + True Delta",
                                    )
                                    objf_viz_paths.append(os.path.abspath(objf_path))

                                    raw_obj_shifted = (
                                        _model_yx_to_pixel_xy(qd_obj, h=h, w=w).detach().cpu().numpy()
                                    )
                                    raw_obj_expected = (
                                        _model_yx_to_pixel_xy(q_expected_obj, h=h, w=w).detach().cpu().numpy()
                                    )
                                    alpha_obj = (
                                        shifted_filter["alpha"].detach().cpu().numpy()
                                        if shifted_filter["alpha"] is not None
                                        else None
                                    )
                                    raw_obj_path = os.path.join(
                                        delta_viz_dir,
                                        f"object_filtered_raw_slots_src{int(src_idx):05d}.gif",
                                    )
                                    _create_raw_slot_trajectory_gif(
                                        shifted_positions_xy=raw_obj_shifted,
                                        expected_positions_xy=raw_obj_expected,
                                        save_path=raw_obj_path,
                                        title_prefix=f"{split} {delta_label} src={int(src_idx)} object-filtered raw",
                                        alpha_values=alpha_obj,
                                        alpha_low_threshold=slot_diag_alpha_low_threshold,
                                    )
                                    objf_viz_paths.append(os.path.abspath(raw_obj_path))
                                    objf_viz_count += 1

                        if t_sel > 0 and n_pred > 0 and n_gt > 0:
                            traj_eval_episodes += 1
                            traj_frame_evals += t_sel

                            # Direct slot-order RMSE (position RMSE).
                            n_direct = min(n_pred, n_gt)
                            if n_direct > 0:
                                diff_direct = pred_xy[:, :n_direct, :] - gt_xy[:, :n_direct, :]
                                traj_direct_sq_sum += float(np.sum(diff_direct ** 2, dtype=np.float64))
                                traj_direct_numel += int(diff_direct.size)

                            # Framewise set-matched RMSE + identity switches.
                            prev_map = None
                            for ti_set in range(t_sel):
                                pred_t = torch.from_numpy(pred_xy[ti_set])
                                gt_t = torch.from_numpy(gt_xy[ti_set])
                                prow, gcol = _hungarian_assignment_pred_to_ref(pred_t, gt_t)
                                if len(prow) > 0:
                                    diff_set = pred_xy[ti_set, prow, :] - gt_xy[ti_set, gcol, :]
                                    traj_set_sq_sum += float(np.sum(diff_set ** 2, dtype=np.float64))
                                    traj_set_numel += int(diff_set.size)
                                cur_map = {int(p): int(g) for p, g in zip(prow, gcol)}
                                if prev_map is not None:
                                    common_pred = [p for p in cur_map.keys() if p in prev_map]
                                    traj_identity_comparisons += int(len(common_pred))
                                    traj_identity_switches += int(
                                        sum(1 for p in common_pred if prev_map[p] != cur_map[p])
                                    )
                                prev_map = cur_map

                            # Global identity-matched metrics (single assignment over all frames).
                            pred_ten = torch.from_numpy(pred_xy)
                            gt_ten = torch.from_numpy(gt_xy)
                            global_cost = ((pred_ten[:, :, None, :] - gt_ten[:, None, :, :]) ** 2).sum(-1).sum(0)
                            g_pred_idx, g_gt_idx = linear_sum_assignment(global_cost.detach().cpu().numpy())
                            g_pred_idx = g_pred_idx.astype(np.int64)
                            g_gt_idx = g_gt_idx.astype(np.int64)
                            if len(g_pred_idx) > 0:
                                pred_g = pred_xy[:, g_pred_idx, :]
                                gt_g = gt_xy[:, g_gt_idx, :]
                                diff_global = pred_g - gt_g
                                traj_global_sq_sum += float(np.sum(diff_global ** 2, dtype=np.float64))
                                traj_global_numel += int(diff_global.size)

                                if t_sel >= 2:
                                    pred_v = np.diff(pred_g, axis=0)
                                    gt_v = np.diff(gt_g, axis=0)
                                    diff_v = pred_v - gt_v
                                    traj_vel_sq_sum += float(np.sum(diff_v ** 2, dtype=np.float64))
                                    traj_vel_numel += int(diff_v.size)

                                if t_sel >= 3:
                                    pred_v = np.diff(pred_g, axis=0)
                                    gt_v = np.diff(gt_g, axis=0)
                                    pred_a = np.diff(pred_v, axis=0)
                                    gt_a = np.diff(gt_v, axis=0)
                                    diff_a = pred_a - gt_a
                                    traj_acc_sq_sum += float(np.sum(diff_a ** 2, dtype=np.float64))
                                    traj_acc_numel += int(diff_a.size)
                                    traj_acc_pred_sq_sum += float(np.sum(pred_a ** 2, dtype=np.float64))
                                    traj_acc_gt_sq_sum += float(np.sum(gt_a ** 2, dtype=np.float64))
                                    traj_acc_pred_values.append(pred_a.reshape(-1))
                                    traj_acc_gt_values.append(gt_a.reshape(-1))
                        # --- end Stage 1b trajectory metrics ---

                        do_traj_viz = bool(
                            visualization_root
                            and visualize_trajectories
                            and eval_encoder
                            and viz_count < max_visualizations_per_delta
                        )
                        do_inv_viz = bool(
                            visualization_root
                            and visualize_inverse_shift
                            and eval_decoder
                            and viz_count < max_visualizations_per_delta
                        )
                        do_any_viz = do_traj_viz or do_inv_viz

                        traj_expected_frames = []
                        traj_shifted_frames = []
                        inv_base_frames = []
                        inv_delta_frames = []
                        diag_raw_shifted_frames = []
                        diag_raw_expected_frames = []
                        diag_matched_shifted_frames = []
                        diag_mappings = []
                        diag_alpha_frames = []
                        diag_raw_equiv_sq_sum = 0.0
                        diag_raw_equiv_numel = 0
                        diag_raw_equiv_l2_sum = 0.0
                        diag_raw_equiv_l2_count = 0
                        diag_hungarian_equiv_sq_sum = 0.0
                        diag_hungarian_equiv_numel = 0
                        diag_hungarian_equiv_l2_sum = 0.0
                        diag_hungarian_equiv_l2_count = 0

                        for t in frame_idx:
                            ti = int(t)

                            q_expected_t = q0[ti] + delta_model
                            q_shifted_t = qd[ti]
                            pred_idx_np, ref_idx_np = _hungarian_assignment_pred_to_ref(
                                pred=q_shifted_t, ref=q_expected_t
                            )
                            pred_idx = torch.from_numpy(pred_idx_np).to(
                                device=q_shifted_t.device, dtype=torch.long
                            )
                            ref_idx = torch.from_numpy(ref_idx_np).to(
                                device=q_shifted_t.device, dtype=torch.long
                            )

                            q_shifted_matched_t = q_shifted_t[pred_idx]
                            q_expected_matched_t = q_expected_t[ref_idx]

                            if slot_diagnostics:
                                q_raw_err_model = q_shifted_t - q_expected_t
                                q_raw_err_px_xy = _model_delta_yx_to_pixel_xy(q_raw_err_model, h=h, w=w)
                                diag_raw_equiv_sq_sum += float((q_raw_err_px_xy ** 2).sum().item())
                                diag_raw_equiv_numel += int(q_raw_err_px_xy.numel())
                                diag_raw_equiv_l2_sum += float(
                                    torch.linalg.norm(q_raw_err_px_xy, dim=-1).sum().item()
                                )
                                diag_raw_equiv_l2_count += int(q_raw_err_px_xy.shape[0])

                                q_hung_err_model = q_shifted_matched_t - q_expected_matched_t
                                q_hung_err_px_xy = _model_delta_yx_to_pixel_xy(q_hung_err_model, h=h, w=w)
                                diag_hungarian_equiv_sq_sum += float((q_hung_err_px_xy ** 2).sum().item())
                                diag_hungarian_equiv_numel += int(q_hung_err_px_xy.numel())
                                diag_hungarian_equiv_l2_sum += float(
                                    torch.linalg.norm(q_hung_err_px_xy, dim=-1).sum().item()
                                )
                                diag_hungarian_equiv_l2_count += int(q_hung_err_px_xy.shape[0])

                                diag_raw_expected_frames.append(
                                    _model_yx_to_pixel_xy(q_expected_t, h=h, w=w).detach().cpu().numpy()
                                )
                                diag_raw_shifted_frames.append(
                                    _model_yx_to_pixel_xy(q_shifted_t, h=h, w=w).detach().cpu().numpy()
                                )
                                diag_matched_shifted_frames.append(
                                    _model_yx_to_pixel_xy(q_shifted_matched_t, h=h, w=w).detach().cpu().numpy()
                                )
                                diag_mappings.append(
                                    [(int(p), int(r)) for p, r in zip(pred_idx_np.tolist(), ref_idx_np.tolist())]
                                )
                                if diag_alpha_mass is not None:
                                    diag_alpha_frames.append(diag_alpha_mass[ti].detach().cpu().numpy())

                            if eval_encoder:
                                q_err_model = q_shifted_matched_t - q_expected_matched_t
                                q_err_px_xy = _model_delta_yx_to_pixel_xy(q_err_model, h=h, w=w)
                                enc_pos_sq_sum += float((q_err_px_xy ** 2).sum().item())
                                enc_pos_numel += int(q_err_px_xy.numel())
                                enc_pos_l2_sum += float(torch.linalg.norm(q_err_px_xy, dim=-1).sum().item())
                                enc_pos_l2_count += int(q_err_px_xy.shape[0])

                                c_shifted_matched = cd[ti][pred_idx]
                                c_base_matched = c0[ti][ref_idx]
                                c_err = c_shifted_matched - c_base_matched
                                enc_content_sq_sum += float((c_err ** 2).sum().item())
                                enc_content_numel += int(c_err.numel())
                                enc_frame_evals += 1

                            if do_traj_viz:
                                q_expected_xy_px = _model_yx_to_pixel_xy(q_expected_matched_t, h=h, w=w)
                                q_shifted_xy_px = _model_yx_to_pixel_xy(q_shifted_matched_t, h=h, w=w)
                                traj_expected_frames.append(q_expected_xy_px.detach().cpu().numpy())
                                traj_shifted_frames.append(q_shifted_xy_px.detach().cpu().numpy())

                            need_dec0 = bool(eval_decoder or eval_autoencoder or do_inv_viz)
                            if need_dec0:
                                z0_t = out0["z"][0, ti].unsqueeze(0)  # [1,N,2]
                                zf0_t = zf0_decode[0, ti].unsqueeze(0)
                                zbg0_t = out0["z_bg"][0, ti].unsqueeze(0)
                                obj0_t = out0["obj_on"][0, ti].unsqueeze(0)
                                zdepth0_t = out0["z_depth"][0, ti].unsqueeze(0)
                                zscale0_t = out0.get("z_scale_decode", out0["z_scale"])[0, ti].unsqueeze(0)

                                with torch.no_grad():
                                    dec0 = model.decode_all(
                                        z=z0_t,
                                        z_features=zf0_t,
                                        z_bg=zbg0_t,
                                        obj_on=obj0_t,
                                        z_depth=zdepth0_t,
                                        z_scale=zscale0_t,
                                    )
                                rec0 = dec0["rec"]
                            else:
                                dec0 = None
                                rec0 = None

                            if eval_autoencoder:
                                zd_t = outd["z"][0, ti].unsqueeze(0)
                                zfd_t = zfd_decode[0, ti].unsqueeze(0)
                                zbgd_t = outd["z_bg"][0, ti].unsqueeze(0)
                                objd_t = outd["obj_on"][0, ti].unsqueeze(0)
                                zdepthd_t = outd["z_depth"][0, ti].unsqueeze(0)
                                zscaled_t = outd.get("z_scale_decode", outd["z_scale"])[0, ti].unsqueeze(0)

                                with torch.no_grad():
                                    dec_shifted_video = model.decode_all(
                                        z=zd_t,
                                        z_features=zfd_t,
                                        z_bg=zbgd_t,
                                        obj_on=objd_t,
                                        z_depth=zdepthd_t,
                                        z_scale=zscaled_t,
                                    )
                                rec_shifted_video = dec_shifted_video["rec"]
                                rec_ref_ae = _translate_pixels(rec0, dx_px=dx_px, dy_px=dy_px)
                                ae_mse_sum += float(((rec_shifted_video - rec_ref_ae) ** 2).mean().item())
                                ae_frame_evals += 1

                            if eval_decoder:
                                z_shift = out0["z"][0, ti].unsqueeze(0) + delta_model.view(1, 1, 2)
                                zf0_t = zf0_decode[0, ti].unsqueeze(0)
                                zbg0_t = out0["z_bg"][0, ti].unsqueeze(0)
                                obj0_t = out0["obj_on"][0, ti].unsqueeze(0)
                                zdepth0_t = out0["z_depth"][0, ti].unsqueeze(0)
                                zscale0_t = out0.get("z_scale_decode", out0["z_scale"])[0, ti].unsqueeze(0)

                                with torch.no_grad():
                                    dec_delta = model.decode_all(
                                        z=z_shift,
                                        z_features=zf0_t,
                                        z_bg=zbg0_t,
                                        obj_on=obj0_t,
                                        z_depth=zdepth0_t,
                                        z_scale=zscale0_t,
                                    )

                                rec_delta = dec_delta["rec"]
                                rec_ref = _translate_pixels(rec0, dx_px=dx_px, dy_px=dy_px)
                                dec_l1_sum += float(torch.abs(rec_delta - rec_ref).mean().item())
                                dec_mse_sum += float(((rec_delta - rec_ref) ** 2).mean().item())
                                dec_frame_evals += 1

                                c0_xy, valid0 = _centroids_xy_from_alpha(dec0["alpha_masks"])
                                c1_xy, valid1 = _centroids_xy_from_alpha(dec_delta["alpha_masks"])
                                valid_slots = torch.logical_and(valid0, valid1)
                                if torch.any(valid_slots):
                                    delta_xy = torch.tensor(
                                        [float(dx_px), float(dy_px)],
                                        dtype=c0_xy.dtype,
                                        device=c0_xy.device,
                                    )
                                    motion_xy = c1_xy[valid_slots] - c0_xy[valid_slots]
                                    cerr_xy = motion_xy - delta_xy

                                    dec_centroid_motion_x_sum += float(motion_xy[:, 0].sum().item())
                                    dec_centroid_motion_y_sum += float(motion_xy[:, 1].sum().item())
                                    dec_centroid_err_signed_x_sum += float(cerr_xy[:, 0].sum().item())
                                    dec_centroid_err_signed_y_sum += float(cerr_xy[:, 1].sum().item())
                                    dec_centroid_abs_sum += float(torch.abs(cerr_xy).sum().item())
                                    dec_centroid_sq_sum += float((cerr_xy ** 2).sum().item())
                                    dec_centroid_component_count += int(cerr_xy.numel())
                                    dec_centroid_slot_count += int(cerr_xy.shape[0])
                                    dec_centroid_max_abs = max(
                                        dec_centroid_max_abs,
                                        float(torch.abs(cerr_xy).max().item()),
                                    )

                                if do_inv_viz:
                                    inv_base_frames.append(rec0[0].detach().cpu())
                                    inv_delta_frames.append(rec_delta[0].detach().cpu())

                        # end frame loop

                        slot_diag_record = None
                        if slot_diagnostics and len(diag_raw_shifted_frames) > 0:
                            raw_shifted_np = np.stack(diag_raw_shifted_frames, axis=0)
                            raw_expected_np = np.stack(diag_raw_expected_frames, axis=0)
                            matched_shifted_np = np.stack(diag_matched_shifted_frames, axis=0)
                            alpha_np = (
                                np.stack(diag_alpha_frames, axis=0)
                                if len(diag_alpha_frames) == len(diag_raw_shifted_frames)
                                else None
                            )

                            if raw_shifted_np.shape[0] >= 2:
                                raw_steps = np.linalg.norm(np.diff(raw_shifted_np, axis=0), axis=-1)
                                matched_steps = np.linalg.norm(np.diff(matched_shifted_np, axis=0), axis=-1)
                                raw_slot_step_max_px = float(np.max(raw_steps))
                                raw_slot_step_mean_px = float(np.mean(raw_steps))
                                matched_curve_step_max_px = float(np.max(matched_steps))
                                matched_curve_step_mean_px = float(np.mean(matched_steps))
                                raw_slot_step_max_px_by_slot = [
                                    float(v) for v in np.max(raw_steps, axis=0).tolist()
                                ]
                                raw_slot_step_mean_px_by_slot = [
                                    float(v) for v in np.mean(raw_steps, axis=0).tolist()
                                ]
                            else:
                                raw_steps = np.empty((0, raw_shifted_np.shape[1]), dtype=np.float32)
                                matched_steps = np.empty((0, raw_shifted_np.shape[1]), dtype=np.float32)
                                raw_slot_step_max_px = None
                                raw_slot_step_mean_px = None
                                matched_curve_step_max_px = None
                                matched_curve_step_mean_px = None
                                raw_slot_step_max_px_by_slot = []
                                raw_slot_step_mean_px_by_slot = []

                            assignment_switches = 0
                            assignment_comparisons = 0
                            for prev_map, cur_map in zip(diag_mappings[:-1], diag_mappings[1:]):
                                for prev_pair, cur_pair in zip(prev_map, cur_map):
                                    assignment_comparisons += 1
                                    if prev_pair != cur_pair:
                                        assignment_switches += 1
                            assignment_switch_rate = float(
                                assignment_switches / max(1, assignment_comparisons)
                            )

                            alpha_summary = None
                            alpha_at_raw_jump_mean = None
                            alpha_at_raw_jump_min = None
                            alpha_at_raw_jump_max = None
                            if alpha_np is not None:
                                alpha_summary = {
                                    "mean": float(np.mean(alpha_np)),
                                    "min": float(np.min(alpha_np)),
                                    "max": float(np.max(alpha_np)),
                                    "mean_by_slot": [float(v) for v in np.mean(alpha_np, axis=0).tolist()],
                                    "max_by_slot": [float(v) for v in np.max(alpha_np, axis=0).tolist()],
                                }
                                if raw_steps.size > 0:
                                    alpha_pair = 0.5 * (alpha_np[:-1] + alpha_np[1:])
                                    raw_jump_mask = raw_steps > slot_diag_raw_jump_threshold_px
                                    if np.any(raw_jump_mask):
                                        alpha_jump = alpha_pair[raw_jump_mask]
                                    else:
                                        top_idx = np.unravel_index(int(np.argmax(raw_steps)), raw_steps.shape)
                                        alpha_jump = np.asarray([alpha_pair[top_idx]], dtype=np.float64)
                                    alpha_at_raw_jump_mean = float(np.mean(alpha_jump))
                                    alpha_at_raw_jump_min = float(np.min(alpha_jump))
                                    alpha_at_raw_jump_max = float(np.max(alpha_jump))

                            raw_index_equiv_rmse_px = (
                                float(np.sqrt(diag_raw_equiv_sq_sum / max(1, diag_raw_equiv_numel)))
                                if diag_raw_equiv_numel > 0
                                else None
                            )
                            raw_index_equiv_mean_l2_px = (
                                float(diag_raw_equiv_l2_sum / max(1, diag_raw_equiv_l2_count))
                                if diag_raw_equiv_l2_count > 0
                                else None
                            )
                            hungarian_equiv_rmse_px = (
                                float(np.sqrt(diag_hungarian_equiv_sq_sum / max(1, diag_hungarian_equiv_numel)))
                                if diag_hungarian_equiv_numel > 0
                                else None
                            )
                            hungarian_equiv_mean_l2_px = (
                                float(diag_hungarian_equiv_l2_sum / max(1, diag_hungarian_equiv_l2_count))
                                if diag_hungarian_equiv_l2_count > 0
                                else None
                            )

                            classification, classification_flags = _slot_diag_classification(
                                raw_slot_step_max_px=raw_slot_step_max_px,
                                matched_curve_step_max_px=matched_curve_step_max_px,
                                assignment_switch_rate=assignment_switch_rate,
                                raw_index_equiv_mean_l2_px=raw_index_equiv_mean_l2_px,
                                hungarian_equiv_mean_l2_px=hungarian_equiv_mean_l2_px,
                                alpha_at_raw_jump_mean=alpha_at_raw_jump_mean,
                                raw_jump_threshold_px=slot_diag_raw_jump_threshold_px,
                                matched_jump_threshold_px=slot_diag_matched_jump_threshold_px,
                                raw_equiv_poor_threshold_px=slot_diag_raw_equiv_poor_threshold_px,
                                hungarian_equiv_poor_threshold_px=slot_diag_hungarian_equiv_poor_threshold_px,
                                alpha_low_threshold=slot_diag_alpha_low_threshold,
                                assignment_switch_rate_threshold=slot_diag_assignment_switch_rate_threshold,
                            )

                            slot_diag_record = {
                                "source_index": int(src_idx),
                                "num_frames": int(len(diag_raw_shifted_frames)),
                                "num_slots": int(raw_shifted_np.shape[1]),
                                "classification": classification,
                                "classification_flags": classification_flags,
                                "raw_slot_step_max_px": raw_slot_step_max_px,
                                "raw_slot_step_mean_px": raw_slot_step_mean_px,
                                "raw_slot_step_max_px_by_slot": raw_slot_step_max_px_by_slot,
                                "raw_slot_step_mean_px_by_slot": raw_slot_step_mean_px_by_slot,
                                "matched_curve_step_max_px": matched_curve_step_max_px,
                                "matched_curve_step_mean_px": matched_curve_step_mean_px,
                                "assignment_switches": int(assignment_switches),
                                "assignment_comparisons": int(assignment_comparisons),
                                "assignment_switch_rate": assignment_switch_rate,
                                "raw_index_equiv_rmse_px": raw_index_equiv_rmse_px,
                                "raw_index_equiv_mean_l2_px": raw_index_equiv_mean_l2_px,
                                "hungarian_equiv_rmse_px": hungarian_equiv_rmse_px,
                                "hungarian_equiv_mean_l2_px": hungarian_equiv_mean_l2_px,
                                "alpha_mass": alpha_summary,
                                "alpha_at_raw_jump_mean": alpha_at_raw_jump_mean,
                                "alpha_at_raw_jump_min": alpha_at_raw_jump_min,
                                "alpha_at_raw_jump_max": alpha_at_raw_jump_max,
                            }
                            slot_diag_records.append(slot_diag_record)

                        episode_viz_paths = []
                        if do_traj_viz and len(traj_expected_frames) > 1 and len(traj_expected_frames) == len(traj_shifted_frames):
                            delta_viz_dir = os.path.join(visualization_root, split, delta_label)
                            os.makedirs(delta_viz_dir, exist_ok=True)
                            traj_path = os.path.join(
                                delta_viz_dir,
                                f"trajectory_comparison_src{int(src_idx):05d}.gif",
                            )
                            _create_trajectory_video_comparison(
                                shifted_positions_xy=np.stack(traj_shifted_frames, axis=0),
                                expected_positions_xy=np.stack(traj_expected_frames, axis=0),
                                save_path=traj_path,
                                title_prefix=f"{split} {delta_label} src={int(src_idx)}",
                                legend_label_first="Shifted Encoded",
                                legend_label_second="Base + True Delta",
                            )
                            episode_viz_paths.append(os.path.abspath(traj_path))

                        if do_inv_viz and len(inv_base_frames) > 1 and len(inv_base_frames) == len(inv_delta_frames):
                            delta_viz_dir = os.path.join(visualization_root, split, delta_label)
                            os.makedirs(delta_viz_dir, exist_ok=True)
                            inv_path = os.path.join(
                                delta_viz_dir,
                                f"inverse_shift_src{int(src_idx):05d}.gif",
                            )
                            _create_inverse_shift_triptych_gif(
                                base_rec_frames_chw=inv_base_frames,
                                delta_rec_frames_chw=inv_delta_frames,
                                dx_px=dx_px,
                                dy_px=dy_px,
                                save_path=inv_path,
                            )
                            episode_viz_paths.append(os.path.abspath(inv_path))

                        if (
                            slot_diag_record is not None
                            and visualize_slot_diagnostics
                            and visualization_root
                            and slot_diag_viz_count < max_visualizations_per_delta
                            and raw_shifted_np.shape[0] > 1
                        ):
                            delta_viz_dir = os.path.join(visualization_root, split, delta_label)
                            os.makedirs(delta_viz_dir, exist_ok=True)
                            raw_path = os.path.join(
                                delta_viz_dir,
                                f"raw_slot_trajectory_src{int(src_idx):05d}.gif",
                            )
                            _create_raw_slot_trajectory_gif(
                                shifted_positions_xy=raw_shifted_np,
                                expected_positions_xy=raw_expected_np,
                                save_path=raw_path,
                                title_prefix=f"{split} {delta_label} src={int(src_idx)} raw slots",
                                alpha_values=None,
                                alpha_low_threshold=slot_diag_alpha_low_threshold,
                            )
                            slot_diag_viz_paths.append(os.path.abspath(raw_path))

                            if alpha_np is not None:
                                raw_alpha_path = os.path.join(
                                    delta_viz_dir,
                                    f"raw_slot_trajectory_alpha_src{int(src_idx):05d}.gif",
                                )
                                _create_raw_slot_trajectory_gif(
                                    shifted_positions_xy=raw_shifted_np,
                                    expected_positions_xy=raw_expected_np,
                                    save_path=raw_alpha_path,
                                    title_prefix=f"{split} {delta_label} src={int(src_idx)} raw slots alpha",
                                    alpha_values=alpha_np,
                                    alpha_low_threshold=slot_diag_alpha_low_threshold,
                                )
                                slot_diag_viz_paths.append(os.path.abspath(raw_alpha_path))

                            slot_diag_viz_count += 1

                        if episode_viz_paths:
                            viz_paths.extend(episode_viz_paths)
                            viz_count += 1

                if eval_encoder:
                    split_results_enc[delta_label] = {
                        "num_shared_episodes": int(len(shared_sources)),
                        "num_frame_evals": int(enc_frame_evals),
                        "E_enc_pos_rmse_px": float(np.sqrt(enc_pos_sq_sum / max(1, enc_pos_numel))),
                        "E_enc_pos_mean_l2_px": float(enc_pos_l2_sum / max(1, enc_pos_l2_count)),
                        "E_enc_content_mse": float(enc_content_sq_sum / max(1, enc_content_numel)),
                        "delta_px": [int(dx_px), int(dy_px)],
                        "delta_model_yx_norm": [
                            float(delta_model[0].item()),
                            float(delta_model[1].item()),
                        ],
                    }

                if object_filtered_equivariance:
                    kept_records = [rec for rec in objf_source_records if rec.get("kept", False)]
                    split_results_objf[delta_label] = {
                        "num_shared_episodes": int(len(shared_sources)),
                        "num_attempted_episodes": int(objf_sources_attempted),
                        "num_kept_episodes": int(objf_sources_kept),
                        "num_filtered_out_episodes": int(objf_sources_attempted - objf_sources_kept),
                        "filtered_fraction": float(
                            (objf_sources_attempted - objf_sources_kept) / max(1, objf_sources_attempted)
                        ),
                        "num_frame_evals": int(objf_frame_evals),
                        "E_obj_enc_pos_rmse_px": float(np.sqrt(objf_pos_sq_sum / max(1, objf_pos_numel))),
                        "E_obj_enc_pos_mean_l2_px": float(objf_pos_l2_sum / max(1, objf_pos_l2_count)),
                        "E_obj_enc_content_mse": float(objf_content_sq_sum / max(1, objf_content_numel)),
                        "E_obj_raw_index_rmse_px": float(np.sqrt(objf_raw_sq_sum / max(1, objf_raw_numel))),
                        "E_obj_raw_index_mean_l2_px": float(objf_raw_l2_sum / max(1, objf_raw_l2_count)),
                        "E_obj_global_identity_rmse_px": float(
                            np.sqrt(objf_global_sq_sum / max(1, objf_global_numel))
                        ),
                        "E_obj_global_identity_mean_l2_px": float(
                            objf_global_l2_sum / max(1, objf_global_l2_count)
                        ),
                        "failure_counts": objf_failure_counts,
                        "aggregate": {
                            "shifted_slot_step_mean_px": _summary_stats(
                                [
                                    rec["shifted_slot_step_px"]["mean"]
                                    for rec in kept_records
                                    if rec["shifted_slot_step_px"]["mean"] is not None
                                ]
                            ),
                            "shifted_slot_step_max_px": _summary_stats(
                                [
                                    rec["shifted_slot_step_px"]["max"]
                                    for rec in kept_records
                                    if rec["shifted_slot_step_px"]["max"] is not None
                                ]
                            ),
                            "base_selected_nms_survival_rate": _summary_stats(
                                [rec["base_selected_nms_survival_rate"] for rec in kept_records]
                            ),
                            "shifted_selected_nms_survival_rate": _summary_stats(
                                [rec["shifted_selected_nms_survival_rate"] for rec in kept_records]
                            ),
                            "shifted_alpha_mean": _summary_stats(
                                [
                                    rec["shifted_alpha"]["mean"]
                                    for rec in kept_records
                                    if rec.get("shifted_alpha") is not None
                                ]
                            ),
                        },
                        "sources": objf_source_records,
                        "visualization_files": objf_viz_paths,
                        "delta_px": [int(dx_px), int(dy_px)],
                        "delta_model_yx_norm": [
                            float(delta_model[0].item()),
                            float(delta_model[1].item()),
                        ],
                    }

                if eval_autoencoder:
                    split_results_ae[delta_label] = {
                        "num_shared_episodes": int(len(shared_sources)),
                        "num_frame_evals": int(ae_frame_evals),
                        "E_ae_equiv_mse": float(ae_mse_sum / max(1, ae_frame_evals)),
                        "delta_px": [int(dx_px), int(dy_px)],
                    }

                if eval_decoder:
                    split_results_dec[delta_label] = {
                        "num_shared_episodes": int(len(shared_sources)),
                        "num_frame_evals": int(dec_frame_evals),
                        "E_dec_mse": float(dec_mse_sum / max(1, dec_frame_evals)),
                        "E_dec_l1": float(dec_l1_sum / max(1, dec_frame_evals)),
                        "centroid_motion_mean_px": [
                            float(dec_centroid_motion_x_sum / max(1, dec_centroid_slot_count)),
                            float(dec_centroid_motion_y_sum / max(1, dec_centroid_slot_count)),
                        ],
                        "centroid_error_signed_mean_px": [
                            float(dec_centroid_err_signed_x_sum / max(1, dec_centroid_slot_count)),
                            float(dec_centroid_err_signed_y_sum / max(1, dec_centroid_slot_count)),
                        ],
                        "centroid_error_abs_mean_px": float(
                            dec_centroid_abs_sum / max(1, dec_centroid_component_count)
                        ),
                        "centroid_error_rmse_px": float(
                            np.sqrt(dec_centroid_sq_sum / max(1, dec_centroid_component_count))
                        ),
                        "centroid_error_max_abs_px": float(dec_centroid_max_abs),
                        "num_centroid_slots": int(dec_centroid_slot_count),
                        "num_centroid_components": int(dec_centroid_component_count),
                        "delta_px": [int(dx_px), int(dy_px)],
                    }

                accel_corr = None
                if traj_acc_pred_values and traj_acc_gt_values:
                    acc_pred_all = np.concatenate(traj_acc_pred_values, axis=0)
                    acc_gt_all = np.concatenate(traj_acc_gt_values, axis=0)
                    if acc_pred_all.size >= 2 and np.std(acc_pred_all) > 0 and np.std(acc_gt_all) > 0:
                        accel_corr = float(np.corrcoef(acc_pred_all, acc_gt_all)[0, 1])

                accel_rms_ratio = None
                if traj_acc_numel > 0 and traj_acc_gt_sq_sum > 0:
                    pred_rms = float(np.sqrt(traj_acc_pred_sq_sum / traj_acc_numel))
                    gt_rms = float(np.sqrt(traj_acc_gt_sq_sum / traj_acc_numel))
                    if gt_rms > 0:
                        accel_rms_ratio = float(pred_rms / gt_rms)

                filtering_stats = _load_filtering_report_split(
                    translation_root=translation_root,
                    delta_label=delta_label,
                    split=split,
                )
                split_results_traj[delta_label] = {
                    "num_shared_episodes": int(len(shared_sources)),
                    "num_eval_episodes": int(traj_eval_episodes),
                    "num_frame_evals": int(traj_frame_evals),
                    "position_rmse_px": float(np.sqrt(traj_direct_sq_sum / max(1, traj_direct_numel))),
                    "set_matched_position_rmse_px": float(np.sqrt(traj_set_sq_sum / max(1, traj_set_numel))),
                    "global_identity_matched_rmse_px": float(
                        np.sqrt(traj_global_sq_sum / max(1, traj_global_numel))
                    ),
                    "velocity_rmse_px_per_frame": float(np.sqrt(traj_vel_sq_sum / max(1, traj_vel_numel))),
                    "acceleration_rmse_px_per_frame2": float(np.sqrt(traj_acc_sq_sum / max(1, traj_acc_numel))),
                    "acceleration_pearson": accel_corr,
                    "acceleration_rms_ratio": accel_rms_ratio,
                    "identity_switches": int(traj_identity_switches),
                    "identity_switch_comparisons": int(traj_identity_comparisons),
                    "identity_switch_rate": float(
                        traj_identity_switches / max(1, traj_identity_comparisons)
                    ),
                    "filtered_fraction": filtering_stats["filtered_fraction"],
                    "kept_fraction": filtering_stats["kept_fraction"],
                    "source_episodes_considered": filtering_stats["source_episodes_considered"],
                    "kept_episodes": filtering_stats["kept_episodes"],
                    "filtered_episodes": filtering_stats["filtered_episodes"],
                    "delta_px": [int(dx_px), int(dy_px)],
                }

                if slot_diagnostics:
                    classification_counts = {}
                    for rec in slot_diag_records:
                        cls = rec["classification"]
                        classification_counts[cls] = classification_counts.get(cls, 0) + 1
                    n_records = max(1, len(slot_diag_records))
                    classification_fractions = {
                        cls: float(count / n_records)
                        for cls, count in classification_counts.items()
                    }

                    split_results_slot_diag[delta_label] = {
                        "num_sources": int(len(slot_diag_records)),
                        "thresholds": slot_diag_thresholds,
                        "classification_counts": classification_counts,
                        "classification_fractions": classification_fractions,
                        "aggregate": {
                            "raw_slot_step_max_px": _summary_stats(
                                [
                                    rec["raw_slot_step_max_px"]
                                    for rec in slot_diag_records
                                    if rec["raw_slot_step_max_px"] is not None
                                ]
                            ),
                            "matched_curve_step_max_px": _summary_stats(
                                [
                                    rec["matched_curve_step_max_px"]
                                    for rec in slot_diag_records
                                    if rec["matched_curve_step_max_px"] is not None
                                ]
                            ),
                            "assignment_switch_rate": _summary_stats(
                                [rec["assignment_switch_rate"] for rec in slot_diag_records]
                            ),
                            "raw_index_equiv_mean_l2_px": _summary_stats(
                                [
                                    rec["raw_index_equiv_mean_l2_px"]
                                    for rec in slot_diag_records
                                    if rec["raw_index_equiv_mean_l2_px"] is not None
                                ]
                            ),
                            "hungarian_equiv_mean_l2_px": _summary_stats(
                                [
                                    rec["hungarian_equiv_mean_l2_px"]
                                    for rec in slot_diag_records
                                    if rec["hungarian_equiv_mean_l2_px"] is not None
                                ]
                            ),
                            "alpha_at_raw_jump_mean": _summary_stats(
                                [
                                    rec["alpha_at_raw_jump_mean"]
                                    for rec in slot_diag_records
                                    if rec["alpha_at_raw_jump_mean"] is not None
                                ]
                            ),
                        },
                        "visualization_files": slot_diag_viz_paths,
                        "sources": slot_diag_records,
                        "delta_px": [int(dx_px), int(dy_px)],
                    }

                if visualization_root and (visualize_trajectories or visualize_inverse_shift):
                    split_results_viz[delta_label] = {
                        "num_gifs": int(len(viz_paths)),
                        "files": viz_paths,
                    }

        if eval_encoder:
            results["encoder"]["splits"][split] = split_results_enc
        if object_filtered_equivariance:
            results["object_filtered_encoder"]["splits"][split] = split_results_objf
        if eval_autoencoder:
            results["autoencoder"]["splits"][split] = split_results_ae
        if eval_decoder:
            results["decoder"]["splits"][split] = split_results_dec
        results["trajectory_metrics"]["splits"][split] = split_results_traj
        if visualization_root and (visualize_trajectories or visualize_inverse_shift):
            results["visualizations"]["splits"][split] = split_results_viz
        if slot_diagnostics:
            results["slot_diagnostics"]["splits"][split] = split_results_slot_diag

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint directory (containing hparams.json + saves/) or a direct .pth file path",
    )
    parser.add_argument(
        "--checkpoint_name",
        default="latest",
        help="Checkpoint name when --checkpoint is a directory (e.g. latest, best, foo.pth)",
    )
    parser.add_argument(
        "--hparams_path",
        default=None,
        help="Optional explicit hparams.json path (required when --checkpoint is a .pth file)",
    )
    parser.add_argument(
        "--translation_root",
        required=True,
        help="Root with dx+NNN_dy+NNN subfolders and translation_metadata.json",
    )
    parser.add_argument(
        "--metadata_path",
        default=None,
        help="Optional explicit metadata path (default: translation_root/translation_metadata.json)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Subset of splits to evaluate (default: all splits listed in metadata)",
    )
    parser.add_argument(
        "--delta_labels",
        nargs="+",
        default=None,
        help="Optional subset of delta labels like dx+004_dy+000 (default: all non-zero deltas)",
    )
    parser.add_argument("--max_episodes_per_split", type=int, default=50)
    parser.add_argument("--max_frames_per_episode", type=int, default=None)
    parser.add_argument("--eval_encoder", type=int, default=1, help="1/0")
    parser.add_argument("--eval_autoencoder", type=int, default=1, help="1/0")
    parser.add_argument("--eval_decoder", type=int, default=1, help="1/0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_json", default=None)

    parser.add_argument(
        "--visualization_dir",
        default=None,
        help=(
            "Optional explicit visualization root. "
            "Default: <checkpoint_root>/extraction_evaluation/<checkpoint_name>/visualizations_equivariance"
        ),
    )
    parser.add_argument("--visualize_trajectories", type=int, default=1, help="1/0")
    parser.add_argument("--visualize_inverse_shift", type=int, default=1, help="1/0")
    parser.add_argument("--max_visualizations_per_delta", type=int, default=5)
    parser.add_argument("--slot_diagnostics", type=int, default=0, help="1/0")
    parser.add_argument("--visualize_slot_diagnostics", type=int, default=0, help="1/0")
    parser.add_argument("--slot_diag_raw_jump_threshold_px", type=float, default=2.0)
    parser.add_argument("--slot_diag_matched_jump_threshold_px", type=float, default=2.0)
    parser.add_argument("--slot_diag_raw_equiv_poor_threshold_px", type=float, default=2.0)
    parser.add_argument("--slot_diag_hungarian_equiv_poor_threshold_px", type=float, default=2.0)
    parser.add_argument("--slot_diag_alpha_low_threshold", type=float, default=0.01)
    parser.add_argument("--slot_diag_assignment_switch_rate_threshold", type=float, default=0.05)
    parser.add_argument("--object_filtered_equivariance", type=int, default=0, help="1/0")
    parser.add_argument("--visualize_object_filtered_equivariance", type=int, default=0, help="1/0")
    parser.add_argument("--object_filter_iou_thresh", type=float, default=0.1)
    parser.add_argument(
        "--object_filter_score_source",
        default="auto",
        choices=["auto", "logvar_obj_on", "alpha_mass", "obj_on"],
    )
    parser.add_argument(
        "--object_filter_position_source",
        default="z",
        choices=["z", "nominal", "posterior", "final", "kp_p", "proposal", "anchor", "z_base", "base"],
    )
    parser.add_argument(
        "--object_filter_hard_thresh",
        type=float,
        default=None,
        help=(
            "Optional hard score threshold passed to the NMS helper. "
            "Default preserves eval_bounding_boxes.py behavior for logvar_obj_on and disables "
            "low-score removal for alpha_mass/obj_on fallbacks."
        ),
    )
    parser.add_argument(
        "--true_num_objects",
        type=int,
        default=None,
        help="Optional override for true object count. Default: use positions.shape[1] from shifted HDF5.",
    )

    args = parser.parse_args()

    if (
        int(args.eval_encoder) == 0
        and int(args.eval_autoencoder) == 0
        and int(args.eval_decoder) == 0
        and int(args.slot_diagnostics) == 0
        and int(args.object_filtered_equivariance) == 0
    ):
        raise ValueError(
            "At least one of --eval_encoder, --eval_autoencoder, --eval_decoder, "
            "--slot_diagnostics, or --object_filtered_equivariance must be 1."
        )

    metadata_path = args.metadata_path or os.path.join(args.translation_root, "translation_metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(metadata_path)
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    splits = metadata["splits"] if args.splits is None else args.splits
    splits = [s for s in splits if s in metadata["splits"]]
    if not splits:
        raise ValueError("No valid splits selected.")

    all_delta_labels = sorted(
        {
            label
            for split in splits
            for label in metadata["safe_source_indices"][split].keys()
            if label != "dx+000_dy+000"
        }
    )
    if args.delta_labels is None:
        eval_deltas = all_delta_labels
    else:
        eval_deltas = [d for d in args.delta_labels if d in all_delta_labels]
    if not eval_deltas:
        raise ValueError("No delta labels to evaluate after filtering.")

    zero_shift_reproduction = _evaluate_zero_shift_reproduction(
        translation_root=args.translation_root,
        metadata=metadata,
        splits=splits,
    )

    config, config_path = _load_hparams(args.checkpoint, args.hparams_path)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = _build_model_from_config(config, device=device)
    checkpoint_path, checkpoint_payload = _load_checkpoint_into_model(
        model=model,
        checkpoint=args.checkpoint,
        checkpoint_name=args.checkpoint_name,
        device=device,
    )
    model.eval()

    visualization_root = None
    if (
        bool(args.visualize_trajectories)
        or bool(args.visualize_inverse_shift)
        or bool(args.visualize_slot_diagnostics)
        or bool(args.visualize_object_filtered_equivariance)
    ):
        _ensure_visualization_dependencies()
        visualization_root = (
            args.visualization_dir
            if args.visualization_dir is not None
            else _default_visualization_root(args.checkpoint, args.checkpoint_name)
        )

    results = evaluate_equivariance(
        model=model,
        config=config,
        translation_root=args.translation_root,
        metadata=metadata,
        splits=splits,
        eval_deltas=eval_deltas,
        max_episodes_per_split=args.max_episodes_per_split,
        max_frames_per_episode=args.max_frames_per_episode,
        eval_encoder=bool(args.eval_encoder),
        eval_decoder=bool(args.eval_decoder),
        eval_autoencoder=bool(args.eval_autoencoder),
        device=device,
        visualization_root=visualization_root,
        max_visualizations_per_delta=max(0, int(args.max_visualizations_per_delta)),
        visualize_trajectories=bool(args.visualize_trajectories),
        visualize_inverse_shift=bool(args.visualize_inverse_shift),
        slot_diagnostics=bool(args.slot_diagnostics),
        visualize_slot_diagnostics=bool(args.visualize_slot_diagnostics),
        slot_diag_raw_jump_threshold_px=float(args.slot_diag_raw_jump_threshold_px),
        slot_diag_matched_jump_threshold_px=float(args.slot_diag_matched_jump_threshold_px),
        slot_diag_raw_equiv_poor_threshold_px=float(args.slot_diag_raw_equiv_poor_threshold_px),
        slot_diag_hungarian_equiv_poor_threshold_px=float(args.slot_diag_hungarian_equiv_poor_threshold_px),
        slot_diag_alpha_low_threshold=float(args.slot_diag_alpha_low_threshold),
        slot_diag_assignment_switch_rate_threshold=float(args.slot_diag_assignment_switch_rate_threshold),
        object_filtered_equivariance=bool(args.object_filtered_equivariance),
        visualize_object_filtered_equivariance=bool(args.visualize_object_filtered_equivariance),
        object_filter_iou_thresh=float(args.object_filter_iou_thresh),
        object_filter_score_source=str(args.object_filter_score_source),
        object_filter_position_source=str(args.object_filter_position_source),
        object_filter_hard_thresh=args.object_filter_hard_thresh,
        true_num_objects=args.true_num_objects,
    )

    payload = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_epoch": checkpoint_payload.get("epoch", None) if isinstance(checkpoint_payload, dict) else None,
        "hparams_path": config_path,
        "translation_root": args.translation_root,
        "metadata_path": metadata_path,
        "splits": splits,
        "delta_labels": eval_deltas,
        "max_episodes_per_split": args.max_episodes_per_split,
        "max_frames_per_episode": args.max_frames_per_episode,
        "device_used": str(device),
        "visualization_root": visualization_root,
        "zero_shift_reproduction": zero_shift_reproduction,
        "results": results,
    }

    print("=" * 80)
    print("CHECKPOINT TRANSLATION EQUIVARIANCE SUMMARY")
    print("=" * 80)
    print(f"checkpoint: {checkpoint_path}")
    print(f"hparams   : {config_path}")
    print(f"root      : {args.translation_root}")
    print(f"splits    : {splits}")
    print(f"deltas    : {eval_deltas}")
    if visualization_root is not None:
        print(f"viz root  : {visualization_root}")
    print("")

    print("[zero-shift reproduction]")
    if payload["zero_shift_reproduction"].get("enabled", False):
        for split in splits:
            m = payload["zero_shift_reproduction"]["splits"].get(split, {})
            if "error" in m:
                print(f"  {split}: ERROR: {m['error']}")
                continue
            print(
                f"  {split}: rows={m['num_rows_compared']} "
                f"pos_max_abs_px={m['max_position_abs_error_px']:.6e} "
                f"img_mae_abs_0_255={m['image_mae_abs_0_255']:.6e} "
                f"img_max_abs_0_255={m['image_max_abs_0_255']:.6f}"
            )
    else:
        print(
            f"  skipped: {payload['zero_shift_reproduction'].get('error', 'not enabled')}"
        )

    if bool(args.eval_encoder):
        print("[encoder]")
        for split in splits:
            per = payload["results"]["encoder"]["splits"].get(split, {})
            for d in eval_deltas:
                if d not in per:
                    continue
                m = per[d]
                print(
                    f"  {split}/{d}: frames={m['num_frame_evals']} "
                    f"E_enc_pos_rmse_px={m['E_enc_pos_rmse_px']:.6f} "
                    f"E_enc_content_mse={m['E_enc_content_mse']:.6e}"
                )

    if bool(args.object_filtered_equivariance):
        print("\n[object_filtered_encoder]")
        for split in splits:
            per = payload["results"]["object_filtered_encoder"]["splits"].get(split, {})
            for d in eval_deltas:
                if d not in per:
                    continue
                m = per[d]
                print(
                    f"  {split}/{d}: kept={m['num_kept_episodes']}/{m['num_attempted_episodes']} "
                    f"frames={m['num_frame_evals']} "
                    f"E_obj_rmse_px={m['E_obj_enc_pos_rmse_px']:.6f} "
                    f"E_obj_l2_px={m['E_obj_enc_pos_mean_l2_px']:.6f} "
                    f"global_rmse={m['E_obj_global_identity_rmse_px']:.6f} "
                    f"filtered_frac={m['filtered_fraction']:.3f}"
                )

    if bool(args.eval_autoencoder):
        print("\n[autoencoder]")
        for split in splits:
            per = payload["results"]["autoencoder"]["splits"].get(split, {})
            for d in eval_deltas:
                if d not in per:
                    continue
                m = per[d]
                print(
                    f"  {split}/{d}: frames={m['num_frame_evals']} "
                    f"E_ae_equiv_mse={m['E_ae_equiv_mse']:.6e}"
                )

    if bool(args.eval_decoder):
        print("\n[decoder]")
        for split in splits:
            per = payload["results"]["decoder"]["splits"].get(split, {})
            for d in eval_deltas:
                if d not in per:
                    continue
                m = per[d]
                sx, sy = m["centroid_error_signed_mean_px"]
                print(
                    f"  {split}/{d}: frames={m['num_frame_evals']} "
                    f"E_dec_mse={m['E_dec_mse']:.6e} "
                    f"centroid_signed_err=({sx:.4f},{sy:.4f}) px "
                    f"centroid_rmse={m['centroid_error_rmse_px']:.4f} px"
                )

    print("\n[trajectory_metrics]")
    for split in splits:
        per = payload["results"]["trajectory_metrics"]["splits"].get(split, {})
        for d in eval_deltas:
            if d not in per:
                continue
            m = per[d]
            print(
                f"  {split}/{d}: episodes={m['num_eval_episodes']} "
                f"pos_rmse={m['position_rmse_px']:.4f} "
                f"set_rmse={m['set_matched_position_rmse_px']:.4f} "
                f"global_rmse={m['global_identity_matched_rmse_px']:.4f} "
                f"vel_rmse={m['velocity_rmse_px_per_frame']:.4f} "
                f"acc_rmse={m['acceleration_rmse_px_per_frame2']:.4f} "
                f"id_switches={m['identity_switches']} "
                f"filtered_frac={m['filtered_fraction'] if m['filtered_fraction'] is not None else 'NA'}"
            )

    if bool(args.slot_diagnostics):
        print("\n[slot_diagnostics]")
        for split in splits:
            per = payload["results"]["slot_diagnostics"]["splits"].get(split, {})
            for d in eval_deltas:
                if d not in per:
                    continue
                m = per[d]
                agg = m["aggregate"]
                raw_mean = agg["raw_slot_step_max_px"]["mean"]
                raw_idx_mean = agg["raw_index_equiv_mean_l2_px"]["mean"]
                hung_mean = agg["hungarian_equiv_mean_l2_px"]["mean"]
                switch_mean = agg["assignment_switch_rate"]["mean"]
                print(
                    f"  {split}/{d}: sources={m['num_sources']} "
                    f"diag_gifs={len(m.get('visualization_files', []))} "
                    f"raw_step_max_mean={raw_mean if raw_mean is not None else 'NA'} "
                    f"raw_index_l2_mean={raw_idx_mean if raw_idx_mean is not None else 'NA'} "
                    f"hungarian_l2_mean={hung_mean if hung_mean is not None else 'NA'} "
                    f"switch_rate_mean={switch_mean if switch_mean is not None else 'NA'} "
                    f"classes={m['classification_counts']}"
                )

    if visualization_root is not None:
        print("\n[visualizations]")
        for split in splits:
            per = payload["results"]["visualizations"]["splits"].get(split, {})
            for d in eval_deltas:
                if d not in per:
                    continue
                m = per[d]
                print(f"  {split}/{d}: gifs={m['num_gifs']}")

    output_json = args.output_json
    if output_json is None:
        output_json = os.path.join(args.translation_root, "checkpoint_translation_equivariance_eval.json")
    with open(output_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved report to: {output_json}")


if __name__ == "__main__":
    main()
