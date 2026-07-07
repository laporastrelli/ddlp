#!/usr/bin/env python3
"""Evaluate DDLP autoencoder trajectory metrics with eval_bounding_boxes logic."""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import json
import os
import re
import sys
import types
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from utils.model_config import stage6_position_model_kwargs

for optional_module in ("seaborn", "imageio", "pandas"):
    try:
        __import__(optional_module)
    except ModuleNotFoundError:
        # eval_bounding_boxes imports these for plotting/export helpers, but this
        # evaluator does not use those paths. Keep the shared metric/extraction
        # import available in minimal environments.
        sys.modules[optional_module] = types.ModuleType(optional_module)

DEFAULT_FULL_DDLP_EBB_PATH = Path("/data2/users/lr4617/ddlp/eval/eval_bounding_boxes.py")
ebb = None
ACTIVE_EVAL_BACKEND = "equivariant"
ACTIVE_EBB_PATH: Path | None = None


def _path_is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _purge_conflicting_repo_modules(expected_repo: Path) -> None:
    """Drop cached top-level repo modules if they came from the other DDLP tree."""
    for module_name in ("models", "datasets", "utils"):
        module = sys.modules.get(module_name)
        module_file = getattr(module, "__file__", None)
        if module is not None and module_file is not None:
            if not _path_is_relative_to(Path(module_file), expected_repo):
                del sys.modules[module_name]


def _load_eval_backend(eval_backend: str, full_ddlp_eval_bounding_boxes: Path | None = None):
    """Load the eval_bounding_boxes implementation used for extraction/selection."""
    global ACTIVE_EVAL_BACKEND, ACTIVE_EBB_PATH
    if eval_backend == "equivariant":
        _purge_conflicting_repo_modules(REPO_DIR)
        if str(REPO_DIR) not in sys.path:
            sys.path.insert(0, str(REPO_DIR))
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        module = importlib.import_module("eval_bounding_boxes")
        ACTIVE_EVAL_BACKEND = eval_backend
        ACTIVE_EBB_PATH = Path(getattr(module, "__file__", SCRIPT_DIR / "eval_bounding_boxes.py")).resolve()
        return module

    if eval_backend == "full_ddlp":
        module_path = Path(full_ddlp_eval_bounding_boxes or DEFAULT_FULL_DDLP_EBB_PATH).resolve()
        if not module_path.exists():
            raise FileNotFoundError(f"Full-DDLP eval_bounding_boxes.py not found: {module_path}")
        full_repo_dir = module_path.parent.parent
        _purge_conflicting_repo_modules(full_repo_dir)
        if str(full_repo_dir) not in sys.path:
            sys.path.insert(0, str(full_repo_dir))
        spec = importlib.util.spec_from_file_location("full_ddlp_eval_bounding_boxes", module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not import full-DDLP eval module from {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["full_ddlp_eval_bounding_boxes"] = module
        spec.loader.exec_module(module)
        ACTIVE_EVAL_BACKEND = eval_backend
        ACTIVE_EBB_PATH = module_path
        return module

    raise ValueError(f"Unknown eval backend: {eval_backend}")


@dataclass
class ExtractedTrajectories:
    pred: np.ndarray
    gt: np.ndarray
    kept_ids: list[int]
    filtering: dict[str, Any]
    root: str
    mode: str


def _parse_max_batches(value: str | int | None) -> int | None:
    if value is None:
        return None
    raw = str(value).strip().lower()
    if raw in {"", "all", "none"}:
        return None
    out = int(raw)
    if out < 0:
        raise ValueError(f"max_batches must be non-negative, got {out}")
    return out


def _sanitize_tag(value: str | None) -> str:
    if value is None:
        return "default"
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return tag.strip("_") or "default"


def _effective_eval_seq_len(mode: str, eval_seq_len: int | None) -> int:
    if eval_seq_len is not None:
        return int(eval_seq_len)
    return 60 if mode == "train" else 360


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _load_config(checkpoint_dir: Path) -> dict[str, Any]:
    config_path = checkpoint_dir / "hparams.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing hparams.json: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _infer_checkpoint_stem_from_dir(checkpoint_dir: Path) -> str:
    checkpoint_dir_name = checkpoint_dir.resolve().name
    parts = checkpoint_dir_name.split("_")
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        return "_".join(parts[2:])
    return checkpoint_dir_name


def _resolve_checkpoint_path_compat(checkpoint_dir: Path, checkpoint_name: str | None) -> str:
    if hasattr(ebb, "_resolve_checkpoint_path"):
        return ebb._resolve_checkpoint_path(
            checkpoint_dir=str(checkpoint_dir),
            checkpoint_name=checkpoint_name,
        )

    saves_dir = checkpoint_dir / "saves"
    if not saves_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint saves directory not found: {saves_dir}")
    stem = _infer_checkpoint_stem_from_dir(checkpoint_dir)

    checkpoint_name_str = None if checkpoint_name is None else str(checkpoint_name).strip()
    checkpoint_name_lc = None if checkpoint_name_str is None else checkpoint_name_str.lower()
    if checkpoint_name_str is not None:
        checkpoint_name_path = Path(checkpoint_name_str)
        if checkpoint_name_path.is_absolute():
            if checkpoint_name_path.exists():
                return str(checkpoint_name_path)
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_name_path}")

    if checkpoint_name_str is None or checkpoint_name_lc in {"latest", "last", "final"}:
        candidate_names = [f"{stem}.pth"]
    elif checkpoint_name_lc in {"best", "best_lpips"}:
        candidate_names = [f"{stem}_best_lpips.pth", f"{stem}_best.pth"]
    elif checkpoint_name_lc and checkpoint_name_lc.endswith(".pth"):
        candidate_names = [checkpoint_name_str]
    else:
        candidate_names = [
            f"{stem}_{checkpoint_name_str}.pth",
            f"{stem}_{checkpoint_name_str}_lpips.pth",
            checkpoint_name_str,
        ]

    for candidate_name in candidate_names:
        candidate_path = saves_dir / candidate_name
        if candidate_path.exists():
            return str(candidate_path)
    raise FileNotFoundError(
        f"Could not resolve checkpoint under {saves_dir}. Tried: "
        + ", ".join(str(saves_dir / name) for name in candidate_names)
    )


def _build_model(config: dict[str, Any], device: torch.device, eval_backend: str) -> torch.nn.Module:
    common_kwargs = dict(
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
    )
    if eval_backend == "full_ddlp":
        return ebb.ObjectDynamicsDLP(**common_kwargs).to(device)

    equivariant_kwargs = dict(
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
    )
    return ebb.ObjectDynamicsDLP(
        **common_kwargs,
        **equivariant_kwargs,
        **stage6_position_model_kwargs(config),
    ).to(device)


def _load_model(
    checkpoint_dir: Path,
    checkpoint_name: str | None,
    device: torch.device,
    eval_backend: str,
) -> tuple[dict[str, Any], torch.nn.Module, str]:
    config = _load_config(checkpoint_dir)
    model = _build_model(config, device, eval_backend=eval_backend)
    checkpoint_path = _resolve_checkpoint_path_compat(checkpoint_dir, checkpoint_name)
    ebb._load_checkpoint_into_model(model, checkpoint_path, device=device, strict=True)
    model.eval()
    return config, model, checkpoint_path


def _read_filtering_payload(report_template: Path, mode: str) -> dict[str, Any]:
    report_path = Path(ebb._resolve_mode_filtering_report_path(str(report_template), mode))
    if not report_path.exists():
        raise FileNotFoundError(f"Expected filtering report was not written: {report_path}")
    with report_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        return payload["modes"][mode]
    except KeyError as exc:
        raise KeyError(f"Filtering report {report_path} does not contain mode={mode!r}") from exc


def _load_dataset(config: dict[str, Any], root: str, mode: str, eval_seq_len: int):
    if not os.path.exists(root):
        raise FileNotFoundError(f"Dataset root not found: {root}")
    return ebb.get_video_dataset(
        config["ds"],
        root,
        seq_len=eval_seq_len,
        mode=mode,
        image_size=config["image_size"],
    )


def _collect_gt_latent_yx(
    config: dict[str, Any],
    root: str,
    mode: str,
    eval_seq_len: int,
    kept_ids: list[int],
    kp_range,
) -> np.ndarray:
    dataset = _load_dataset(config, root=root, mode=mode, eval_seq_len=eval_seq_len)
    gt_items = []
    for item_index in kept_ids:
        item = dataset[int(item_index)]
        x_item = item[0]
        gt_xy = item[1]
        if torch.is_tensor(x_item):
            image_height = int(x_item.shape[-2])
            image_width = int(x_item.shape[-1])
        else:
            image_height = int(np.asarray(x_item).shape[-2])
            image_width = int(np.asarray(x_item).shape[-1])
        if torch.is_tensor(gt_xy):
            gt_xy = gt_xy.detach().cpu().numpy()
        gt_items.append(
            ebb._convert_gt_xy_pixels_to_latent_yx(
                gt_xy,
                image_height=image_height,
                image_width=image_width,
                kp_range=kp_range,
            )
        )
    if not gt_items:
        raise ValueError(f"No kept trajectories for root={root}, mode={mode}")
    return np.stack(gt_items, axis=0)


def _extract_predictions_and_gt(
    *,
    model: torch.nn.Module,
    base_config: dict[str, Any],
    device: torch.device,
    checkpoint_tag: str,
    output_dir: Path,
    mode: str,
    batch_size: int,
    max_batches: int | None,
    eval_seq_len: int,
    root_override: str | None,
    label: str,
    latent_position_variant: str,
    latent_recenter_source: str,
    latent_recenter_nms_source: str,
    latent_recenter_eps: float,
    reorder_method: str,
) -> ExtractedTrajectories:
    config = deepcopy(base_config)
    if root_override is not None:
        config["root"] = root_override
    root = str(config["root"])

    label_tag = _sanitize_tag(label)
    report_template = output_dir / f"filtering_report_{checkpoint_tag}_{label_tag}.json"
    for suffix in (None, "strict"):
        report_path = Path(ebb._resolve_mode_filtering_report_path(str(report_template), mode, filename_suffix=suffix))
        if report_path.exists():
            report_path.unlink()

    pred = ebb.video_to_trajectory(
        model=model,
        config=config,
        device=device,
        mode=mode,
        batch_size=batch_size,
        max_batches=max_batches,
        eval_seq_len=eval_seq_len,
        save_dir=None,
        latent_eval_save_dir=None,
        visualize_trajectories=False,
        extract_coordinates=True,
        returns=True,
        evaluate_latent_alignment=False,
        use_hungarian_for_correlation=False,
        reorder_method=reorder_method,
        extraction_method="latent",
        filtering_report_path=str(report_template),
        latent_position_variant=latent_position_variant,
        latent_recenter_source=latent_recenter_source,
        latent_recenter_nms_source=latent_recenter_nms_source,
        latent_recenter_eps=latent_recenter_eps,
        respect_max_batches_for_extraction=True,
        raw_physical_npz_root="none",
    )
    pred = np.asarray(pred, dtype=np.float64)
    filtering = _read_filtering_payload(report_template, mode)
    total_seen = int(filtering["total_trajectories_seen"])
    filtered_ids = {int(v) for v in filtering.get("filtered_trajectory_ids", [])}
    kept_ids = [idx for idx in range(total_seen) if idx not in filtered_ids]
    if len(kept_ids) != pred.shape[0]:
        raise ValueError(
            f"Kept-id count mismatch for {label}: report kept {len(kept_ids)}, "
            f"predictions have {pred.shape[0]} trajectories."
        )
    gt = _collect_gt_latent_yx(
        config,
        root=root,
        mode=mode,
        eval_seq_len=eval_seq_len,
        kept_ids=kept_ids,
        kp_range=getattr(model, "kp_range", config.get("kp_range", (-1, 1))),
    ).astype(np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"Prediction/GT shape mismatch for {label}: pred={pred.shape}, gt={gt.shape}")

    return ExtractedTrajectories(pred=pred, gt=gt, kept_ids=kept_ids, filtering=filtering, root=root, mode=mode)


def _mean_std(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std())}


def _rmse(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(A, dtype=np.float64) - np.asarray(B, dtype=np.float64)) ** 2)))


def _latent_yx_to_pixel_yx(coords: np.ndarray, image_height: int, image_width: int, kp_range) -> np.ndarray:
    kp_min, kp_max = float(kp_range[0]), float(kp_range[1])
    span = kp_max - kp_min
    coords = np.asarray(coords, dtype=np.float64)
    y_px = (coords[..., 0] - kp_min) * float(image_height - 1) / span
    x_px = (coords[..., 1] - kp_min) * float(image_width - 1) / span
    return np.stack([y_px, x_px], axis=-1)


def _latent_delta_yx_to_pixel_delta_yx(delta: np.ndarray, image_height: int, image_width: int, kp_range) -> np.ndarray:
    kp_min, kp_max = float(kp_range[0]), float(kp_range[1])
    span = kp_max - kp_min
    delta = np.asarray(delta, dtype=np.float64)
    dy_px = delta[..., 0] * float(image_height - 1) / span
    dx_px = delta[..., 1] * float(image_width - 1) / span
    return np.stack([dy_px, dx_px], axis=-1)


def _pixel_delta_xy_to_latent_yx(dx_px: float, dy_px: float, image_height: int, image_width: int, kp_range) -> np.ndarray:
    kp_min, kp_max = float(kp_range[0]), float(kp_range[1])
    span = kp_max - kp_min
    return np.asarray(
        [
            float(dy_px) * span / float(image_height - 1),
            float(dx_px) * span / float(image_width - 1),
        ],
        dtype=np.float64,
    )


def _motion_bundle(pred: np.ndarray, gt: np.ndarray, *, image_height: int, image_width: int, kp_range) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    pred_px = _latent_yx_to_pixel_yx(pred, image_height, image_width, kp_range)
    gt_px = _latent_yx_to_pixel_yx(gt, image_height, image_width, kp_range)

    def _component_pearson_per_video(A: np.ndarray, B: np.ndarray) -> list[float]:
        values = []
        for v in range(A.shape[0]):
            rs = []
            for n in range(A.shape[2]):
                for d in range(A.shape[3]):
                    rs.append(ebb._pearson_1d_np(A[v, :, n, d], B[v, :, n, d]))
            values.append(float(np.mean(rs)) if rs else 0.0)
        return values

    out: dict[str, Any] = {
        "position_rmse_latent": _mean_std([_rmse(pred[v], gt[v]) for v in range(pred.shape[0])]),
        "position_rmse_px": _mean_std([_rmse(pred_px[v], gt_px[v]) for v in range(pred.shape[0])]),
        "position_pearson": _mean_std(_component_pearson_per_video(pred, gt)),
    }

    if pred.shape[1] >= 2:
        vel_pred = np.diff(pred, axis=1)
        vel_gt = np.diff(gt, axis=1)
        vel_pred_px = np.diff(pred_px, axis=1)
        vel_gt_px = np.diff(gt_px, axis=1)
        out["velocity_rmse_latent"] = _mean_std([_rmse(vel_pred[v], vel_gt[v]) for v in range(pred.shape[0])])
        out["velocity_rmse_px"] = _mean_std([_rmse(vel_pred_px[v], vel_gt_px[v]) for v in range(pred.shape[0])])
        out["velocity_pearson"] = _mean_std(_component_pearson_per_video(vel_pred, vel_gt))
    else:
        out["velocity_rmse_latent"] = {"mean": None, "std": None}
        out["velocity_rmse_px"] = {"mean": None, "std": None}
        out["velocity_pearson"] = {"mean": None, "std": None}

    if pred.shape[1] >= 3:
        acc_pred = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
        acc_gt = gt[:, 2:] - 2.0 * gt[:, 1:-1] + gt[:, :-2]
        acc_pred_px = pred_px[:, 2:] - 2.0 * pred_px[:, 1:-1] + pred_px[:, :-2]
        acc_gt_px = gt_px[:, 2:] - 2.0 * gt_px[:, 1:-1] + gt_px[:, :-2]
        ratio_values = []
        for v in range(pred.shape[0]):
            acc_rms_pred = float(np.sqrt(np.mean(acc_pred[v] ** 2)))
            acc_rms_gt = float(np.sqrt(np.mean(acc_gt[v] ** 2)))
            ratio_values.append(acc_rms_pred / (acc_rms_gt + 1e-8))
        out["acceleration_rmse_latent"] = _mean_std([_rmse(acc_pred[v], acc_gt[v]) for v in range(pred.shape[0])])
        out["acceleration_rmse_px"] = _mean_std([_rmse(acc_pred_px[v], acc_gt_px[v]) for v in range(pred.shape[0])])
        out["acceleration_pearson"] = _mean_std(_component_pearson_per_video(acc_pred, acc_gt))
        out["acceleration_rms_ratio"] = _mean_std(ratio_values)
    else:
        out["acceleration_rmse_latent"] = {"mean": None, "std": None}
        out["acceleration_rmse_px"] = {"mean": None, "std": None}
        out["acceleration_pearson"] = {"mean": None, "std": None}
        out["acceleration_rms_ratio"] = {"mean": None, "std": None}

    return out


def _per_frame_set_match(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    matched = np.empty_like(pred)
    perms = np.empty(pred.shape[:3], dtype=np.int64)
    for v in range(pred.shape[0]):
        for t in range(pred.shape[1]):
            cost = np.linalg.norm(pred[v, t, :, None, :] - gt[v, t, None, :, :], axis=-1)
            row_ind, col_ind = linear_sum_assignment(cost)
            perm_pred_for_gt = np.empty(pred.shape[2], dtype=np.int64)
            for pred_i, gt_j in zip(row_ind, col_ind):
                perm_pred_for_gt[gt_j] = pred_i
            matched[v, t] = pred[v, t, perm_pred_for_gt]
            perms[v, t] = perm_pred_for_gt
    return matched, perms


def _global_identity_match(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    matched = np.empty_like(pred)
    perms = np.empty((pred.shape[0], pred.shape[2]), dtype=np.int64)
    for v in range(pred.shape[0]):
        perm = ebb._hungarian_perm_pred_for_gt(pred[v], gt[v])
        matched[v] = pred[v][:, perm, :]
        perms[v] = perm
    return matched, perms


def _identity_switch_metrics(per_frame_perms: np.ndarray, trajectory_ids: list[int] | None = None) -> dict[str, Any]:
    per_frame_perms = np.asarray(per_frame_perms, dtype=np.int64)
    if trajectory_ids is None:
        trajectory_ids = list(range(per_frame_perms.shape[0]))
    if len(trajectory_ids) != per_frame_perms.shape[0]:
        raise ValueError(
            f"Expected one trajectory id per video, got {len(trajectory_ids)} ids "
            f"for {per_frame_perms.shape[0]} videos."
        )
    if per_frame_perms.shape[1] < 2:
        return {
            "total": 0,
            "total_slot_switches": 0,
            "total_switch_events": 0,
            "mean_per_video": 0.0,
            "rate_per_object_transition": 0.0,
            "trajectory_ids_with_switches": [],
            "switched_trajectories": [],
        }
    switches = per_frame_perms[:, 1:] != per_frame_perms[:, :-1]
    per_video = switches.sum(axis=(1, 2)).astype(np.float64)
    switched_trajectories = []
    total_events = 0
    for v in range(per_frame_perms.shape[0]):
        transition_indices = np.where(switches[v].any(axis=1))[0]
        if len(transition_indices) == 0:
            continue
        events = []
        for transition_idx in transition_indices:
            changed_gt_slots = np.where(switches[v, transition_idx])[0].astype(np.int64).tolist()
            events.append(
                {
                    "from_timestep": int(transition_idx),
                    "to_timestep": int(transition_idx + 1),
                    "changed_gt_slots": [int(slot) for slot in changed_gt_slots],
                    "previous_pred_for_gt": per_frame_perms[v, transition_idx].astype(np.int64).tolist(),
                    "current_pred_for_gt": per_frame_perms[v, transition_idx + 1].astype(np.int64).tolist(),
                }
            )
        total_events += len(events)
        switched_trajectories.append(
            {
                "video_index_in_evaluation": int(v),
                "trajectory_id": int(trajectory_ids[v]),
                "num_slot_switches": int(per_video[v]),
                "num_switch_events": int(len(events)),
                "events": events,
            }
        )
    denom = per_frame_perms.shape[0] * (per_frame_perms.shape[1] - 1) * per_frame_perms.shape[2]
    return {
        "total": int(per_video.sum()),
        "total_slot_switches": int(per_video.sum()),
        "total_switch_events": int(total_events),
        "mean_per_video": float(per_video.mean()),
        "std_per_video": float(per_video.std()),
        "rate_per_object_transition": float(per_video.sum() / max(denom, 1)),
        "trajectory_ids_with_switches": [int(item["trajectory_id"]) for item in switched_trajectories],
        "switched_trajectories": switched_trajectories,
    }


def _compute_selection_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    image_height: int,
    image_width: int,
    kp_range,
    filtering: dict[str, Any],
    reorder_method: str,
    trajectory_ids: list[int] | None = None,
) -> dict[str, Any]:
    set_matched, set_perms = _per_frame_set_match(pred, gt)
    global_matched, global_perms = _global_identity_match(pred, gt)

    direct_legacy = ebb._compute_prediction_metrics(pred, gt)
    set_legacy = ebb._compute_prediction_metrics(set_matched, gt)
    global_legacy = ebb._compute_prediction_metrics(global_matched, gt)

    legacy_index = ebb.evaluate_latent_alignment_metrics(
        pred,
        gt,
        save_dir=None,
        mode="selection",
        extraction_method="latent",
        use_hungarian_for_correlation=False,
        reorder_method=reorder_method,
    )
    legacy_hungarian = ebb.evaluate_latent_alignment_metrics(
        pred,
        gt,
        save_dir=None,
        mode="selection",
        extraction_method="latent",
        use_hungarian_for_correlation=True,
        reorder_method=reorder_method,
    )

    return {
        "num_videos": int(pred.shape[0]),
        "T": int(pred.shape[1]),
        "N": int(pred.shape[2]),
        "coordinate_system": "latent_yx",
        "pixel_coordinate_system": "pixel_yx",
        "metric_definitions": {
            "velocity": "first temporal difference q[t+1] - q[t]",
            "discrete_acceleration": (
                "second temporal difference q[t+2] - 2*q[t+1] + q[t]; "
                "the common dt^-2 factor is omitted"
            ),
            "set_matching": "Hungarian matching independently at each frame using Euclidean position cost.",
            "global_identity_matching": (
                "One Hungarian permutation per video using the same Pearson trajectory cost "
                "as eval_bounding_boxes._hungarian_perm_pred_for_gt."
            ),
        },
        "filtering": {
            "total_trajectories_seen": int(filtering.get("total_trajectories_seen", pred.shape[0])),
            "kept_trajectories": int(filtering.get("kept_trajectories", pred.shape[0])),
            "filtered_trajectories_count": int(filtering.get("filtered_trajectories_count", 0)),
            "filtered_fraction": float(filtering.get("filtered_fraction", 0.0)),
            "filtering_method": filtering.get("filtering_method"),
        },
        "position_rmse": {
            "direct_index_latent": direct_legacy["rmse_mean"],
            "direct_index_latent_std": direct_legacy["rmse_std"],
            "set_matched_latent": set_legacy["rmse_mean"],
            "set_matched_latent_std": set_legacy["rmse_std"],
            "global_identity_matched_latent": global_legacy["rmse_mean"],
            "global_identity_matched_latent_std": global_legacy["rmse_std"],
        },
        "direct_index": _motion_bundle(pred, gt, image_height=image_height, image_width=image_width, kp_range=kp_range),
        "set_matched": _motion_bundle(set_matched, gt, image_height=image_height, image_width=image_width, kp_range=kp_range),
        "global_identity_matched": _motion_bundle(
            global_matched,
            gt,
            image_height=image_height,
            image_width=image_width,
            kp_range=kp_range,
        ),
        "identity_switches": _identity_switch_metrics(set_perms, trajectory_ids=trajectory_ids),
        "global_identity_permutations_pred_for_gt": global_perms.tolist(),
        "legacy_prediction_metrics": {
            "direct_index": direct_legacy,
            "set_matched": set_legacy,
            "global_identity_matched": global_legacy,
        },
        "legacy_eval_bounding_boxes": {
            "index_to_index": legacy_index,
            "hungarian_global_identity": legacy_hungarian,
        },
    }


def _parse_delta_tag(tag: str) -> tuple[int, int]:
    match = re.fullmatch(r"dx([+-]\d+)_dy([+-]\d+)", tag)
    if match is None:
        raise ValueError(f"Could not parse translation delta tag: {tag}")
    return int(match.group(1)), int(match.group(2))


def _available_delta_tags(root: Path, mode: str, requested: str | None) -> list[str]:
    if requested is not None and requested.strip() != "":
        return [tok.strip() for tok in requested.split(",") if tok.strip()]
    split_name = "val.hdf5" if mode == "valid" else f"{mode}.hdf5"
    tags = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and re.fullmatch(r"dx[+-]\d+_dy[+-]\d+", child.name):
            if (child / split_name).exists():
                tags.append(child.name)
    return tags


def _compute_translation_equivariance(
    *,
    model: torch.nn.Module,
    config: dict[str, Any],
    device: torch.device,
    checkpoint_tag: str,
    output_dir: Path,
    diagnostics_root: Path,
    base_delta_tag: str,
    requested_delta_tags: str | None,
    mode: str,
    batch_size: int,
    max_batches: int | None,
    eval_seq_len: int,
    latent_position_variant: str,
    latent_recenter_source: str,
    latent_recenter_nms_source: str,
    latent_recenter_eps: float,
    reorder_method: str,
    image_height: int,
    image_width: int,
    kp_range,
) -> dict[str, Any]:
    if not diagnostics_root.exists():
        raise FileNotFoundError(f"Translation diagnostics root not found: {diagnostics_root}")

    all_tags = _available_delta_tags(diagnostics_root, mode, requested_delta_tags)
    if base_delta_tag not in all_tags:
        base_split_name = "val.hdf5" if mode == "valid" else f"{mode}.hdf5"
        base_path = diagnostics_root / base_delta_tag / base_split_name
        if not base_path.exists():
            raise FileNotFoundError(f"Base translation split not found: {base_path}")
        all_tags.insert(0, base_delta_tag)
    shift_tags = [tag for tag in all_tags if tag != base_delta_tag]

    base = _extract_predictions_and_gt(
        model=model,
        base_config=config,
        device=device,
        checkpoint_tag=checkpoint_tag,
        output_dir=output_dir,
        mode=mode,
        batch_size=batch_size,
        max_batches=max_batches,
        eval_seq_len=eval_seq_len,
        root_override=str(diagnostics_root / base_delta_tag),
        label=f"translation_{base_delta_tag}",
        latent_position_variant=latent_position_variant,
        latent_recenter_source=latent_recenter_source,
        latent_recenter_nms_source=latent_recenter_nms_source,
        latent_recenter_eps=latent_recenter_eps,
        reorder_method=reorder_method,
    )
    base_by_id = {idx: base.pred[pos] for pos, idx in enumerate(base.kept_ids)}

    delta_results = {}
    for tag in shift_tags:
        dx_px, dy_px = _parse_delta_tag(tag)
        shifted = _extract_predictions_and_gt(
            model=model,
            base_config=config,
            device=device,
            checkpoint_tag=checkpoint_tag,
            output_dir=output_dir,
            mode=mode,
            batch_size=batch_size,
            max_batches=max_batches,
            eval_seq_len=eval_seq_len,
            root_override=str(diagnostics_root / tag),
            label=f"translation_{tag}",
            latent_position_variant=latent_position_variant,
            latent_recenter_source=latent_recenter_source,
            latent_recenter_nms_source=latent_recenter_nms_source,
            latent_recenter_eps=latent_recenter_eps,
            reorder_method=reorder_method,
        )
        common_ids = [idx for idx in shifted.kept_ids if idx in base_by_id]
        if not common_ids:
            delta_results[tag] = {
                "status": "no_common_kept_trajectories",
                "dx_px": dx_px,
                "dy_px": dy_px,
                "base_kept": len(base.kept_ids),
                "shifted_kept": len(shifted.kept_ids),
            }
            continue
        shifted_by_id = {idx: shifted.pred[pos] for pos, idx in enumerate(shifted.kept_ids)}
        pred_base = np.stack([base_by_id[idx] for idx in common_ids], axis=0)
        pred_shifted = np.stack([shifted_by_id[idx] for idx in common_ids], axis=0)
        delta_latent = _pixel_delta_xy_to_latent_yx(dx_px, dy_px, image_height, image_width, kp_range)
        expected = pred_base + delta_latent.reshape(1, 1, 1, 2)

        set_matched, set_perms = _per_frame_set_match(pred_shifted, expected)
        global_matched, global_perms = _global_identity_match(pred_shifted, expected)
        direct_err_px = _latent_delta_yx_to_pixel_delta_yx(pred_shifted - expected, image_height, image_width, kp_range)
        set_err_px = _latent_delta_yx_to_pixel_delta_yx(set_matched - expected, image_height, image_width, kp_range)
        global_err_px = _latent_delta_yx_to_pixel_delta_yx(global_matched - expected, image_height, image_width, kp_range)

        delta_results[tag] = {
            "status": "ok",
            "dx_px": dx_px,
            "dy_px": dy_px,
            "num_common_kept_trajectories": int(len(common_ids)),
            "base_filtered_fraction": float(base.filtering.get("filtered_fraction", 0.0)),
            "shifted_filtered_fraction": float(shifted.filtering.get("filtered_fraction", 0.0)),
            "direct_rmse_px": _rmse(direct_err_px, np.zeros_like(direct_err_px)),
            "set_matched_rmse_px": _rmse(set_err_px, np.zeros_like(set_err_px)),
            "global_identity_matched_rmse_px": _rmse(global_err_px, np.zeros_like(global_err_px)),
            "identity_switches": _identity_switch_metrics(set_perms, trajectory_ids=common_ids),
            "global_identity_permutations_pred_for_expected": global_perms.tolist(),
        }

    ok_set = [
        item["set_matched_rmse_px"]
        for item in delta_results.values()
        if item.get("status") == "ok"
    ]
    ok_global = [
        item["global_identity_matched_rmse_px"]
        for item in delta_results.values()
        if item.get("status") == "ok"
    ]
    return {
        "diagnostics_root": str(diagnostics_root),
        "base_delta_tag": base_delta_tag,
        "mode": mode,
        "num_deltas_evaluated": int(len(delta_results)),
        "mean_set_matched_rmse_px": float(np.mean(ok_set)) if ok_set else None,
        "mean_global_identity_matched_rmse_px": float(np.mean(ok_global)) if ok_global else None,
        "deltas": delta_results,
    }


def _write_summary_csv(path: Path, metrics: dict[str, Any]) -> None:
    rows = []
    for name in ("direct_index", "set_matched", "global_identity_matched"):
        block = metrics["selection_metrics"][name]
        rows.append(
            {
                "alignment": name,
                "position_rmse_px_mean": block["position_rmse_px"]["mean"],
                "velocity_rmse_px_mean": block["velocity_rmse_px"]["mean"],
                "acceleration_rmse_px_mean": block["acceleration_rmse_px"]["mean"],
                "acceleration_pearson_mean": block["acceleration_pearson"]["mean"],
                "acceleration_rms_ratio_mean": block["acceleration_rms_ratio"]["mean"],
                "filtered_fraction": metrics["selection_metrics"]["filtering"]["filtered_fraction"],
                "identity_switch_rate": metrics["selection_metrics"]["identity_switches"]["rate_per_object_transition"],
            }
        )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Checkpoint output directory containing hparams.json and saves/.")
    parser.add_argument("--checkpoint_name", default=None, help="Checkpoint name passed to eval_bounding_boxes resolver. Pass an exact .pth filename to force reconstruction-best.")
    parser.add_argument(
        "--eval_backend",
        default="equivariant",
        choices=["equivariant", "full_ddlp"],
        help=(
            "Which eval_bounding_boxes/model implementation to use. "
            "'full_ddlp' reuses /data2/users/lr4617/ddlp/eval/eval_bounding_boxes.py "
            "for standard overcomplete DDLP checkpoints."
        ),
    )
    parser.add_argument(
        "--full_ddlp_eval_bounding_boxes",
        type=Path,
        default=DEFAULT_FULL_DDLP_EBB_PATH,
        help="Path to the standard-DDLP eval_bounding_boxes.py used when --eval_backend full_ddlp.",
    )
    parser.add_argument("--mode", default="valid", choices=["train", "valid", "test"])
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--max_batches", default="all", help="Integer, 'all', or 'none'.")
    parser.add_argument("--eval_seq_len", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--latent_position_variant", default="nominal", choices=["nominal", "recentered"])
    parser.add_argument("--latent_recenter_source", default="patch_alpha", choices=["patch_alpha", "global_alpha"])
    parser.add_argument("--latent_recenter_nms_source", default="nominal", choices=["nominal", "recentered"])
    parser.add_argument("--latent_recenter_eps", type=float, default=1e-6)
    parser.add_argument("--reorder_method", default="smallest_consecutive_distance", choices=["smallest_consecutive_distance", "hungarian"])
    parser.add_argument("--translation_diagnostics_root", type=Path, default=None)
    parser.add_argument("--translation_base_delta", default="dx+000_dy+000")
    parser.add_argument("--translation_deltas", default=None, help="Comma-separated delta tags. Defaults to every available shifted split under --translation_diagnostics_root.")
    return parser.parse_args()


def main() -> None:
    global ebb
    args = parse_args()
    ebb = _load_eval_backend(args.eval_backend, args.full_ddlp_eval_bounding_boxes)
    max_batches = _parse_max_batches(args.max_batches)
    eval_seq_len = _effective_eval_seq_len(args.mode, args.eval_seq_len)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    checkpoint_tag = _sanitize_tag(args.checkpoint_name)

    if args.output_dir is None:
        args.output_dir = args.checkpoint / "trajectory_metrics" / checkpoint_tag / args.mode / args.latent_position_variant
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config, model, checkpoint_path = _load_model(
        args.checkpoint,
        args.checkpoint_name,
        device,
        eval_backend=args.eval_backend,
    )
    image_size = int(config["image_size"])
    image_height = image_size
    image_width = image_size
    kp_range = getattr(model, "kp_range", config.get("kp_range", (-1, 1)))

    print("=" * 80)
    print("AUTOENCODER TRAJECTORY METRICS")
    print(f"checkpoint_dir : {args.checkpoint}")
    print(f"checkpoint_path: {checkpoint_path}")
    print(f"eval_backend   : {args.eval_backend}")
    print(f"eval_module    : {ACTIVE_EBB_PATH}")
    print(f"mode           : {args.mode}")
    print(f"eval_seq_len   : {eval_seq_len}")
    print(f"variant        : {args.latent_position_variant}")
    print(f"output_dir     : {args.output_dir}")
    print("=" * 80)

    extracted = _extract_predictions_and_gt(
        model=model,
        base_config=config,
        device=device,
        checkpoint_tag=checkpoint_tag,
        output_dir=args.output_dir,
        mode=args.mode,
        batch_size=args.batch_size,
        max_batches=max_batches,
        eval_seq_len=eval_seq_len,
        root_override=None,
        label="main",
        latent_position_variant=args.latent_position_variant,
        latent_recenter_source=args.latent_recenter_source,
        latent_recenter_nms_source=args.latent_recenter_nms_source,
        latent_recenter_eps=args.latent_recenter_eps,
        reorder_method=args.reorder_method,
    )

    selection_metrics = _compute_selection_metrics(
        extracted.pred,
        extracted.gt,
        image_height=image_height,
        image_width=image_width,
        kp_range=kp_range,
        filtering=extracted.filtering,
        reorder_method=args.reorder_method,
        trajectory_ids=extracted.kept_ids,
    )

    translation_metrics = None
    if args.translation_diagnostics_root is not None:
        translation_metrics = _compute_translation_equivariance(
            model=model,
            config=config,
            device=device,
            checkpoint_tag=checkpoint_tag,
            output_dir=args.output_dir,
            diagnostics_root=args.translation_diagnostics_root,
            base_delta_tag=args.translation_base_delta,
            requested_delta_tags=args.translation_deltas,
            mode=args.mode,
            batch_size=args.batch_size,
            max_batches=max_batches,
            eval_seq_len=eval_seq_len,
            latent_position_variant=args.latent_position_variant,
            latent_recenter_source=args.latent_recenter_source,
            latent_recenter_nms_source=args.latent_recenter_nms_source,
            latent_recenter_eps=args.latent_recenter_eps,
            reorder_method=args.reorder_method,
            image_height=image_height,
            image_width=image_width,
            kp_range=kp_range,
        )

    metrics = {
        "checkpoint_dir": str(args.checkpoint),
        "checkpoint_path": checkpoint_path,
        "eval_backend": args.eval_backend,
        "eval_bounding_boxes_path": str(ACTIVE_EBB_PATH),
        "mode": args.mode,
        "eval_seq_len": int(eval_seq_len),
        "latent_position_variant": args.latent_position_variant,
        "latent_recenter_source": args.latent_recenter_source,
        "latent_recenter_nms_source": args.latent_recenter_nms_source,
        "latent_recenter_eps": float(args.latent_recenter_eps),
        "reorder_method": args.reorder_method,
        "dataset_root": extracted.root,
        "kept_ids": extracted.kept_ids,
        "selection_metrics": selection_metrics,
    }
    if translation_metrics is not None:
        metrics["translation_equivariance"] = translation_metrics

    json_path = args.output_dir / f"autoencoder_trajectory_metrics_{checkpoint_tag}_{args.mode}_{args.latent_position_variant}.json"
    csv_path = args.output_dir / f"autoencoder_trajectory_metrics_{checkpoint_tag}_{args.mode}_{args.latent_position_variant}.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(metrics), handle, indent=2)
    _write_summary_csv(csv_path, metrics)

    global_block = selection_metrics["global_identity_matched"]
    set_block = selection_metrics["set_matched"]
    print("\nSummary:")
    print(f"  filtered fraction              : {selection_metrics['filtering']['filtered_fraction']:.4f}")
    print(f"  set-matched position RMSE px   : {set_block['position_rmse_px']['mean']:.6f}")
    print(f"  global-ID position RMSE px     : {global_block['position_rmse_px']['mean']:.6f}")
    print(f"  global-ID velocity RMSE px     : {global_block['velocity_rmse_px']['mean']:.6f}")
    print(f"  global-ID acceleration RMSE px : {global_block['acceleration_rmse_px']['mean']:.6f}")
    print(f"  global-ID acceleration Pearson : {global_block['acceleration_pearson']['mean']:.6f}")
    print(f"  global-ID acceleration RMS ratio: {global_block['acceleration_rms_ratio']['mean']:.6f}")
    print(f"  identity-switch rate           : {selection_metrics['identity_switches']['rate_per_object_transition']:.6f}")
    if translation_metrics is not None:
        print(f"  translation set RMSE px        : {translation_metrics['mean_set_matched_rmse_px']}")
        print(f"  translation global RMSE px     : {translation_metrics['mean_global_identity_matched_rmse_px']}")
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")


if __name__ == "__main__":
    main()
