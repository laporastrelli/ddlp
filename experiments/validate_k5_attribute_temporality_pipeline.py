#!/usr/bin/env python3
"""Validate the controlled K=5 AE and A/B warmstart experiment contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


AE_IDENTITY_KEYS = {
    "attribute_temporality",
    "background_mode",
    "content_mode",
    "deterministic_ae_variant",
    "output_dir",
    "run_prefix",
    "scale_mode",
}

AB_IDENTITY_KEYS = {
    "dynamics_prior_type",
    "experiment_cell",
    "output_dir",
    "position_prior_type",
    "resolved_position_prior_type",
    "run_prefix",
    "stage2_output_dir",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _different_keys(left: dict, right: dict) -> set[str]:
    return {
        key
        for key in set(left) | set(right)
        if left.get(key) != right.get(key)
    }


def _require(config: dict, expected: dict, label: str) -> None:
    mismatches = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        details = ", ".join(
            f"{key}={actual!r} (expected {expected_value!r})"
            for key, (actual, expected_value) in mismatches.items()
        )
        raise ValueError(f"{label} contract mismatch: {details}")


def validate_ae_pair(fixed_path: Path, framewise_path: Path) -> tuple[dict, dict]:
    fixed = _load(fixed_path)
    framewise = _load(framewise_path)
    differences = _different_keys(fixed, framewise)
    if differences != AE_IDENTITY_KEYS:
        raise ValueError(
            "The controlled AE pair has unexpected differences: "
            f"actual={sorted(differences)}, expected={sorted(AE_IDENTITY_KEYS)}"
        )

    common = {
        "n_kp_enc": 5,
        "topk": 5,
        "n_active": 3,
        "batch_size": 16,
        "num_epochs": 150,
        "num_static_frames": 10,
        "timestep_horizon": 30,
        "cond_steps": 30,
        "validation_cond_steps": 30,
        "deterministic_model": True,
        "dynamics_mode": "none",
        "proposal_type": "full_image_heatmap",
        "proposal_selection_method": "variance_nms",
        "n_proposal_candidates": 16,
        "proposal_freeze_epoch": 30,
        "proposal_freeze_target": "heatmap",
        "sequence_encoder_mode": "tracking",
        "offset_warmup_epochs": 20,
        "offset_warmup_ramp_epochs": 5,
        "offset_warmup_force_framewise": True,
        "offset_warmup_force_framewise_during_ramp": False,
        "proposal_context_mode": "none",
        "proposal_context_validation": "strict",
        "use_depth": False,
        "use_transparency": False,
        "composition_mode": "premult_alpha",
    }
    _require(fixed, common, "fixed AE")
    _require(framewise, common, "framewise AE")
    if fixed.get("dataset_kwargs") != {"train_window_mode": "sliding"}:
        raise ValueError("fixed AE must use sliding training windows")
    if framewise.get("dataset_kwargs") != fixed.get("dataset_kwargs"):
        raise ValueError("AE pair must use identical dataset windowing")
    _require(
        fixed,
        {
            "attribute_temporality": "fixed",
            "content_mode": "burnin_mean",
            "background_mode": "burnin_mean",
            "scale_mode": "proposal_local_head",
        },
        "fixed AE",
    )
    _require(
        framewise,
        {
            "attribute_temporality": "framewise",
            "content_mode": "framewise_debug",
            "background_mode": "framewise_debug",
            "scale_mode": "proposal_local_head_framewise",
        },
        "framewise AE",
    )
    return fixed, framewise


def validate_ab_pair(a_path: Path, b_path: Path) -> tuple[dict, dict]:
    cell_a = _load(a_path)
    cell_b = _load(b_path)
    differences = _different_keys(cell_a, cell_b)
    if differences != AB_IDENTITY_KEYS:
        raise ValueError(
            "The warmstarted A/B pair has unexpected differences: "
            f"actual={sorted(differences)}, expected={sorted(AB_IDENTITY_KEYS)}"
        )

    common = {
        "n_kp_enc": 5,
        "num_epochs": 75,
        "load_model": True,
        "checkpoint_load_mode": "weights_only",
        "checkpoint_exclude_prefixes": [
            "dyn_module.",
            "position_dyn_module.",
            "attribute_dyn_module.",
        ],
        "ignore_incompatible_checkpoint_shapes": False,
        "reset_posterior_logvar_on_load": True,
        "deterministic_model": False,
        "dynamics_mode": "scheduled",
        "start_dyn_epoch": 15,
        "beta_dyn": 0.1,
        "beta_dyn_ramp_epochs": 0,
        "proposal_freeze_epoch": 0,
        "sequence_encoder_mode": "tracking",
        "offset_warmup_epochs": 0,
        "offset_warmup_ramp_epochs": 0,
        "proposal_context_mode": "none",
        "scale_mode": "proposal_local_head_framewise",
        "content_mode": "framewise_debug",
        "background_mode": "framewise_debug",
        "attribute_prior_type": "all_native",
    }
    _require(cell_a, common, "cell A")
    _require(cell_b, common, "cell B")
    _require(
        cell_a,
        {
            "position_prior_type": "legacy",
            "dynamics_prior_type": "legacy",
            "resolved_position_prior_type": "legacy",
        },
        "cell A",
    )
    _require(
        cell_b,
        {
            "position_prior_type": "free_collision",
            "dynamics_prior_type": "free_collision",
            "resolved_position_prior_type": "free_collision",
        },
        "cell B",
    )
    return cell_a, cell_b


def validate_checkpoint(
    framewise_config: dict,
    checkpoint_path: Path,
    downstream_configs: list[tuple[str, dict]],
) -> None:
    import torch

    from eval.eval_full_rollout_mse import build_model
    from train_ddlp import _filter_checkpoint_state_dict_for_weights_only

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    ae_model = build_model(framewise_config, torch.device("cpu"))
    ae_model.load_state_dict(state_dict, strict=True)

    for label, config in downstream_configs:
        model = build_model(config, torch.device("cpu"))
        exclusions = tuple(config["checkpoint_exclude_prefixes"])
        filtered, shape_skips, target_skips = (
            _filter_checkpoint_state_dict_for_weights_only(
                state_dict,
                model,
                ignore_shape_mismatch=False,
                exclude_prefixes=exclusions,
            )
        )
        if shape_skips or target_skips:
            raise ValueError(
                f"{label} warmstart filtering skipped incompatible AE tensors: "
                f"shape={shape_skips}, target={target_skips}"
            )
        incompatible = model.load_state_dict(filtered, strict=False)
        unexpected_missing = [
            key
            for key in incompatible.missing_keys
            if not key.startswith(exclusions)
        ]
        if unexpected_missing or incompatible.unexpected_keys:
            raise ValueError(
                f"{label} warmstart incompatibility: missing={unexpected_missing}, "
                f"unexpected={incompatible.unexpected_keys}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-config", type=Path, required=True)
    parser.add_argument("--framewise-config", type=Path, required=True)
    parser.add_argument("--a-config", type=Path)
    parser.add_argument("--b-config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    fixed, framewise = validate_ae_pair(
        args.fixed_config.resolve(), args.framewise_config.resolve()
    )
    del fixed
    downstream = []
    if (args.a_config is None) != (args.b_config is None):
        raise ValueError("--a-config and --b-config must be supplied together")
    if args.a_config is not None:
        cell_a, cell_b = validate_ab_pair(
            args.a_config.resolve(), args.b_config.resolve()
        )
        downstream = [("cell A", cell_a), ("cell B", cell_b)]
    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint.resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        validate_checkpoint(framewise, checkpoint_path, downstream)
    print("K=5 attribute-temporality pipeline validation passed")


if __name__ == "__main__":
    main()
