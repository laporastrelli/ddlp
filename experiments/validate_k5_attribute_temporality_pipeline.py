#!/usr/bin/env python3
"""Validate the controlled K=5 AE and A/B warmstart experiment contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from experiments.attribute_temporality_ae_profiles import (
        AEProfile,
        get_profile,
        normalize_attribute_mode,
        validate_dataset_files,
    )
except ModuleNotFoundError:
    from attribute_temporality_ae_profiles import (
        AEProfile,
        get_profile,
        normalize_attribute_mode,
        validate_dataset_files,
    )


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


def validate_profile_config(
    config_path: Path,
    profile_name: str,
    attribute_mode: str,
    *,
    data_root: Path | None = None,
    check_dataset: bool = True,
    n_kp_enc_override: int | None = None,
    profile_label: str | None = None,
) -> dict:
    profile = get_profile(profile_name)
    attribute_mode = normalize_attribute_mode(attribute_mode)
    n_kp_enc = (
        profile.n_kp_enc
        if n_kp_enc_override is None
        else int(n_kp_enc_override)
    )
    if n_kp_enc < 1:
        raise ValueError("n_kp_enc_override must be positive")
    effective_profile_name = (
        profile.name if profile_label is None else str(profile_label).strip()
    )
    if not effective_profile_name:
        raise ValueError("profile_label must not be empty")
    config = _load(config_path)
    common = {
        "ae_profile": effective_profile_name,
        "ds": profile.ds_name,
        "dataset_label": profile.dataset_label,
        "n_kp_enc": n_kp_enc,
        "topk": profile.n_kp_enc,
        "n_active": profile.num_dynamic_objects,
        "stage2_n_active": profile.num_dynamic_objects,
        "num_dynamic_objects": profile.num_dynamic_objects,
        "batch_size": profile.batch_size,
        "num_epochs": 150,
        "num_static_frames": profile.num_static_frames,
        "timestep_horizon": profile.timestep_horizon,
        "cond_steps": profile.timestep_horizon,
        "validation_cond_steps": profile.timestep_horizon,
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
        "proposal_scale_head_init": profile.proposal_scale_head_init,
        "proposal_scale_residual_init": 0.0,
        "scale_min": profile.scale_min,
        "scale_max": profile.scale_max,
        "proposal_context_mode": "none",
        "proposal_context_validation": "strict",
        "use_depth": False,
        "use_transparency": False,
        "composition_mode": "premult_alpha",
    }
    _require(config, common, f"{profile.name} {attribute_mode} AE")
    expected_windows = {
        "train_window_mode": profile.train_window_mode,
        "train_window_stride": profile.train_window_stride,
    }
    if config.get("dataset_kwargs") != expected_windows:
        raise ValueError(
            f"{profile.name} window contract mismatch: "
            f"{config.get('dataset_kwargs')!r} != {expected_windows!r}"
        )
    temporality = {
        "fixed": {
            "attribute_temporality": "fixed",
            "content_mode": "burnin_mean",
            "background_mode": "burnin_mean",
            "scale_mode": "proposal_local_head",
        },
        "framewise": {
            "attribute_temporality": "framewise",
            "content_mode": "framewise_debug",
            "background_mode": "framewise_debug",
            "scale_mode": "proposal_local_head_framewise",
        },
    }
    _require(config, temporality[attribute_mode], f"{attribute_mode} AE")
    if not config.get("source_revision"):
        raise ValueError("generated config is missing source_revision")
    if not config.get("source_diff_sha256"):
        raise ValueError("generated config is missing source_diff_sha256")
    if config.get("load_model"):
        if config.get("checkpoint_load_mode") != "resume":
            raise ValueError("AE resume must use checkpoint_load_mode='resume'")
        checkpoint = Path(str(config.get("pretrained_path", "")))
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    elif config.get("pretrained_path") is not None:
        raise ValueError("fresh AE config must not set pretrained_path")

    resolved_data_root = (
        Path(data_root).expanduser().resolve()
        if data_root is not None
        else Path(config["root"]).expanduser().resolve()
    )
    if Path(config["root"]).expanduser().resolve() != resolved_data_root:
        raise ValueError(
            f"config root {config['root']} does not match {resolved_data_root}"
        )
    if check_dataset:
        _validate_dataset(profile, resolved_data_root)
    return config


def _validate_dataset(profile: AEProfile, data_root: Path) -> None:
    import h5py

    validate_dataset_files(profile, data_root)
    for split in profile.required_splits:
        path = data_root / f"{split}.hdf5"
        with h5py.File(path, "r") as h5:
            if "imgs" not in h5:
                raise ValueError(f"{path} has no imgs dataset")
            if int(h5["imgs"].shape[1]) < profile.input_frames:
                raise ValueError(
                    f"{path} has {h5['imgs'].shape[1]} frames; "
                    f"{profile.input_frames} are required"
                )
            if "positions" in h5 and int(h5["positions"].shape[2]) != (
                profile.num_dynamic_objects
            ):
                raise ValueError(
                    f"{path} has {h5['positions'].shape[2]} dynamic objects; "
                    f"expected {profile.num_dynamic_objects}"
                )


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
    from utils.checkpoint_loading import (
        classify_weights_only_compatibility,
        filter_checkpoint_state_dict_for_weights_only,
    )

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
            filter_checkpoint_state_dict_for_weights_only(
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
        compatibility = classify_weights_only_compatibility(
            incompatible,
            allowed_missing_prefixes=exclusions,
        )
        if not compatibility.compatible:
            raise ValueError(
                f"{label} warmstart incompatibility: "
                f"missing={compatibility.unexpected_missing_keys}, "
                f"unexpected={compatibility.unexpected_keys}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", choices=["stage2_k5", "balls_k3"])
    parser.add_argument("--attribute-mode", choices=["fixed", "framewise"])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--n-kp-enc", type=int)
    parser.add_argument("--profile-label")
    parser.add_argument("--skip-dataset-preflight", action="store_true")
    parser.add_argument("--fixed-config", type=Path)
    parser.add_argument("--framewise-config", type=Path)
    parser.add_argument("--a-config", type=Path)
    parser.add_argument("--b-config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    if args.config is not None:
        if args.profile is None or args.attribute_mode is None:
            raise ValueError(
                "--config requires --profile and --attribute-mode"
            )
        if args.fixed_config is not None or args.framewise_config is not None:
            raise ValueError(
                "--config cannot be combined with the legacy AE-pair options"
            )
        validate_profile_config(
            args.config.expanduser().resolve(),
            args.profile,
            args.attribute_mode,
            data_root=args.data_root,
            check_dataset=not args.skip_dataset_preflight,
            n_kp_enc_override=args.n_kp_enc,
            profile_label=args.profile_label,
        )
        print(
            f"{args.profile_label or args.profile} "
            f"{args.attribute_mode} AE validation passed"
        )
        return

    if args.fixed_config is None or args.framewise_config is None:
        raise ValueError(
            "supply --config/--profile/--attribute-mode or both "
            "--fixed-config and --framewise-config"
        )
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
