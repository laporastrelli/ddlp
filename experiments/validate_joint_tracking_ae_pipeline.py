#!/usr/bin/env python3
"""Validate one scratch J0/J1 joint-tracking deterministic AE config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

try:
    from experiments.attribute_temporality_ae_profiles import (
        AEProfile,
        get_profile,
        validate_dataset_files,
    )
    from experiments.joint_tracking_ae_contract import (
        joint_tracking_variant,
        normalize_joint_tracking_cell,
        proposal_context_spec,
    )
except ModuleNotFoundError:
    from attribute_temporality_ae_profiles import (
        AEProfile,
        get_profile,
        validate_dataset_files,
    )
    from joint_tracking_ae_contract import (
        joint_tracking_variant,
        normalize_joint_tracking_cell,
        proposal_context_spec,
    )

from utils.model_config import proposal_context_diagnostics
from utils.stage1_schedule import resolve_stage1_epoch_state


def _require(config: dict, expected: dict, label: str) -> None:
    mismatches = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        details = ", ".join(
            f"{key}={actual!r} (expected {wanted!r})"
            for key, (actual, wanted) in mismatches.items()
        )
        raise ValueError(f"{label} contract mismatch: {details}")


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


def validate_joint_tracking_config(
    config_path: Path,
    profile_name: str,
    cell: str,
    *,
    data_root: Path | None = None,
    check_dataset: bool = True,
) -> dict:
    profile = get_profile(profile_name)
    cell = normalize_joint_tracking_cell(cell)
    spec = proposal_context_spec(profile)
    config = json.loads(Path(config_path).read_text())
    num_epochs = int(config["num_epochs"])
    context_mode = "none" if cell == "J0" else "strided"

    _require(
        config,
        {
            "ae_profile": profile.name,
            "ae_training_routine": "joint_tracking",
            "joint_tracking_cell": cell,
            "deterministic_ae_variant": joint_tracking_variant(profile, cell),
            "ds": profile.ds_name,
            "dataset_label": profile.dataset_label,
            "n_kp_enc": profile.n_kp_enc,
            "topk": profile.n_kp_enc,
            "n_active": profile.num_dynamic_objects,
            "num_dynamic_objects": profile.num_dynamic_objects,
            "batch_size": profile.batch_size,
            "num_static_frames": profile.num_static_frames,
            "timestep_horizon": profile.timestep_horizon,
            "cond_steps": profile.timestep_horizon,
            "validation_cond_steps": profile.timestep_horizon,
            "deterministic_model": True,
            "dynamics_mode": "none",
            "start_dyn_epoch": num_epochs + 1,
            "warmup_epoch": 0,
            "sequence_encoder_mode": "tracking",
            "offset_warmup_epochs": 0,
            "offset_warmup_ramp_epochs": 0,
            "offset_warmup_force_framewise": False,
            "offset_warmup_force_framewise_during_ramp": False,
            "content_mode": "framewise_debug",
            "background_mode": "framewise_debug",
            "scale_mode": "proposal_local_head_framewise",
            "train_enc_prior": True,
            "proposal_freeze_epoch": None,
            "proposal_type": "full_image_heatmap",
            "proposal_selection_method": "variance_nms",
            "n_proposal_candidates": 16,
            "proposal_context_mode": context_mode,
            "proposal_context_aggregate": "pool_nms",
            "proposal_context_scale_source": "selected_context",
            "proposal_context_validation": "strict",
            "proposal_context_num_frames": spec.num_frames,
            "proposal_context_stride": spec.stride,
            "proposal_context_max_frame": spec.max_frame,
            "proposal_context_until_epoch": None,
            "use_depth": False,
            "use_transparency": False,
        },
        f"{profile.name} {cell}",
    )
    expected_windows = {
        "train_window_mode": profile.train_window_mode,
        "train_window_stride": profile.train_window_stride,
    }
    if config.get("dataset_kwargs") != expected_windows:
        raise ValueError(
            f"dataset window mismatch: {config.get('dataset_kwargs')!r} "
            f"!= {expected_windows!r}"
        )
    if not config.get("source_revision") or not config.get(
        "source_diff_sha256"
    ):
        raise ValueError("generated config is missing source provenance")
    if config.get("load_model"):
        if config.get("checkpoint_load_mode") != "resume":
            raise ValueError("resume must use checkpoint_load_mode='resume'")
        checkpoint = Path(str(config.get("pretrained_path", ""))).resolve()
        expected_checkpoint = (
            Path(config["output_dir"]).resolve()
            / "saves"
            / "stage1_native_last.pth"
        )
        if checkpoint != expected_checkpoint or not checkpoint.is_file():
            raise ValueError("J0/J1 may resume only from their own last checkpoint")
    elif config.get("pretrained_path") is not None:
        raise ValueError("scratch J0/J1 config must not use a pretrained model")

    for epoch in sorted({0, min(20, num_epochs - 1), num_epochs - 1}):
        state = resolve_stage1_epoch_state(
            config,
            epoch,
            sequence_length=profile.timestep_horizon + 1,
        )
        if not state.deterministic:
            raise ValueError(f"epoch {epoch}: model must remain deterministic")
        if state.run_dynamics:
            raise ValueError(f"epoch {epoch}: dynamics must remain disabled")
        if not state.use_tracking_encoder:
            raise ValueError(f"epoch {epoch}: tracking encoder is not active")
        if state.offset_scale != 1.0:
            raise ValueError(f"epoch {epoch}: posterior offset scale is not 1")
        if state.proposal_freeze_active:
            raise ValueError(f"epoch {epoch}: proposal encoder is frozen")
        diagnostics = proposal_context_diagnostics(
            config,
            epoch,
            sequence_length=profile.timestep_horizon + 1,
            use_tracking_encoder=state.use_tracking_encoder,
        )
        if cell == "J0":
            if diagnostics["context_requested"] or diagnostics[
                "context_consumed"
            ]:
                raise ValueError(f"epoch {epoch}: J0 requested context")
        else:
            if not diagnostics["context_requested"] or not diagnostics[
                "context_consumed"
            ]:
                raise ValueError(f"epoch {epoch}: J1 did not consume context")
            if diagnostics["context_indices"] != spec.indices:
                raise ValueError(
                    f"epoch {epoch}: context indices "
                    f"{diagnostics['context_indices']} != {spec.indices}"
                )
            if max(diagnostics["context_indices"]) >= profile.num_static_frames:
                raise ValueError("J1 proposal context leaves the burn-in window")

    resolved_data_root = (
        Path(data_root).expanduser().resolve()
        if data_root is not None
        else Path(config["root"]).expanduser().resolve()
    )
    if Path(config["root"]).expanduser().resolve() != resolved_data_root:
        raise ValueError("config root does not match the requested data root")
    if check_dataset:
        _validate_dataset(profile, resolved_data_root)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--profile",
        required=True,
        choices=["stage2_k5", "balls_k3"],
    )
    parser.add_argument("--cell", required=True, choices=["J0", "J1"])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--skip-dataset-preflight", action="store_true")
    args = parser.parse_args()
    validate_joint_tracking_config(
        args.config.expanduser().resolve(),
        args.profile,
        args.cell,
        data_root=args.data_root,
        check_dataset=not args.skip_dataset_preflight,
    )
    print(f"{args.profile} {args.cell} joint-tracking AE validation passed")


if __name__ == "__main__":
    main()
