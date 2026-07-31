#!/usr/bin/env python3
"""Generate one scratch joint-tracking deterministic AE configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from experiments.attribute_temporality_ae_profiles import get_profile
    from experiments.generate_stage2_deterministic_ae_config import generate
    from experiments.joint_tracking_ae_contract import (
        joint_tracking_variant,
        normalize_joint_tracking_cell,
        proposal_context_spec,
    )
except ModuleNotFoundError:
    from attribute_temporality_ae_profiles import get_profile
    from generate_stage2_deterministic_ae_config import generate
    from joint_tracking_ae_contract import (
        joint_tracking_variant,
        normalize_joint_tracking_cell,
        proposal_context_spec,
    )


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def generate_joint_tracking_config(
    *,
    repo_dir: Path,
    profile_name: str,
    cell: str,
    config_root: Path,
    output_root: Path,
    data_root: Path | None,
    seed: int,
    num_epochs: int,
    resume_mode: str,
    source_revision: str | None,
    source_diff_sha256: str | None,
) -> Path:
    repo_dir = Path(repo_dir).expanduser().resolve()
    profile = get_profile(profile_name)
    cell = normalize_joint_tracking_cell(cell)
    spec = proposal_context_spec(profile)
    data_root = (
        profile.data_root(repo_dir)
        if data_root is None
        else Path(data_root).expanduser().resolve()
    )
    config_root = Path(config_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    variant = joint_tracking_variant(profile, cell)
    run_dir = output_root / profile.dataset_label / variant / f"seed_{seed}"
    last_checkpoint = run_dir / "saves" / "stage1_native_last.pth"

    resume_mode = str(resume_mode).strip().lower()
    if resume_mode not in {"auto", "never", "required"}:
        raise ValueError("resume_mode must be auto, never, or required")
    if resume_mode == "required" and not last_checkpoint.is_file():
        raise FileNotFoundError(last_checkpoint)
    resume_checkpoint = (
        last_checkpoint
        if resume_mode != "never" and last_checkpoint.is_file()
        else None
    )

    config_path = generate(
        base_config=repo_dir / "configs" / "balls.json",
        config_root=config_root,
        output_root=output_root,
        data_root=data_root,
        dataset_label=profile.dataset_label,
        ds_name=profile.ds_name,
        n_kp_enc=profile.n_kp_enc,
        num_dynamic_objects=profile.num_dynamic_objects,
        proposal_scale_head_init=profile.proposal_scale_head_init,
        scale_min=profile.scale_min,
        scale_max=profile.scale_max,
        num_static_frames=profile.num_static_frames,
        timestep_horizon=profile.timestep_horizon,
        cond_steps=profile.timestep_horizon,
        seed=seed,
        attribute_mode="framewise",
        variant_name=variant,
        proposal_freeze_epoch=30,
        train_window_mode=profile.train_window_mode,
        train_window_stride=profile.train_window_stride,
        batch_size=profile.batch_size,
        num_epochs=num_epochs,
        source_revision=source_revision,
        source_diff_sha256=source_diff_sha256,
        resume_checkpoint=resume_checkpoint,
        profile_name=profile.name,
    )

    config = json.loads(config_path.read_text())
    config.update(
        {
            "ae_training_routine": "joint_tracking",
            "joint_tracking_cell": cell,
            "start_dyn_epoch": int(num_epochs) + 1,
            "warmup_epoch": 0,
            "sequence_encoder_mode": "tracking",
            "offset_warmup_epochs": 0,
            "offset_warmup_ramp_epochs": 0,
            "offset_warmup_force_framewise": False,
            "offset_warmup_force_framewise_during_ramp": False,
            "train_enc_prior": True,
            "proposal_freeze_epoch": None,
            "proposal_context_mode": "none" if cell == "J0" else "strided",
            "proposal_context_aggregate": "pool_nms",
            "proposal_context_scale_source": "selected_context",
            "proposal_context_validation": "strict",
            "proposal_context_num_frames": spec.num_frames,
            "proposal_context_stride": spec.stride,
            "proposal_context_max_frame": spec.max_frame,
            "proposal_context_until_epoch": None,
        }
    )
    _write_json(config_path, config)

    registry_path = (
        config_root
        / profile.dataset_label
        / f"run_registry_{variant}.json"
    )
    registry = json.loads(registry_path.read_text())
    registry.update(
        {
            "description": (
                f"{cell} scratch joint-tracking deterministic AE on "
                f"{profile.dataset_label}; dynamics are disabled."
            ),
            "ae_training_routine": "joint_tracking",
            "joint_tracking_cell": cell,
            "proposal_context_mode": config["proposal_context_mode"],
            "proposal_context_indices": (
                [] if cell == "J0" else spec.indices
            ),
        }
    )
    for run in registry["runs"]:
        run.update(
            {
                "joint_tracking_cell": cell,
                "proposal_context_mode": config["proposal_context_mode"],
            }
        )
    _write_json(registry_path, registry)
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=["stage2_k5", "balls_k3"],
    )
    parser.add_argument("--cell", required=True, choices=["J0", "J1"])
    parser.add_argument("--config-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-epochs", type=int, default=150)
    parser.add_argument(
        "--resume",
        choices=["auto", "never", "required"],
        default="auto",
    )
    parser.add_argument("--source-revision")
    parser.add_argument("--source-diff-sha256")
    args = parser.parse_args()
    generate_joint_tracking_config(
        repo_dir=args.repo_dir,
        profile_name=args.profile,
        cell=args.cell,
        config_root=args.config_root,
        output_root=args.output_root,
        data_root=args.data_root,
        seed=args.seed,
        num_epochs=args.num_epochs,
        resume_mode=args.resume,
        source_revision=args.source_revision,
        source_diff_sha256=args.source_diff_sha256,
    )


if __name__ == "__main__":
    main()
