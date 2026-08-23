#!/usr/bin/env python3
"""Generate one deterministic AE runtime config from a named profile."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from experiments.attribute_temporality_ae_profiles import (
        get_profile,
        normalize_attribute_mode,
    )
    from experiments.generate_stage2_deterministic_ae_config import generate
except ModuleNotFoundError:
    from attribute_temporality_ae_profiles import (
        get_profile,
        normalize_attribute_mode,
    )
    from generate_stage2_deterministic_ae_config import generate


def generate_profile_config(
    *,
    repo_dir: Path,
    profile_name: str,
    attribute_mode: str,
    config_root: Path,
    output_root: Path,
    data_root: Path | None,
    seed: int,
    num_epochs: int,
    resume_mode: str,
    source_revision: str | None,
    source_diff_sha256: str | None,
    n_kp_enc_override: int | None = None,
    profile_label: str | None = None,
) -> Path:
    repo_dir = Path(repo_dir).expanduser().resolve()
    profile = get_profile(profile_name)
    attribute_mode = normalize_attribute_mode(attribute_mode)
    data_root = (
        profile.data_root(repo_dir)
        if data_root is None
        else Path(data_root).expanduser().resolve()
    )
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
    variant = f"ae_k{n_kp_enc}_{attribute_mode}_attributes_controlled"
    run_dir = (
        Path(output_root).expanduser().resolve()
        / profile.dataset_label
        / variant
        / f"seed_{seed}"
    )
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

    return generate(
        base_config=repo_dir / "configs" / "balls.json",
        config_root=Path(config_root).expanduser().resolve(),
        output_root=Path(output_root).expanduser().resolve(),
        data_root=data_root,
        dataset_label=profile.dataset_label,
        ds_name=profile.ds_name,
        n_kp_enc=n_kp_enc,
        num_dynamic_objects=profile.num_dynamic_objects,
        proposal_scale_head_init=profile.proposal_scale_head_init,
        scale_min=profile.scale_min,
        scale_max=profile.scale_max,
        num_static_frames=profile.num_static_frames,
        timestep_horizon=profile.timestep_horizon,
        cond_steps=profile.timestep_horizon,
        seed=seed,
        attribute_mode=attribute_mode,
        variant_name=variant,
        proposal_freeze_epoch=30,
        train_window_mode=profile.train_window_mode,
        train_window_stride=profile.train_window_stride,
        batch_size=profile.batch_size,
        num_epochs=num_epochs,
        source_revision=source_revision,
        source_diff_sha256=source_diff_sha256,
        resume_checkpoint=resume_checkpoint,
        profile_name=effective_profile_name,
        topk=profile.n_kp_enc,
    )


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
    parser.add_argument(
        "--attribute-mode",
        choices=["fixed", "framewise"],
        default="framewise",
    )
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
    parser.add_argument(
        "--n-kp-enc",
        type=int,
        help="Override only the profile's encoder slot count",
    )
    parser.add_argument(
        "--profile-label",
        help="Run/config label used when applying a controlled override",
    )
    args = parser.parse_args()
    generate_profile_config(
        repo_dir=args.repo_dir,
        profile_name=args.profile,
        attribute_mode=args.attribute_mode,
        config_root=args.config_root,
        output_root=args.output_root,
        data_root=args.data_root,
        seed=args.seed,
        num_epochs=args.num_epochs,
        resume_mode=args.resume,
        source_revision=args.source_revision,
        source_diff_sha256=args.source_diff_sha256,
        n_kp_enc_override=args.n_kp_enc,
        profile_label=args.profile_label,
    )


if __name__ == "__main__":
    main()
