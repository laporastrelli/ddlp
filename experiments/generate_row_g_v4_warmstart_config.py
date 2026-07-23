#!/usr/bin/env python3
"""Generate a row-G full-VAE config warm-started from the v4 deterministic AE."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


DEFAULT_SOURCE_RUN = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/"
    "matrix_a_g_deterministic_v4/balls/"
    "ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup_"
    "freeze_heatmap_warmup20/seed_0"
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _checkpoint_path(source_run: Path, alias: str) -> Path:
    names = {
        "best": "stage1_native_best.pth",
        "best_lpips": "stage1_native_best_lpips.pth",
        "last": "stage1_native_last.pth",
    }
    if alias not in names:
        raise ValueError(f"Unknown checkpoint alias {alias!r}")
    return source_run / "saves" / names[alias]


def generate(
    *,
    base_config: Path,
    config_root: Path,
    output_root: Path,
    source_run: Path,
    checkpoint_path: Path | None,
    checkpoint_alias: str,
    allow_missing_checkpoint: bool,
    dataset_root: Path | None,
    seed: int,
) -> Path:
    base = _load_json(base_config)
    source_checkpoint = (
        checkpoint_path
        if checkpoint_path is not None
        else _checkpoint_path(source_run, checkpoint_alias)
    )
    if not source_checkpoint.is_file() and not allow_missing_checkpoint:
        raise FileNotFoundError(source_checkpoint)

    stage1_dir = output_root / "balls" / "G_v4_warmstart" / f"seed_{seed}" / "stage1"
    stage2_dir = output_root / "balls" / "G_v4_warmstart" / f"seed_{seed}" / "stage2"
    config = deepcopy(base)
    config.update(
        {
            "seed": int(seed),
            "experiment_cell": "G_v4_warmstart",
            "run_prefix": f"_matrix_G_v4_warmstart_seed{seed}",
            "output_dir": str(stage1_dir),
            "stage2_output_dir": str(stage2_dir),

            # Row-G representation: matched physical slots, position-only
            # dynamics, and static non-position latents.  Keep the v4 fixed
            # RGB background pathway for the BALLS_INTERACTION warm start; the
            # source deterministic AE did not train the background
            # encoder/decoder path used by background_mode='burnin_mean'.
            "n_kp_enc": 3,
            "topk": 3,
            "content_mode": "burnin_mean",
            "background_mode": "burnin_mean",
            "scale_mode": "proposal_local_head",
            "use_sequence_shared_bg": False,
            "use_fixed_background": True,
            "learn_fixed_background": False,
            "learn_fixed_RGB_background": True,
            "use_scale": True,
            "scale_min": 0.15,
            "scale_max": 0.35,
            "proposal_scale_head_init": 0.25,

            # Successful v4 proposal/geometry recipe.
            "proposal_type": "full_image_heatmap",
            "proposal_selection_method": "variance_nms",
            "n_proposal_candidates": 12,
            "proposal_freeze_epoch": 0,
            "proposal_freeze_target": "heatmap",
            "sequence_encoder_mode": "tracking",
            "offset_warmup_epochs": 0,
            "offset_warmup_ramp_epochs": 0,
            "offset_warmup_force_framewise": False,
            "offset_warmup_force_framewise_during_ramp": False,
            "offset_std": 0.2,
            "use_recentering": True,
            "recenter_update_position": False,
            "recenter_weight_mode": "alpha",
            "use_depth": False,
            "use_transparency": False,
            "composition_mode": "premult_alpha",

            # Go directly into stochastic VAE training, but delay the
            # newly-initialized dynamics/free-collision prior until epoch 5 so
            # the stochastic posterior can settle around the warm-started AE
            # representation first.  ``start_dyn_epoch`` is honored only by
            # dynamics_mode='scheduled'.
            "deterministic_model": False,
            "posterior_stochastic_start_epoch": 0,
            "noisy_warmup_enabled": False,
            "dynamics_mode": "scheduled",
            "start_dyn_epoch": 5,
            "warmup_epoch": 0,
            "beta_dyn_ramp_epochs": 0,

            # Row-G/free-collision prior.
            "position_prior_type": "free_collision",
            "resolved_position_prior_type": "free_collision",
            "dynamics_prior_type": "free_collision",
            "attribute_prior_type": "static_broadcast",
            "dynamics_environment_enabled": True,
            "dynamics_environment_grid_size": 8,
            "dynamics_acceleration_bound_enabled": False,
            "position_bound_loss_weight": 0.01,

            # Deterministic-AE -> full-VAE warm start.
            "load_model": True,
            "pretrained_path": str(source_checkpoint),
            "checkpoint_load_mode": "weights_only",
            "reset_posterior_logvar_on_load": True,
            "ignore_incompatible_checkpoint_shapes": True,
            "warmstart_source_run": str(source_run),
            "warmstart_checkpoint_alias": checkpoint_alias,
            "warmstart_checkpoint": str(source_checkpoint),
        }
    )
    if dataset_root is not None:
        config["root"] = str(dataset_root)

    config_path = (
        config_root / "balls" / "G_v4_warmstart" / f"seed_{seed}.json"
    )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    registry = {
        "description": "Row-G full VAE warm-started from deterministic v4 AE.",
        "base_config": str(base_config),
        "source_run": str(source_run),
        "checkpoint_alias": checkpoint_alias,
        "runs": [
            {
                "dataset": "balls",
                "cell": "G_v4_warmstart",
                "seed": int(seed),
                "config": str(config_path),
                "stage1_dir": str(stage1_dir),
                "stage1_checkpoint": str(stage1_dir / "saves" / "stage1_native_best_lpips.pth"),
                "stage2_dir": str(stage2_dir),
                "stage2_checkpoint": str(stage2_dir / "saves" / "stage2_rollout_best.pth"),
            }
        ],
    }
    registry_path = config_root / "run_registry.json"
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(config_path)
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "configs/experiments/matrix_a_g/balls/G/seed_0.json"
        ),
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "configs/experiments/matrix_a_g_row_g_v4_warmstart"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g"
        ),
    )
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help=(
            "Explicit v4 warm-start checkpoint path. This can be a "
            "placeholder when --allow-missing-checkpoint is set."
        ),
    )
    parser.add_argument(
        "--checkpoint-alias",
        choices=["best", "best_lpips", "last"],
        default="best",
    )
    parser.add_argument(
        "--allow-missing-checkpoint",
        action="store_true",
        help=(
            "Generate the config even when the selected warm-start "
            "checkpoint is not present locally."
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional BALLS_INTERACTION root written into the generated config.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(
        base_config=args.base_config.expanduser().resolve(),
        config_root=args.config_root.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        source_run=args.source_run.expanduser().resolve(),
        checkpoint_path=(
            args.checkpoint_path.expanduser().resolve()
            if args.checkpoint_path is not None
            else None
        ),
        checkpoint_alias=args.checkpoint_alias,
        allow_missing_checkpoint=args.allow_missing_checkpoint,
        dataset_root=(
            args.dataset_root.expanduser().resolve()
            if args.dataset_root is not None
            else None
        ),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
