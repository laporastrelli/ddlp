#!/usr/bin/env python3
"""Generate the deterministic K=4 stage-2 AE config from the v4 recipe."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


VARIANT = (
    "ae_k4_stage2_rgb_burnin_bg_proposal_local_head_scale_"
    "tracking_ramp_warmup_freeze_heatmap_warmup20"
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def generate(
    *,
    base_config: Path,
    config_root: Path,
    output_root: Path,
    data_root: Path,
    seed: int,
) -> Path:
    base = _load_json(base_config)
    stage1_dir = output_root / "stage2_balls" / VARIANT / f"seed_{seed}"
    config = deepcopy(base)
    config.update(
        {
            "ds": "stage2_balls",
            "root": str(data_root),
            "seed": int(seed),
            "deterministic_ae_variant": VARIANT,
            "run_prefix": f"_stage2_deterministic_{VARIANT}_seed{seed}",
            "output_dir": str(stage1_dir),

            # Stage-2 has four dynamic objects and two static obstacles.
            # Dynamic slots should model the moving objects only.
            "n_kp_enc": 4,
            "topk": 4,
            "n_active": 4,
            "stage2_n_active": 4,
            "train_animation_horizon": 60,
            "validation_horizon": 100,
            "validation_cond_steps": 10,

            # Deterministic AE from scratch.
            "deterministic_model": True,
            "dynamics_mode": "none",
            "training_stage": "native_ddlp",
            "start_dyn_epoch": 0,
            "warmup_epoch": 0,
            "load_model": False,
            "pretrained_path": None,
            "checkpoint_load_mode": "resume",

            # The v4 tracking/proposal recipe, adapted to K=4.
            "proposal_type": "full_image_heatmap",
            "proposal_selection_method": "variance_nms",
            "n_proposal_candidates": 16,
            "proposal_freeze_epoch": 20,
            "proposal_freeze_target": "heatmap",
            "sequence_encoder_mode": "tracking",
            "offset_warmup_epochs": 20,
            "offset_warmup_ramp_epochs": 5,
            "offset_warmup_force_framewise": True,
            "offset_warmup_force_framewise_during_ramp": False,
            "offset_std": 0.2,

            # Proposal-local scale with bounds adjusted for stage-2 object sizes.
            "use_scale": True,
            "scale_mode": "proposal_local_head",
            "proposal_scale_head_init": 0.22,
            "scale_min": 0.10,
            "scale_max": 0.35,

            # Static properties should be burn-in quantities, not future
            # averages.  Stage-2 has static obstacles, so use a per-video
            # background latent rather than a global RGB background.
            "content_mode": "burnin_mean",
            "background_mode": "burnin_mean",
            "use_sequence_shared_bg": False,
            "use_fixed_background": False,
            "learn_fixed_background": True,
            "learn_fixed_RGB_background": False,

            "use_recentering": True,
            "recenter_update_position": False,
            "recenter_weight_mode": "alpha",
            "use_depth": False,
            "use_transparency": False,
            "composition_mode": "premult_alpha",

            # Train on short non-overlapping windows from the 60-frame train
            # episodes. Validation episodes are 960 frames but the AE validation
            # path only consumes the configured window length.
            "dataset_kwargs": {
                "train_window_mode": "non_overlapping",
            },
        }
    )

    config_path = config_root / "stage2_balls" / VARIANT / f"seed_{seed}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    registry = {
        "description": (
            "Deterministic K=4 stage-2 AE trained from scratch with the "
            "successful v4 heatmap-freeze/proposal-local-scale recipe."
        ),
        "base_config": str(base_config),
        "data_root": str(data_root),
        "runs": [
            {
                "dataset": "stage2_balls",
                "variant": VARIANT,
                "seed": int(seed),
                "config": str(config_path),
                "stage1_dir": str(stage1_dir),
                "stage1_checkpoint": str(
                    stage1_dir / "saves" / "stage1_native_best_lpips.pth"
                ),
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
            "/data2/users/lr4617/ddlp_minimal_equivariant/configs/balls.json"
        ),
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "configs/experiments/stage2_deterministic_ae"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "outputs/stage2_deterministic_ae"
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/data/stage2_balls_hdf5"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(
        base_config=args.base_config.expanduser().resolve(),
        config_root=args.config_root.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        data_root=args.data_root.expanduser().resolve(),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
