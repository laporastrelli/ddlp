#!/usr/bin/env python3
"""Generate K=5 A/B configs warm-started from the framewise deterministic AE."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


CELLS = {
    "A_k5_framewise_ae_warmstart": {
        "position_prior_type": "legacy",
        "attribute_prior_type": "all_native",
    },
    "B_k5_framewise_ae_warmstart": {
        "position_prior_type": "free_collision",
        "attribute_prior_type": "all_native",
    },
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def generate(
    *,
    ae_config: Path,
    ae_checkpoint: Path,
    config_root: Path,
    output_root: Path,
    seed: int,
    num_epochs: int = 75,
) -> Path:
    base = _load(ae_config)
    if int(base.get("n_kp_enc", -1)) != 5:
        raise ValueError("The shared A/B warmstart contract requires n_kp_enc=5")
    if base.get("scale_mode") != "proposal_local_head_framewise":
        raise ValueError(
            "The shared A/B warmstart requires proposal_local_head_framewise"
        )
    if base.get("content_mode") != "framewise_debug":
        raise ValueError("The shared A/B warmstart requires framewise content")
    if base.get("background_mode") != "framewise_debug":
        raise ValueError("The shared A/B warmstart requires framewise background")

    registry = {
        "description": "K=5 A/B models sharing one framewise deterministic AE warmstart.",
        "ae_config": str(ae_config),
        "ae_checkpoint": str(ae_checkpoint),
        "runs": [],
    }
    dataset_label = str(base.get("dataset_label", "stage2_balls"))
    for cell, profile in CELLS.items():
        config = deepcopy(base)
        stage1_dir = output_root / dataset_label / cell / f"seed_{seed}" / "stage1"
        stage2_dir = output_root / dataset_label / cell / f"seed_{seed}" / "stage2"
        prior = profile["position_prior_type"]
        config.update(
            {
                "seed": int(seed),
                "experiment_cell": cell,
                "run_prefix": f"_{dataset_label}_{cell}_seed{seed}",
                "output_dir": str(stage1_dir),
                "stage2_output_dir": str(stage2_dir),
                "num_epochs": int(num_epochs),
                "load_model": True,
                "pretrained_path": str(ae_checkpoint),
                "checkpoint_load_mode": "weights_only",
                "checkpoint_exclude_prefixes": [
                    "dyn_module.",
                    "position_dyn_module.",
                    "attribute_dyn_module.",
                ],
                "ignore_incompatible_checkpoint_shapes": False,
                "reset_posterior_logvar_on_load": True,
                "deterministic_model": False,
                "posterior_stochastic_start_epoch": 0,
                "noisy_warmup_enabled": False,
                "dynamics_mode": "scheduled",
                "start_dyn_epoch": 15,
                "beta_dyn_ramp_epochs": 0,
                "position_prior_type": prior,
                "dynamics_prior_type": prior,
                "resolved_position_prior_type": prior,
                "attribute_prior_type": profile["attribute_prior_type"],
                "timestep_horizon": 10,
                "cond_steps": 10,
                "validation_cond_steps": 10,
                "num_static_frames": 4,
                "proposal_freeze_epoch": 0,
                "proposal_freeze_target": "heatmap",
                "sequence_encoder_mode": "tracking",
                "offset_warmup_epochs": 0,
                "offset_warmup_ramp_epochs": 0,
                "offset_warmup_force_framewise": False,
                "offset_warmup_force_framewise_during_ramp": False,
                "proposal_context_mode": "none",
                "proposal_context_validation": "strict",
                "dataset_kwargs": {"train_window_mode": "random"},
                "warmstart_ae_config": str(ae_config),
                "warmstart_ae_checkpoint": str(ae_checkpoint),
            }
        )
        config.pop("deterministic_ae_variant", None)
        config_path = config_root / dataset_label / cell / f"seed_{seed}.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        registry["runs"].append(
            {
                "cell": cell,
                "seed": int(seed),
                "config": str(config_path),
                "stage1_dir": str(stage1_dir),
                "stage2_dir": str(stage2_dir),
            }
        )

    registry_path = config_root / dataset_label / "run_registry.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(registry_path)
    return registry_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ae-config", type=Path, required=True)
    parser.add_argument("--ae-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path("configs/experiments/matrix_ab_k5_framewise_warmstart"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/matrix_ab_k5_framewise_warmstart"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-epochs", type=int, default=75)
    args = parser.parse_args()
    generate(
        ae_config=args.ae_config.expanduser().resolve(),
        ae_checkpoint=args.ae_checkpoint.expanduser().resolve(),
        config_root=args.config_root.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        seed=args.seed,
        num_epochs=args.num_epochs,
    )


if __name__ == "__main__":
    main()
