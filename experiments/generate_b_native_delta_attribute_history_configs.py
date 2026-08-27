#!/usr/bin/env python3
"""Generate matched 75-epoch Cell-A/Cell-B prior ablations."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


NUM_EPOCHS = 75
NUM_PROCESSES = 2
VARIANTS = {
    "B_native_delta_no_depth_no_transparency_full_history": {
        "history_length": 10,
        "prior_type": "position_only_native_delta",
    },
    "B_native_delta_no_depth_no_transparency_markov1": {
        "history_length": 1,
        "prior_type": "position_only_native_delta",
    },
    "A_legacy_no_depth_no_transparency_matched": {
        # Inactive under the coupled legacy prior; 10 keeps this matched to
        # full-history B in every model setting except the prior family.
        "history_length": 10,
        "prior_type": "legacy",
    },
}


def generate(
    *,
    base_config: Path,
    config_root: Path,
    output_root: Path,
    dataset_root: Path,
    seed: int,
) -> Path:
    base = json.loads(base_config.read_text())
    timestep_horizon = int(base["timestep_horizon"])
    expected_full_history = VARIANTS[
        "B_native_delta_no_depth_no_transparency_full_history"
    ]["history_length"]
    if timestep_horizon != expected_full_history:
        raise ValueError(
            "The full-history ablation is defined for timestep_horizon="
            f"{expected_full_history}, got {timestep_horizon}"
        )

    registry = {
        "description": (
            "Matched 75-epoch scratch ablation without depth/transparency: "
            "Cell-B native-delta with full-history or Markov-1 attributes, "
            "plus a coupled legacy Cell-A control."
        ),
        "base_config": str(base_config.resolve()),
        "runs": [],
    }
    for cell, spec in VARIANTS.items():
        history_length = int(spec["history_length"])
        prior_type = str(spec["prior_type"])
        stage1_dir = output_root / "balls" / cell / f"seed_{seed}" / "stage1"
        stage2_dir = output_root / "balls" / cell / f"seed_{seed}" / "stage2"
        config = deepcopy(base)
        config.update(
            {
                "root": str(dataset_root),
                "device": "cuda:0",
                "load_model": False,
                "pretrained_path": None,
                "num_epochs": NUM_EPOCHS,
                "accelerate_num_processes": NUM_PROCESSES,
                "max_train_steps": None,
                "checkpoint_load_mode": "resume",
                "seed": int(seed),
                "experiment_cell": cell,
                "run_prefix": f"_matrix_{cell}_seed{seed}",
                "position_prior_type": prior_type,
                "dynamics_prior_type": prior_type,
                "resolved_position_prior_type": prior_type,
                "attribute_prior_type": "all_native",
                "attribute_dynamics_history_length": history_length,
                "use_depth": False,
                "use_transparency": False,
                "use_scale": True,
                "content_mode": "framewise_debug",
                "background_mode": "framewise_debug",
                "scale_mode": "framewise_debug",
                "composition_mode": "legacy_depth",
                "output_dir": str(stage1_dir),
                "stage2_output_dir": str(stage2_dir),
            }
        )
        config_path = config_root / "balls" / cell / f"seed_{seed}.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        registry["runs"].append(
            {
                "dataset": "balls",
                "loader_ds": config["ds"],
                "cell": cell,
                "seed": int(seed),
                "slots": int(config["n_kp_enc"]),
                "position_prior_type": config["position_prior_type"],
                "attribute_prior_type": config["attribute_prior_type"],
                "attribute_dynamics_history_length": history_length,
                "num_epochs": int(config["num_epochs"]),
                "accelerate_num_processes": int(
                    config["accelerate_num_processes"]
                ),
                "initialization": "scratch",
                "config": str(config_path),
                "stage1_dir": str(stage1_dir),
                "stage1_checkpoint": str(
                    stage1_dir / "saves" / "stage1_native_best.pth"
                ),
                "stage2_dir": str(stage2_dir),
                "stage2_checkpoint": str(
                    stage2_dir / "saves" / "stage2_best.pth"
                ),
                "train_cond_steps": config.get("cond_steps"),
                "validation_cond_steps": config.get(
                    "validation_cond_steps", config.get("cond_steps")
                ),
            }
        )

    registry_path = config_root / "run_registry.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(registry_path)
    return registry_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path("configs/experiments/matrix_a_g/balls/B/seed_0.json"),
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path(
            "configs/experiments/matrix_b_native_delta_attribute_history"
        ),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/matrix_a_g")
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/BALLS_INTERACTION"),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(
        base_config=args.base_config.expanduser().resolve(),
        config_root=args.config_root.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        dataset_root=args.dataset_root.expanduser().resolve(),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
