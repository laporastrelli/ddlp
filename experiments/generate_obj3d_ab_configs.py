#!/usr/bin/env python3
"""Generate matched OBJ3D128 Cell-A/Cell-B configs and smoke variants."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


CELLS = {
    "A_legacy_no_depth_no_transparency_matched": "legacy",
    "B_native_delta_no_depth_no_transparency_full_history": (
        "position_only_native_delta"
    ),
}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def generate(
    *,
    base_config: Path,
    config_root: Path,
    output_root: Path,
    dataset_root: Path,
    smoke_output_root: Path,
    seed: int,
) -> Path:
    base = json.loads(base_config.read_text())
    if base.get("ds") != "obj3d128":
        raise ValueError("base config must use ds=obj3d128")
    if int(base.get("timestep_horizon", -1)) != 10:
        raise ValueError("the full-history comparison requires timestep_horizon=10")

    registry = {
        "description": (
            "Matched scratch OBJ3D128 Cell-A/Cell-B comparison. Native OBJ3D "
            "dataset, capacity, loss, and schedule settings are retained; "
            "dynamics begin at epoch 15 by explicit experiment request."
        ),
        "base_config": str(base_config.resolve()),
        "dataset_root": str(dataset_root.resolve()),
        "runs": [],
    }

    for cell, prior_type in CELLS.items():
        stage1_dir = output_root / "obj3d128" / cell / f"seed_{seed}" / "stage1"
        stage2_dir = output_root / "obj3d128" / cell / f"seed_{seed}" / "stage2"
        config = deepcopy(base)
        config.update(
            {
                "root": str(dataset_root.resolve()),
                "device": "cuda",
                "load_model": False,
                "pretrained_path": None,
                "num_epochs": 150,
                "start_dyn_epoch": 15,
                "checkpoint_load_mode": "resume",
                "seed": int(seed),
                "experiment_cell": cell,
                "training_stage": "native_ddlp",
                "run_prefix": f"_matrix_{cell}_obj3d128_seed{seed}",
                "position_prior_type": prior_type,
                "dynamics_prior_type": prior_type,
                "resolved_position_prior_type": prior_type,
                "attribute_prior_type": "all_native",
                "attribute_dynamics_history_length": 10,
                "use_depth": False,
                "use_transparency": False,
                "use_scale": True,
                "content_mode": "framewise_debug",
                "background_mode": "framewise_debug",
                "scale_mode": "framewise_debug",
                "composition_mode": "legacy_depth",
                "dynamics_mode": "scheduled",
                "deterministic_model": False,
                "dynamics_acceleration_bound_enabled": False,
                "dynamics_max_acceleration_px": 1.0,
                "dynamics_dt": 1.0,
                "position_bound_loss_weight": 0.0,
                "accelerate_num_processes": 2,
                "accelerate_preserve_global_batch_size": True,
                "gradient_accumulation_steps": 1,
                "max_train_steps": None,
                "output_dir": str(stage1_dir.resolve()),
                "stage2_output_dir": str(stage2_dir.resolve()),
            }
        )
        config.pop("dataset_kwargs", None)

        config_path = config_root / cell / f"seed_{seed}.json"
        write_json(config_path, config)

        smoke = deepcopy(config)
        smoke.update(
            {
                "num_epochs": 1,
                "max_train_steps": 2,
                "eval_im_metrics": False,
                "animation_horizon": 11,
                "train_animation_horizon": 11,
                "validation_horizon": 11,
                "output_dir": str(
                    (smoke_output_root / cell / f"seed_{seed}").resolve()
                ),
                "run_prefix": f"_smoke_{cell}_obj3d128_seed{seed}",
            }
        )
        smoke_path = config_root / "smoke" / cell / f"seed_{seed}.json"
        write_json(smoke_path, smoke)

        registry["runs"].append(
            {
                "cell": cell,
                "prior_type": prior_type,
                "seed": int(seed),
                "config": str(config_path.resolve()),
                "smoke_config": str(smoke_path.resolve()),
                "output_dir": str(stage1_dir.resolve()),
                "initialization": "scratch",
                "num_epochs": 150,
                "start_dyn_epoch": 15,
                "num_processes": 2,
                "requested_global_batch_size": int(config["batch_size"]),
            }
        )

    registry_path = config_root / "run_registry.json"
    write_json(registry_path, registry)
    print(registry_path.resolve())
    return registry_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path("/data2/users/lr4617/ddlp/configs/obj3d128.json"),
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path("configs/experiments/matrix_ab_obj3d128"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/matrix_a_g"),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/vol/bitbucket/lr4617/datasets/OBJ3D"),
    )
    parser.add_argument(
        "--smoke-output-root",
        type=Path,
        default=Path("/tmp/ddlp_obj3d_ab_smoke_lr4617"),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(
        base_config=args.base_config.expanduser().resolve(),
        config_root=args.config_root.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        dataset_root=args.dataset_root.expanduser().resolve(),
        smoke_output_root=args.smoke_output_root.expanduser().resolve(),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
