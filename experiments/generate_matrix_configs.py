#!/usr/bin/env python3
"""Generate resolved DDLP A-G experiment configurations."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import yaml


CELL_PROFILES = {
    "A": {
        "prior": "legacy",
        "attribute_prior_type": "static_broadcast",
        "representation": "native",
    },
    "B": {
        "prior": "relative",
        "attribute_prior_type": "all_native",
        "representation": "native",
    },
    "C": {
        "prior": "legacy",
        "attribute_prior_type": "static_broadcast",
        "representation": "dynamic_content_background",
    },
    "D": {
        "prior": "relative",
        "attribute_prior_type": "content_background",
        "representation": "dynamic_content_background",
    },
    "E": {
        "prior": "absolute_position",
        "attribute_prior_type": "static_broadcast",
        "representation": "static_content_background",
    },
    "F": {
        "prior": "relative",
        "attribute_prior_type": "static_broadcast",
        "representation": "static_content_background",
    },
    "G": {
        "prior": "relative",
        "attribute_prior_type": "static_broadcast",
        "representation": "matched_static_content_background",
    },
}


def _load(path):
    path = Path(path)
    with path.open() as handle:
        if path.suffix in {".yaml", ".yml"}:
            return yaml.safe_load(handle)
        return json.load(handle)


def _representation_overrides(name):
    if name == "native":
        return {
            "content_mode": "framewise_debug",
            "background_mode": "framewise_debug",
            "scale_mode": "framewise_debug",
        }
    if name == "dynamic_content_background":
        return {
            "use_depth": False,
            "use_transparency": False,
            "use_scale": False,
            "content_mode": "framewise_debug",
            "background_mode": "framewise_debug",
            "scale_mode": "fixed",
        }
    return {
        "use_depth": False,
        "use_transparency": False,
        "use_scale": True,
        "content_mode": "burnin_mean",
        "background_mode": "burnin_mean",
        "scale_mode": "burnin_mean",
        "use_sequence_shared_bg": False,
    }


def generate(manifest_path):
    manifest = _load(manifest_path)
    config_root = Path(manifest["config_root"])
    output_root = Path(manifest["output_root"])
    defaults = manifest.get("defaults", {})
    registry = {"manifest": str(Path(manifest_path).resolve()), "runs": []}

    for dataset_name, dataset_spec in manifest["datasets"].items():
        base = _load(dataset_spec["base_config"])
        for cell in manifest["cells"]:
            profile = CELL_PROFILES[cell]
            for seed in manifest["seeds"]:
                config = deepcopy(base)
                slots = (
                    dataset_spec["matched_slots"]
                    if cell == "G"
                    else dataset_spec["overcomplete_slots"]
                )
                prior = (
                    dataset_spec["relative_prior"]
                    if profile["prior"] == "relative"
                    else profile["prior"]
                )
                stage1_dir = output_root / dataset_name / cell / f"seed_{seed}" / "stage1"
                stage2_dir = output_root / dataset_name / cell / f"seed_{seed}" / "stage2"
                config.update(defaults)
                config.update(
                    {
                        "ds": dataset_name,
                        "seed": int(seed),
                        "experiment_cell": cell,
                        "training_stage": "native_ddlp",
                        "n_kp_enc": int(slots),
                        "topk": int(slots),
                        "position_prior_type": prior,
                        "dynamics_prior_type": prior,
                        "resolved_position_prior_type": prior,
                        "attribute_prior_type": profile[
                            "attribute_prior_type"
                        ],
                        "dynamics_acceleration_bound_enabled": bool(
                            defaults.get(
                                "dynamics_acceleration_bound_enabled",
                                False,
                            )
                        ),
                        "dataset_kwargs": dataset_spec.get(
                            "dataset_kwargs", {}
                        ),
                        "stage2_rollout_horizons": dataset_spec[
                            "stage2_rollout_horizons"
                        ],
                        "output_dir": str(stage1_dir),
                        "stage2_output_dir": str(stage2_dir),
                        "run_prefix": f"_matrix_{cell}_seed{seed}",
                    }
                )
                config.update(
                    _representation_overrides(profile["representation"])
                )
                if dataset_name != "balls":
                    config["dynamics_environment_enabled"] = False
                config_path = (
                    config_root
                    / dataset_name
                    / cell
                    / f"seed_{seed}.json"
                )
                config_path.parent.mkdir(parents=True, exist_ok=True)
                with config_path.open("w") as handle:
                    json.dump(config, handle, indent=2)
                registry["runs"].append(
                    {
                        "dataset": dataset_name,
                        "cell": cell,
                        "seed": int(seed),
                        "config": str(config_path),
                        "stage1_dir": str(stage1_dir),
                        "stage1_checkpoint": str(
                            stage1_dir / "saves" / "stage1_native_best.pth"
                        ),
                        "stage2_dir": str(stage2_dir),
                        "stage2_checkpoint": str(
                            stage2_dir / "saves" / "stage2_rollout_best.pth"
                        ),
                    }
                )
    config_root.mkdir(parents=True, exist_ok=True)
    registry_path = config_root / "run_registry.json"
    with registry_path.open("w") as handle:
        json.dump(registry, handle, indent=2)
    print(registry_path)
    return registry_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("matrix_a_g.yaml"),
    )
    args = parser.parse_args()
    generate(args.manifest)


if __name__ == "__main__":
    main()
