#!/usr/bin/env python3
"""Generate sparse multiple-shooting configs for Balls A and G-absolute."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import yaml


def _load(path):
    path = Path(path)
    with path.open() as handle:
        if path.suffix in {".yaml", ".yml"}:
            return yaml.safe_load(handle)
        return json.load(handle)


def _common_overrides(manifest, model_name, model_spec, spacing, seed):
    budget = manifest["training_budget"]
    return {
        "probabilistic_regime": "interleaved",
        "train_sequence_length": int(budget["train_sequence_length"]),
        "shooting_anchor_spacing": int(spacing),
        "shooting_anchor_posterior": "filtering",
        "shooting_sample_mode": "rsample",
        "shooting_anchor_tracking_seed": "predictive_prior_mean",
        "shooting_detach_tracking_seed": True,
        "shooting_bptt_mode": "within_segment",
        "shooting_loss_normalization": "per_frame",
        "shooting_anchor_kl_multiplier": 1.0,
        "shooting_state_fields": list(model_spec["shooting_state_fields"]),
        "latent_overshooting_enabled": False,
        "train_steps_per_epoch": int(budget["train_steps_per_epoch"]),
        "batch_size": int(budget["batch_size"]),
        "gradient_accumulation_steps": int(
            budget["gradient_accumulation_steps"]
        ),
        "effective_batch_size": int(budget["effective_batch_size"]),
        "seed": int(seed),
        "matrix_dataset": "balls",
        "experiment_cell": model_name,
        "validation_cond_steps": 10,
        "validation_horizon": 100,
    }


def _training_config(base, manifest, model_name, model_spec, spacing, seed):
    config = deepcopy(base)
    config.pop("training_stage", None)
    config.update(
        _common_overrides(
            manifest, model_name, model_spec, spacing, seed
        )
    )
    config.update(
        {
            "experiment_paradigm": "training",
            "num_epochs": int(model_spec["training_num_epochs"]),
            "max_train_steps": None,
        }
    )
    initialization = model_spec["training_initialization"]
    if initialization == "scratch":
        config.update(
            {
                "load_model": False,
                "pretrained_path": None,
                "checkpoint_load_mode": "resume",
            }
        )
    elif initialization == "deterministic_autoencoder":
        # The G base config already names the reviewed deterministic-AE
        # checkpoint and its architecture-migration settings.  Preserve it;
        # random G initialization is intentionally not generated.
        if not config.get("load_model") or not config.get("pretrained_path"):
            raise ValueError(
                "G deterministic-AE initialization requires load_model and "
                "pretrained_path in its base config"
            )
        config["checkpoint_load_mode"] = "weights_only"
    else:
        raise ValueError(f"Unknown training initialization {initialization!r}")
    return config


def _refinement_config(base, manifest, model_name, model_spec, spacing, seed):
    config = deepcopy(base)
    config.pop("training_stage", None)
    config.update(
        _common_overrides(
            manifest, model_name, model_spec, spacing, seed
        )
    )
    refinement = manifest["refinement_budget"]
    max_train_steps = model_spec.get(
        "refinement_max_train_steps", refinement.get("max_train_steps")
    )
    config.update(
        {
            "experiment_paradigm": "refinement",
            "load_model": True,
            "pretrained_path": str(model_spec["refinement_checkpoint"]),
            "checkpoint_load_mode": "weights_only",
            "reset_posterior_logvar_on_load": False,
            "ignore_incompatible_checkpoint_shapes": False,
            "dynamics_mode": "always",
            "start_dyn_epoch": 0,
            "warmup_epoch": 0,
            "posterior_stochastic_start_epoch": 0,
            "num_epochs": int(refinement["num_epochs"]),
            "max_train_steps": (
                None
                if max_train_steps is None
                else int(max_train_steps)
            ),
            "lr": float(model_spec["refinement_lr"]),
        }
    )
    return config


def _native_42_control_config(
    base, manifest, model_name, model_spec, seed
):
    config = _training_config(
        base, manifest, model_name, model_spec, spacing=1, seed=seed
    )
    for key in list(config):
        if key.startswith("shooting_"):
            config.pop(key)
    config.update(
        {
            "probabilistic_regime": "native",
            "experiment_paradigm": "native_42_control",
            # Native DDLP represents a 42-frame training window as a
            # 41-transition horizon.
            "timestep_horizon": 41,
        }
    )
    return config


def generate(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = _load(manifest_path)
    config_root = Path(manifest["config_root"])
    output_root = Path(manifest["output_root"])
    registry = {
        "manifest": str(manifest_path),
        "repository": str(Path(manifest["repository"])),
        "runs": [],
    }

    for model_name, model_spec in manifest["models"].items():
        base_path = Path(model_spec["base_config"])
        base = _load(base_path)
        refinement_checkpoint = Path(model_spec["refinement_checkpoint"])
        if not refinement_checkpoint.is_file():
            raise FileNotFoundError(refinement_checkpoint)
        if model_spec["training_initialization"] == "deterministic_autoencoder":
            ae_checkpoint = Path(base["pretrained_path"])
            if not ae_checkpoint.is_file():
                raise FileNotFoundError(ae_checkpoint)

        for paradigm in ("training", "refinement"):
            for spacing in manifest["anchor_spacings"]:
                for seed in manifest["seeds"]:
                    factory = (
                        _training_config
                        if paradigm == "training"
                        else _refinement_config
                    )
                    config = factory(
                        base,
                        manifest,
                        model_name,
                        model_spec,
                        spacing,
                        seed,
                    )
                    output_subdir = (
                        model_spec.get(
                            "refinement_output_subdir", paradigm
                        )
                        if paradigm == "refinement"
                        else paradigm
                    )
                    run_dir = (
                        output_root
                        / output_subdir
                        / model_name
                        / f"L{spacing}"
                        / f"seed_{seed}"
                    )
                    config.update(
                        {
                            "output_dir": str(run_dir),
                            "run_prefix": (
                                f"_sparse_ms_{paradigm}_{model_name}_"
                                f"L{spacing}_seed{seed}"
                            ),
                        }
                    )
                    config_path = (
                        config_root
                        / paradigm
                        / model_name
                        / f"L{spacing}"
                        / f"seed_{seed}.json"
                    )
                    config_path.parent.mkdir(parents=True, exist_ok=True)
                    with config_path.open("w") as handle:
                        json.dump(config, handle, indent=2)
                    registry["runs"].append(
                        {
                            "dataset": "balls",
                            "model": model_name,
                            "paradigm": paradigm,
                            "anchor_spacing": int(spacing),
                            "seed": int(seed),
                            "config": str(config_path),
                            "output_dir": str(run_dir),
                            "checkpoint": str(
                                run_dir
                                / "saves"
                                / "stage1_sparse_ms_best_lpips.pth"
                            ),
                            "initialization": (
                                model_spec["training_initialization"]
                                if paradigm == "training"
                                else "native_best_lpips_weights_only"
                            ),
                        }
                    )

        if bool(manifest.get("generate_native_42_controls", False)):
            for seed in manifest["seeds"]:
                config = _native_42_control_config(
                    base, manifest, model_name, model_spec, seed
                )
                run_dir = (
                    output_root
                    / "native_42_control"
                    / model_name
                    / f"seed_{seed}"
                )
                config.update(
                    {
                        "output_dir": str(run_dir),
                        "run_prefix": (
                            f"_native_42_control_{model_name}_seed{seed}"
                        ),
                    }
                )
                config_path = (
                    config_root
                    / "native_42_control"
                    / model_name
                    / f"seed_{seed}.json"
                )
                config_path.parent.mkdir(parents=True, exist_ok=True)
                with config_path.open("w") as handle:
                    json.dump(config, handle, indent=2)
                registry["runs"].append(
                    {
                        "dataset": "balls",
                        "model": model_name,
                        "paradigm": "native_42_control",
                        "anchor_spacing": None,
                        "seed": int(seed),
                        "config": str(config_path),
                        "output_dir": str(run_dir),
                        "checkpoint": str(
                            run_dir
                            / "saves"
                            / "stage1_native_best_lpips.pth"
                        ),
                        "initialization": model_spec[
                            "training_initialization"
                        ],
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
        default=Path(__file__).with_name("sparse_ms_balls_a_g_abs.yaml"),
    )
    args = parser.parse_args()
    generate(args.manifest)


if __name__ == "__main__":
    main()
