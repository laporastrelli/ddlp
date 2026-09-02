#!/usr/bin/env python3
"""Generate 20-epoch randomized multiple-shooting B/G refinements."""

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path


REPOSITORY = Path("/data2/users/lr4617/ddlp_minimal_equivariant")
sys.path.insert(0, str(REPOSITORY))

from utils.interleaved_shooting import validate_interleaved_config


CONFIG_ROOT = (
    REPOSITORY
    / "configs/experiments/randomized_ms_balls_b_g_abs_refinement_20epochs"
)
OUTPUT_ROOT = (
    REPOSITORY
    / "outputs/randomized_ms_balls_a_b_g_abs/refinement_20epochs"
)
DATASET_ROOT = Path("/data2/users/lr4617/ddlp/data/BALLS_INTERACTION")

MODEL_SPECS = {
    "B": {
        "source_config": REPOSITORY
        / "outputs/gpucluster2"
        / "B_native_delta_no_depth_no_transparency_full_history"
        / "seed_0/stage1/hparams.json",
        "source_checkpoint": REPOSITORY
        / "outputs/gpucluster2"
        / "B_native_delta_no_depth_no_transparency_full_history"
        / "seed_0/stage1/saves/stage1_native_best_lpips.pth",
        "shooting_state_fields": [
            "position",
            "scale",
            "content",
            "background",
        ],
    },
    "G_absolute_position": {
        "source_config": REPOSITORY
        / "outputs/matrix_a_g/balls"
        / "G_v4_warmstart_position_only_native_delta_prior"
        / "seed_0/stage1/hparams.json",
        "source_checkpoint": REPOSITORY
        / "outputs/matrix_a_g/balls"
        / "G_v4_warmstart_position_only_native_delta_prior"
        / "seed_0/stage1/saves/stage1_native_best_lpips.pth",
        "shooting_state_fields": ["position"],
    },
}


def _load_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _adapt_refinement_config(base, model_name, spec):
    config = deepcopy(base)
    config.pop("training_stage", None)
    for key in list(config):
        if key.startswith("shooting_"):
            config.pop(key)

    source_checkpoint = Path(spec["source_checkpoint"])
    source_config = Path(spec["source_config"])
    output_dir = (
        OUTPUT_ROOT
        / model_name
        / "K1_2_L2_3"
        / "schedule_seed_0"
    )
    config.update(
        {
            "root": str(DATASET_ROOT),
            "device": "cuda:0",
            "load_model": True,
            "pretrained_path": str(source_checkpoint),
            "checkpoint_load_mode": "weights_only",
            "reset_posterior_logvar_on_load": False,
            "ignore_incompatible_checkpoint_shapes": False,
            "num_epochs": 20,
            "lr": 2.0e-5,
            "batch_size": 32,
            "gradient_accumulation_steps": 1,
            "effective_batch_size": 32,
            "train_steps_per_epoch": 14_062,
            "max_train_steps": None,
            "dynamics_mode": "always",
            "start_dyn_epoch": 0,
            "warmup_epoch": 0,
            "posterior_stochastic_start_epoch": 0,
            "beta_dyn_ramp_epochs": 0,
            "noisy_warmup_enabled": False,
            "probabilistic_regime": "interleaved",
            "train_sequence_length": 11,
            "shooting_schedule_mode": "random_prior_blocks",
            "shooting_block_lengths": [2, 3],
            "shooting_num_blocks": [1, 2],
            "shooting_num_blocks_prob": [0.5, 0.5],
            "shooting_min_posterior_gap": 1,
            "shooting_terminal_posterior": True,
            "shooting_schedule_scope": "batch",
            "shooting_schedule_seed": 0,
            "shooting_anchor_posterior": "filtering",
            "shooting_sample_mode": "rsample",
            "shooting_anchor_tracking_seed": "predictive_prior_mean",
            "shooting_detach_tracking_seed": True,
            "shooting_bptt_mode": "within_segment",
            "shooting_loss_normalization": "per_frame",
            "shooting_anchor_kl_multiplier": 1.0,
            "shooting_state_fields": list(spec["shooting_state_fields"]),
            "latent_overshooting_enabled": False,
            "validation_cond_steps": 10,
            "validation_horizon": 100,
            "eval_epoch_freq": 1,
            "eval_im_metrics": True,
            "experiment_paradigm": "randomized_refinement",
            "experiment_cell": model_name,
            "matrix_dataset": "balls",
            "source_config": str(source_config),
            "source_checkpoint_sha256": _sha256(source_checkpoint),
            "output_dir": str(output_dir),
            "run_prefix": (
                f"_randomized_ms_refinement_{model_name}_"
                "K1_2_L2_3_schedule_seed0"
            ),
            "seed": 0,
        }
    )
    validate_interleaved_config(config)
    return config, output_dir


def generate():
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(DATASET_ROOT)
    registry = {
        "repository": str(REPOSITORY),
        "dataset": "balls",
        "paradigm": "randomized_refinement",
        "num_epochs": 20,
        "schedule": {
            "mode": "random_prior_blocks",
            "block_lengths": [2, 3],
            "num_blocks": [1, 2],
            "num_blocks_prob": [0.5, 0.5],
        },
        "runs": [],
    }
    for model_name, spec in MODEL_SPECS.items():
        source_config = Path(spec["source_config"])
        source_checkpoint = Path(spec["source_checkpoint"])
        if not source_config.is_file():
            raise FileNotFoundError(source_config)
        if not source_checkpoint.is_file():
            raise FileNotFoundError(source_checkpoint)
        config, output_dir = _adapt_refinement_config(
            _load_json(source_config), model_name, spec
        )
        config_path = CONFIG_ROOT / model_name / "schedule_seed_0.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("w") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
        registry["runs"].append(
            {
                "model": model_name,
                "seed": 0,
                "shooting_schedule_seed": 0,
                "config": str(config_path),
                "source_config": str(source_config),
                "source_checkpoint": str(source_checkpoint),
                "source_checkpoint_sha256": config[
                    "source_checkpoint_sha256"
                ],
                "output_dir": str(output_dir),
            }
        )

    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    registry_path = CONFIG_ROOT / "run_registry.json"
    with registry_path.open("w") as handle:
        json.dump(registry, handle, indent=2)
        handle.write("\n")
    print(registry_path)
    return registry_path


if __name__ == "__main__":
    generate()
