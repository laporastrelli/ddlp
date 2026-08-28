#!/usr/bin/env python3
"""Generate randomized training-time multiple-shooting Balls configs."""

import json
import sys
from copy import deepcopy
from pathlib import Path

REPOSITORY = Path("/data2/users/lr4617/ddlp_minimal_equivariant")
sys.path.insert(0, str(REPOSITORY))

from utils.interleaved_shooting import validate_interleaved_config


CONFIG_ROOT = REPOSITORY / "configs/experiments/randomized_ms_balls_a_b_g_abs"
OUTPUT_ROOT = REPOSITORY / "outputs/randomized_ms_balls_a_b_g_abs"
DATASET_ROOT = Path("/data2/users/lr4617/ddlp/data/BALLS_INTERACTION")

MODEL_SPECS = {
    "A": {
        "base_config": REPOSITORY
        / "outputs/gpucluster2/A_legacy_no_depth_no_transparency_matched copy"
        / "seed_0/stage1/hparams.json",
        "shooting_state_fields": [
            "position",
            "scale",
            "presence",
            "depth",
            "content",
            "background",
        ],
    },
    "B": {
        "base_config": REPOSITORY
        / "outputs/gpucluster2/B_native_delta_no_depth_no_transparency_full_history"
        / "seed_0/stage1/hparams.json",
        "shooting_state_fields": [
            "position",
            "scale",
            "content",
            "background",
        ],
    },
    "G_absolute_position": {
        "base_config": REPOSITORY
        / "outputs/matrix_a_g/balls"
        / "G_v4_warmstart_position_only_native_delta_prior"
        / "seed_0/stage1/hparams.json",
        "shooting_state_fields": ["position"],
    },
}


def _load_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _adapt_config(base, model_name, spec):
    config = deepcopy(base)
    config.pop("training_stage", None)
    for key in list(config):
        if key.startswith("shooting_"):
            config.pop(key)
    config.update(
        {
            "root": str(DATASET_ROOT),
            "device": "cuda:0",
            "probabilistic_regime": "interleaved",
            "experiment_paradigm": "training_random_prior_blocks",
            "experiment_cell": model_name,
            "matrix_dataset": "balls",
            "train_sequence_length": int(config["timestep_horizon"]) + 1,
            "shooting_schedule_mode": "random_prior_blocks",
            "shooting_block_lengths": [2, 3],
            "shooting_num_blocks": [1, 2],
            "shooting_num_blocks_prob": [0.5, 0.5],
            "shooting_min_posterior_gap": 1,
            "shooting_terminal_posterior": True,
            "shooting_schedule_scope": "batch",
            "shooting_schedule_seed": int(config.get("seed", 0)),
            "shooting_anchor_posterior": "filtering",
            "shooting_sample_mode": "rsample",
            "shooting_anchor_tracking_seed": "predictive_prior_mean",
            "shooting_detach_tracking_seed": True,
            "shooting_bptt_mode": "within_segment",
            "shooting_loss_normalization": "per_frame",
            "shooting_anchor_kl_multiplier": 1.0,
            "shooting_state_fields": list(spec["shooting_state_fields"]),
            "latent_overshooting_enabled": False,
            "batch_size": 32,
            "gradient_accumulation_steps": 1,
            "effective_batch_size": 32,
            "source_config": str(spec["base_config"]),
        }
    )
    config.pop("train_steps_per_epoch", None)
    config.pop("max_train_steps", None)
    run_dir = OUTPUT_ROOT / "balls" / model_name / "seed_0" / "stage1"
    config.update(
        {
            "output_dir": str(run_dir),
            "run_prefix": f"_randomized_ms_{model_name}_seed0",
        }
    )
    validate_interleaved_config(config)
    return config, run_dir


def generate():
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(DATASET_ROOT)
    registry = {
        "repository": str(REPOSITORY),
        "dataset": "balls",
        "schedule": {
            "mode": "random_prior_blocks",
            "block_lengths": [2, 3],
            "num_blocks": [1, 2],
            "num_blocks_prob": [0.5, 0.5],
        },
        "runs": [],
    }
    for model_name, spec in MODEL_SPECS.items():
        base_path = Path(spec["base_config"])
        if not base_path.is_file():
            raise FileNotFoundError(base_path)
        config, run_dir = _adapt_config(
            _load_json(base_path), model_name, spec
        )
        if config.get("load_model"):
            pretrained_path = Path(config["pretrained_path"])
            if not pretrained_path.is_file():
                raise FileNotFoundError(pretrained_path)
        config_path = CONFIG_ROOT / model_name / "seed_0.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("w") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
        registry["runs"].append(
            {
                "model": model_name,
                "seed": 0,
                "config": str(config_path),
                "output_dir": str(run_dir),
                "source_config": str(base_path),
            }
        )
    registry_path = CONFIG_ROOT / "run_registry.json"
    with registry_path.open("w") as handle:
        json.dump(registry, handle, indent=2)
        handle.write("\n")
    print(registry_path)
    return registry_path


if __name__ == "__main__":
    generate()
