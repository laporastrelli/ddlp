#!/usr/bin/env python3
"""Generate the independent, two-GPU randomized-shooting-v2 2x2 matrix."""

import argparse
import json
import sys
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]
DEPLOY_REPOSITORY = Path("/vol/bitbucket/lr4617/ddlp_minimal_equivariant")
sys.path.insert(0, str(REPOSITORY))

from experiments.generate_randomized_ms_b_v2_factorial import _clean_base
from utils.interleaved_shooting import validate_interleaved_config


CONFIG_ROOT = (
    REPOSITORY
    / "configs/experiments/randomized_ms_b_v2_independent_2x2"
)
DEPLOY_CONFIG_ROOT = (
    DEPLOY_REPOSITORY
    / "configs/experiments/randomized_ms_b_v2_independent_2x2"
)
OUTPUT_ROOT = (
    DEPLOY_REPOSITORY / "outputs/randomized_ms_b_v2_independent_2x2"
)
DATASET_ROOT = DEPLOY_REPOSITORY / "data/BALLS_INTERACTION"
SOURCE_CONFIG = (
    DEPLOY_REPOSITORY
    / "configs/experiments/randomized_ms_balls_a_b_g_abs/B/seed_0.json"
)
FULL_FIELDS = ["position", "scale", "content", "background"]
POSITION_FIELDS = ["position"]
SPECS = (
    ("B-Full-Abrupt-v2", "full_state", "abrupt"),
    ("B-Pos-Abrupt", "position_only", "abrupt"),
    ("B-Full-Gentle", "full_state", "stratified_linear"),
    ("B-Pos-Gentle", "position_only", "stratified_linear"),
)


def _independent_config(run_name, latent_scope, activation):
    config = _clean_base()
    for key in (
        "stage2_output_dir",
        "require_rng_state_on_resume",
        "requested_global_batch_size",
        "effective_per_process_batch_size",
        "effective_global_batch_size",
    ):
        config.pop(key, None)
    output_dir = OUTPUT_ROOT / "balls" / run_name / "seed_0" / "stage1"
    config.update(
        {
            "root": str(DATASET_ROOT),
            "device": "cuda:0",
            "seed": 0,
            "probabilistic_regime": "interleaved",
            "load_model": False,
            "pretrained_path": None,
            "checkpoint_load_mode": "resume",
            "require_rng_state_on_resume": True,
            "num_epochs": 75,
            "batch_size": 32,
            "gradient_accumulation_steps": 1,
            "effective_batch_size": 32,
            "accelerate_preserve_global_batch_size": True,
            "accelerate_num_processes": 2,
            "start_dyn_epoch": 15,
            "train_sequence_length": 11,
            "experiment_cell": run_name,
            "experiment_paradigm": (
                "independent_from_epoch_0_randomized_ms_b_v2_2x2"
            ),
            "run_prefix": (
                f"_{run_name.lower().replace('-', '_')}_independent_seed0"
            ),
            "output_dir": str(output_dir),
            "source_config": str(SOURCE_CONFIG),
            "shooting_objective_version": 2,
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
            "shooting_detach_tracking_seed": True,
            "shooting_bptt_mode": "within_segment",
            "shooting_loss_normalization": "per_frame",
            "shooting_anchor_kl_multiplier": 1.0,
            "shooting_prior_frame_tracking_seed": "predictive_prior_mean",
            "shooting_reentry_anchor_tracking_seed": "predictive_prior_mean",
            "shooting_consecutive_anchor_tracking_seed": "previous_posterior",
            "shooting_reconstruction_normalization": "fixed_sequence_length",
            "shooting_apply_dynamic_discount": True,
            "shooting_anchor_kl_normalization": "discounted_anchor_mean",
            "shooting_position_bound_loss": True,
            "shooting_empty_schedule_matches_native": True,
            "shooting_activation_mode": activation,
            "shooting_activation_start_epoch": 15,
            "shooting_activation_full_epoch": 35,
        }
    )
    if latent_scope == "full_state":
        config.update(
            {
                "shooting_state_fields": list(FULL_FIELDS),
                "shooting_attribute_source": "prior",
                "shooting_attribute_kl_scope": "posterior_anchors",
            }
        )
    elif latent_scope == "position_only":
        config.update(
            {
                "shooting_state_fields": list(POSITION_FIELDS),
                "shooting_attribute_source": "posterior",
                "shooting_attribute_stop_gradient": (
                    "prior_frame_reconstruction_only"
                ),
                "shooting_attribute_kl_scope": "all_dynamic_frames",
                "shooting_attribute_history_source": "posterior",
                "shooting_attribute_position_conditioning": "hybrid",
            }
        )
    else:
        raise ValueError(f"unknown latent scope: {latent_scope}")
    validate_interleaved_config(config)
    return config, output_dir


def _write_json(path, value, *, check):
    serialized = json.dumps(value, indent=2) + "\n"
    if check:
        if not path.is_file() or path.read_text() != serialized:
            raise RuntimeError(f"Generated artifact is stale: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized)


def generate(*, check=False):
    registry = {
        "repository": str(DEPLOY_REPOSITORY),
        "experiment": "randomized_ms_b_v2_independent_2x2",
        "execution": {
            "jobs": 4,
            "gpus_per_job": 2,
            "parallel_jobs": 2,
            "waves": 2,
        },
        "factorial_axes": {
            "latent_scope": ["full_state", "position_only"],
            "activation": ["abrupt", "stratified_linear"],
        },
        "runs": [],
    }
    for run_name, latent_scope, activation in SPECS:
        config, output_dir = _independent_config(
            run_name, latent_scope, activation
        )
        local_config_path = CONFIG_ROOT / "balls" / run_name / "seed_0.json"
        deploy_config_path = (
            DEPLOY_CONFIG_ROOT / "balls" / run_name / "seed_0.json"
        )
        _write_json(local_config_path, config, check=check)
        registry["runs"].append(
            {
                "dataset": "balls",
                "cell": run_name,
                "seed": 0,
                "latent_scope": latent_scope,
                "activation": activation,
                "config": str(deploy_config_path),
                "stage1_dir": str(output_dir),
                "stage1_checkpoint": str(
                    output_dir / "saves/stage1_sparse_ms_best.pth"
                ),
            }
        )
    registry_path = CONFIG_ROOT / "run_registry.json"
    _write_json(registry_path, registry, check=check)
    return registry_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(generate(check=args.check))


if __name__ == "__main__":
    main()
