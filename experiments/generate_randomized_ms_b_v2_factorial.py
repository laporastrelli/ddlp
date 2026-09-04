#!/usr/bin/env python3
"""Generate the corrected randomized-shooting B factorial experiment."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from utils.interleaved_shooting import validate_interleaved_config


CONFIG_ROOT = (
    REPOSITORY / "configs/experiments/randomized_ms_b_v2_factorial"
)
OUTPUT_ROOT = REPOSITORY / "outputs/randomized_ms_b_v2_factorial"
BASE_CONFIG = (
    REPOSITORY
    / "configs/experiments/randomized_ms_balls_a_b_g_abs/B/seed_0.json"
)
SEEDS = (0, 1, 2)
FULL_FIELDS = ["position", "scale", "content", "background"]
POSITION_FIELDS = ["position"]


def _load_json(path):
    return json.loads(Path(path).read_text())


def _clean_base():
    config = deepcopy(_load_json(BASE_CONFIG))
    for key in list(config):
        if key.startswith("shooting_"):
            config.pop(key)
    for key in (
        "training_stage",
        "train_sequence_length",
        "source_config",
        "experiment_paradigm",
        "accelerate_num_processes",
        "require_rng_state_on_resume",
    ):
        config.pop(key, None)
    config.update(
        {
            "device": "cuda:0",
            "num_epochs": 75,
            "batch_size": 32,
            "gradient_accumulation_steps": 1,
            "effective_batch_size": 32,
            "start_dyn_epoch": 15,
            "timestep_horizon": 10,
            "cond_steps": 10,
            "num_static_frames": 4,
            "beta_rec": 1.0,
            "beta_dyn_rec": 1.0,
            "beta_kl": 0.1,
            "beta_dyn": 0.1,
            "position_bound_loss_weight": 0.01,
            "validation_horizon": 100,
            "validation_cond_steps": 10,
            "eval_im_metrics": True,
            "eval_epoch_freq": 1,
            "latent_overshooting_enabled": False,
            "source_config": str(BASE_CONFIG),
        }
    )
    return config


def _trunk_config(seed):
    config = _clean_base()
    output_dir = OUTPUT_ROOT / "trunks" / "B-TF" / f"seed_{seed}" / "stage1"
    config.update(
        {
            "seed": int(seed),
            "probabilistic_regime": "native",
            "load_model": False,
            "pretrained_path": None,
            "checkpoint_load_mode": "resume",
            "num_epochs": 15,
            "experiment_cell": "B-TF-trunk",
            "experiment_paradigm": "matched_native_trunk_through_epoch_14",
            "run_prefix": f"_b_tf_trunk_seed{seed}",
            "output_dir": str(output_dir),
        }
    )
    validate_interleaved_config(config)
    return config, output_dir


def _v2_common(config, *, seed, run_name, trunk_checkpoint, activation):
    output_dir = OUTPUT_ROOT / "balls" / run_name / f"seed_{seed}" / "stage1"
    config.update(
        {
            "seed": int(seed),
            "probabilistic_regime": "interleaved",
            "load_model": True,
            "pretrained_path": str(trunk_checkpoint),
            "checkpoint_load_mode": "resume",
            "require_rng_state_on_resume": True,
            "num_epochs": 75,
            "train_sequence_length": 11,
            "experiment_cell": run_name,
            "experiment_paradigm": "randomized_ms_b_v2_factorial",
            "run_prefix": f"_{run_name.lower().replace('-', '_')}_seed{seed}",
            "output_dir": str(output_dir),
            "shooting_objective_version": 2,
            "shooting_schedule_mode": "random_prior_blocks",
            "shooting_block_lengths": [2, 3],
            "shooting_num_blocks": [1, 2],
            "shooting_num_blocks_prob": [0.5, 0.5],
            "shooting_min_posterior_gap": 1,
            "shooting_terminal_posterior": True,
            "shooting_schedule_scope": "batch",
            "shooting_schedule_seed": int(seed),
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
    return output_dir


def _full_config(seed, run_name, trunk_checkpoint, activation):
    config = _clean_base()
    output_dir = _v2_common(
        config,
        seed=seed,
        run_name=run_name,
        trunk_checkpoint=trunk_checkpoint,
        activation=activation,
    )
    config.update(
        {
            "shooting_state_fields": list(FULL_FIELDS),
            "shooting_attribute_source": "prior",
            "shooting_attribute_kl_scope": "posterior_anchors",
        }
    )
    validate_interleaved_config(config)
    return config, output_dir


def _position_config(seed, run_name, trunk_checkpoint, activation):
    config = _clean_base()
    output_dir = _v2_common(
        config,
        seed=seed,
        run_name=run_name,
        trunk_checkpoint=trunk_checkpoint,
        activation=activation,
    )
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
    validate_interleaved_config(config)
    return config, output_dir


def _run_entry(config_path, output_dir, *, cell, seed):
    return {
        "dataset": "balls",
        "cell": cell,
        "seed": int(seed),
        "config": str(config_path),
        "stage1_dir": str(output_dir),
        "stage1_checkpoint": str(
            output_dir / "saves/stage1_sparse_ms_best.pth"
        ),
        "stage2_dir": str(output_dir.parent / "stage2"),
        "stage2_checkpoint": str(
            output_dir.parent / "stage2/saves/stage2_rollout_best.pth"
        ),
    }


def _write_json(path, value, *, check):
    serialized = json.dumps(value, indent=2) + "\n"
    if check:
        if not path.is_file() or path.read_text() != serialized:
            raise RuntimeError(f"Generated artifact is stale: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized)


def generate(*, check=False):
    trunk_registry = {
        "repository": str(REPOSITORY),
        "experiment": "randomized_ms_b_v2_native_trunks",
        "runs": [],
    }
    matrix_registry = {
        "repository": str(REPOSITORY),
        "experiment": "randomized_ms_b_v2_factorial",
        "factorial_axes": {
            "latent_scope": ["full_state", "position_only"],
            "activation": ["abrupt", "stratified_linear"],
        },
        "historical_control": (
            "outputs/randomized_ms_balls_a_b_g_abs/balls/B/seed_0/stage1"
        ),
        "runs": [],
    }
    trunk_checkpoints = {}
    for seed in SEEDS:
        config, output_dir = _trunk_config(seed)
        config_path = CONFIG_ROOT / "trunks" / f"seed_{seed}.json"
        _write_json(config_path, config, check=check)
        checkpoint = output_dir / "saves/stage1_native_last.pth"
        trunk_checkpoints[seed] = checkpoint
        trunk_registry["runs"].append(
            {
                "dataset": "balls",
                "cell": "B-TF-trunk",
                "seed": seed,
                "config": str(config_path),
                "stage1_dir": str(output_dir),
                "stage1_checkpoint": str(checkpoint),
                "stage2_dir": str(output_dir.parent / "stage2"),
                "stage2_checkpoint": str(
                    output_dir.parent / "stage2/saves/stage2_rollout_best.pth"
                ),
            }
        )

    specs = {
        0: (
            ("B-TF", "full", "none"),
            ("B-Full-Abrupt-v2", "full", "abrupt"),
            ("B-Pos-Abrupt", "position", "abrupt"),
            ("B-Full-Gentle", "full", "stratified_linear"),
            ("B-Pos-Gentle", "position", "stratified_linear"),
        ),
        1: (
            ("B-TF", "full", "none"),
            ("B-Full-Gentle", "full", "stratified_linear"),
            ("B-Pos-Gentle", "position", "stratified_linear"),
        ),
        2: (
            ("B-TF", "full", "none"),
            ("B-Full-Gentle", "full", "stratified_linear"),
            ("B-Pos-Gentle", "position", "stratified_linear"),
        ),
    }
    for seed, seed_specs in specs.items():
        for run_name, scope, activation in seed_specs:
            factory = _full_config if scope == "full" else _position_config
            config, output_dir = factory(
                seed, run_name, trunk_checkpoints[seed], activation
            )
            config_path = (
                CONFIG_ROOT / "balls" / run_name / f"seed_{seed}.json"
            )
            _write_json(config_path, config, check=check)
            matrix_registry["runs"].append(
                _run_entry(
                    config_path,
                    output_dir,
                    cell=run_name,
                    seed=seed,
                )
            )

    _write_json(
        CONFIG_ROOT / "trunk_registry.json", trunk_registry, check=check
    )
    _write_json(
        CONFIG_ROOT / "run_registry.json", matrix_registry, check=check
    )
    return CONFIG_ROOT / "run_registry.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(generate(check=args.check))


if __name__ == "__main__":
    main()
