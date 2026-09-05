#!/usr/bin/env python3
"""Materialize safe resume or smoke configs for the Bluejay launcher."""

import argparse
import json
from pathlib import Path


def prepare_config(config_path, *, mode, destination, smoke_output_dir=None):
    config_path = Path(config_path).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    config = json.loads(config_path.read_text())
    if config.get("experiment_paradigm") != (
        "independent_from_epoch_0_randomized_ms_b_v2_2x2"
    ):
        raise ValueError(f"not an independent randomized-shooting config: {config_path}")

    if mode == "resume":
        checkpoint = (
            Path(config["output_dir"])
            / "saves/stage1_sparse_ms_last.pth"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        config.update(
            {
                "load_model": True,
                "pretrained_path": str(checkpoint),
                "checkpoint_load_mode": "resume",
                "require_rng_state_on_resume": True,
            }
        )
    elif mode == "smoke":
        if smoke_output_dir is None:
            raise ValueError("smoke mode requires smoke_output_dir")
        activation = str(config["shooting_activation_mode"])
        config.update(
            {
                "load_model": False,
                "pretrained_path": None,
                "num_epochs": 2,
                "max_train_steps": 2,
                "start_dyn_epoch": 0,
                # Force both gentle cells active during the two-step smoke;
                # their tracked full configs retain stratified activation.
                "smoke_source_activation_mode": activation,
                "shooting_activation_mode": "abrupt",
                "shooting_activation_start_epoch": 0,
                "shooting_activation_full_epoch": 20,
                "eval_im_metrics": False,
                "eval_epoch_freq": 99,
                "output_dir": str(
                    Path(smoke_output_dir).expanduser().resolve()
                ),
            }
        )
    else:
        raise ValueError(f"unknown preparation mode: {mode}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config, indent=2) + "\n")
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("resume", "smoke"), required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--smoke-output-dir")
    args = parser.parse_args()
    print(
        prepare_config(
            args.config,
            mode=args.mode,
            destination=args.destination,
            smoke_output_dir=args.smoke_output_dir,
        )
    )


if __name__ == "__main__":
    main()
