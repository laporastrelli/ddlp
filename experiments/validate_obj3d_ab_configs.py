#!/usr/bin/env python3
"""Validate the matched OBJ3D128 Cell-A/Cell-B experiment contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


A_CELL = "A_legacy_no_depth_no_transparency_matched"
B_CELL = "B_native_delta_no_depth_no_transparency_full_history"
ALLOWED_DIFFERENCES = {
    "experiment_cell",
    "run_prefix",
    "output_dir",
    "stage2_output_dir",
    "position_prior_type",
    "dynamics_prior_type",
    "resolved_position_prior_type",
}
EXPECTED_COMMON = {
    "ds": "obj3d128",
    "image_size": 128,
    "batch_size": 4,
    "num_epochs": 150,
    "start_dyn_epoch": 15,
    "recon_loss_type": "vgg",
    "beta_kl": 100.0,
    "beta_dyn": 100.0,
    "patch_size": 16,
    "n_kp_enc": 12,
    "n_kp_prior": 16,
    "learned_feature_dim": 8,
    "enc_channels": [32, 64, 128, 256],
    "timestep_horizon": 10,
    "cond_steps": 10,
    "animation_horizon": 100,
    "load_model": False,
    "pretrained_path": None,
    "max_train_steps": None,
    "attribute_prior_type": "all_native",
    "attribute_dynamics_history_length": 10,
    "use_depth": False,
    "use_transparency": False,
    "use_scale": True,
    "position_bound_loss_weight": 0.0,
    "accelerate_num_processes": 2,
    "accelerate_preserve_global_batch_size": True,
    "gradient_accumulation_steps": 1,
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def validate(config_root: Path, require_dataset: bool) -> None:
    paths = {
        A_CELL: config_root / A_CELL / "seed_0.json",
        B_CELL: config_root / B_CELL / "seed_0.json",
    }
    configs = {cell: load(path) for cell, path in paths.items()}
    a = configs[A_CELL]
    b = configs[B_CELL]

    for cell, config in configs.items():
        for key, expected in EXPECTED_COMMON.items():
            actual = config.get(key)
            if actual != expected:
                raise AssertionError(
                    f"{cell}: {key}={actual!r}, expected {expected!r}"
                )
        if "dataset_kwargs" in config:
            raise AssertionError(f"{cell}: dataset_kwargs must not be present")
        if config.get("experiment_cell") != cell:
            raise AssertionError(f"{cell}: experiment_cell mismatch")
        if require_dataset:
            root = Path(config["root"])
            for split in ("train", "val", "test"):
                if not (root / split).is_dir():
                    raise AssertionError(f"missing OBJ3D split: {root / split}")

    expected_priors = {
        A_CELL: "legacy",
        B_CELL: "position_only_native_delta",
    }
    for cell, prior in expected_priors.items():
        config = configs[cell]
        for key in (
            "position_prior_type",
            "dynamics_prior_type",
            "resolved_position_prior_type",
        ):
            if config.get(key) != prior:
                raise AssertionError(
                    f"{cell}: {key}={config.get(key)!r}, expected {prior!r}"
                )

    differing = {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
    unexpected = differing - ALLOWED_DIFFERENCES
    if unexpected:
        raise AssertionError(f"unexpected A/B config differences: {sorted(unexpected)}")
    missing = ALLOWED_DIFFERENCES - differing
    if missing:
        raise AssertionError(f"expected A/B differences are absent: {sorted(missing)}")

    print("OBJ3D A/B production config contract: OK")
    print(f"A: {paths[A_CELL].resolve()}")
    print(f"B: {paths[B_CELL].resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path("configs/experiments/matrix_ab_obj3d128"),
    )
    parser.add_argument("--require-dataset", action="store_true")
    args = parser.parse_args()
    validate(args.config_root.expanduser().resolve(), args.require_dataset)


if __name__ == "__main__":
    main()
