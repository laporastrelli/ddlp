#!/usr/bin/env python3
"""Generate Row-G v4 warm-start ablations with strided BALLS windows.

The generated configs differ from the existing Row-G warm-start ablations only
by using:

    dataset_kwargs = {
        "train_window_mode": "strided",
        "train_window_stride": 3,
    }

Variant names are suffixed with ``_strided_s3`` so these runs do not overwrite
the existing dense/random-window ablations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate_row_g_v4_warmstart_config import DEFAULT_SOURCE_RUN, generate


DEFAULT_CONFIG_ROOT = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/"
    "configs/experiments/matrix_a_g_row_g_v4_warmstart"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g"
)
DEFAULT_BASE_CONFIG = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/"
    "configs/experiments/matrix_a_g/balls/G/seed_0.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--checkpoint-alias",
        choices=["best", "best_lpips", "last"],
        default="best",
    )
    parser.add_argument("--train-window-stride", type=int, default=3)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--config-root", type=Path, default=DEFAULT_CONFIG_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    args = parser.parse_args()

    suffix = f"strided_s{args.train_window_stride}"
    variants = [
        {
            "variant_name": f"G_v4_warmstart_{suffix}",
        },
        {
            "variant_name": (
                f"G_v4_warmstart_s4d_velocity_smoother_{suffix}"
            ),
            "velocity_smoother_type": "s4d",
            "velocity_smoother_mode": "residual",
            "velocity_smoother_d_model": 64,
            "velocity_smoother_d_state": 64,
            "velocity_smoother_n_layers": 1,
            "velocity_smoother_dropout": 0.0,
            "velocity_smoother_residual_init": 0.0,
        },
        {
            "variant_name": f"G_v4_warmstart_bounded_residual_{suffix}",
            "collision_transition_mode": "bounded_residual",
            "collision_bounded_residual_use_eta": True,
            "collision_bounded_residual_eta_mode": "learned_global",
            "collision_bounded_residual_eta_min_px": 0.0,
            "collision_bounded_residual_eta_max_px": 5.0,
            "collision_bounded_residual_eta_init_px": 2.0,
        },
        {
            "variant_name": (
                f"G_v4_warmstart_bounded_residual_eta1_fixed_{suffix}"
            ),
            "collision_transition_mode": "bounded_residual",
            "collision_bounded_residual_use_eta": True,
            "collision_bounded_residual_eta_mode": "fixed_global",
            "collision_bounded_residual_eta_min_px": 0.0,
            "collision_bounded_residual_eta_max_px": 5.0,
            "collision_bounded_residual_eta_init_px": 2.0,
        },
    ]

    config_paths = []
    runs = []
    for variant in variants:
        config_path = generate(
            base_config=args.base_config.expanduser().resolve(),
            config_root=args.config_root.expanduser().resolve(),
            output_root=args.output_root.expanduser().resolve(),
            source_run=args.source_run.expanduser().resolve(),
            checkpoint_alias=args.checkpoint_alias,
            seed=args.seed,
            train_window_mode="strided",
            train_window_stride=args.train_window_stride,
            **variant,
        )
        config_paths.append(config_path)
        variant_name = variant["variant_name"]
        stage1_dir = (
            args.output_root.expanduser().resolve()
            / "balls"
            / variant_name
            / f"seed_{args.seed}"
            / "stage1"
        )
        runs.append(
            {
                "dataset": "balls",
                "cell": variant_name,
                "seed": int(args.seed),
                "config": str(config_path),
                "stage1_dir": str(stage1_dir),
                "stage1_checkpoint": str(
                    stage1_dir / "saves" / "stage1_native_best_lpips.pth"
                ),
            }
        )

    registry = {
        "description": (
            "Row-G v4 warm-start ablation matrix using strided BALLS "
            f"training windows with stride={args.train_window_stride}."
        ),
        "train_window_mode": "strided",
        "train_window_stride": int(args.train_window_stride),
        "base_config": str(args.base_config.expanduser().resolve()),
        "source_run": str(args.source_run.expanduser().resolve()),
        "checkpoint_alias": args.checkpoint_alias,
        "runs": runs,
    }
    registry_path = (
        args.config_root.expanduser().resolve()
        / f"run_registry_row_g_v4_{suffix}.json"
    )
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(registry_path)


if __name__ == "__main__":
    main()
