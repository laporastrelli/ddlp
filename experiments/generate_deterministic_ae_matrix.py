#!/usr/bin/env python3
"""Generate deterministic K=3 balls autoencoder ablation configs."""

import argparse
import json
from copy import deepcopy
from pathlib import Path


VARIANTS = {
    "ae_k3_no_rgb_bg_burnin_scale": {
        "learn_fixed_RGB_background": False,
        "use_scale": True,
        "scale_mode": "burnin_mean",
    },
    "ae_k3_rgb_bg_burnin_scale": {
        "learn_fixed_RGB_background": True,
        "use_scale": True,
        "scale_mode": "burnin_mean",
    },
    "ae_k3_no_rgb_bg_proposal_moment_scale": {
        "learn_fixed_RGB_background": False,
        "use_scale": True,
        "scale_mode": "proposal_moment",
        "scale_moment_detach": False,
        "scale_moment_factor": None,
        "scale_moment_eps": 1e-6,
    },
    "ae_k3_rgb_bg_proposal_moment_scale": {
        "learn_fixed_RGB_background": True,
        "use_scale": True,
        "scale_mode": "proposal_moment",
        "scale_moment_detach": False,
        "scale_moment_factor": None,
        "scale_moment_eps": 1e-6,
    },
    "ae_k3_no_rgb_bg_no_scale": {
        "learn_fixed_RGB_background": False,
        "use_scale": False,
        "scale_mode": "fixed",
    },
    "ae_k3_rgb_bg_no_scale": {
        "learn_fixed_RGB_background": True,
        "use_scale": False,
        "scale_mode": "fixed",
    },
}


COMMON_OVERRIDES = {
    "ds": "balls",
    "n_kp_enc": 3,
    "topk": 3,
    "deterministic_model": True,
    "dynamics_mode": "none",
    "training_stage": "native_ddlp",
    "start_dyn_epoch": 0,
    "warmup_epoch": 0,
    "proposal_type": "full_image_heatmap",
    "proposal_selection_method": "variance_nms",
    "n_proposal_candidates": 12,
    "use_recentering": True,
    "recenter_update_position": False,
    "recenter_weight_mode": "alpha",
    "offset_warmup_epochs": 10,
    "offset_warmup_ramp_epochs": 5,
    "offset_warmup_force_framewise": True,
    "use_depth": False,
    "use_transparency": False,
    "use_fixed_background": True,
    "learn_fixed_background": False,
    "composition_mode": "premult_alpha",
    "load_model": False,
    "pretrained_path": None,
    "checkpoint_load_mode": "resume",
}


def _load_json(path):
    return json.loads(Path(path).read_text())


def generate(
    *,
    base_config,
    config_root,
    output_root,
    variants,
    seeds,
):
    base_config = Path(base_config).expanduser().resolve()
    config_root = Path(config_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    base = _load_json(base_config)
    registry = {
        "description": "Deterministic K=3 balls autoencoder ablation matrix.",
        "base_config": str(base_config),
        "runs": [],
    }

    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(
                f"Unknown variant {variant!r}. "
                f"Expected one of {sorted(VARIANTS)}"
            )
        for seed in seeds:
            stage1_dir = output_root / "balls" / variant / f"seed_{seed}"
            config = deepcopy(base)
            config.update(COMMON_OVERRIDES)
            config.update(VARIANTS[variant])
            config.update(
                {
                    "seed": int(seed),
                    "deterministic_ae_variant": variant,
                    "output_dir": str(stage1_dir),
                    "run_prefix": f"_deterministic_{variant}_seed{seed}",
                }
            )

            config_path = config_root / "balls" / variant / f"seed_{seed}.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2) + "\n")

            registry["runs"].append(
                {
                    "dataset": "balls",
                    "variant": variant,
                    "seed": int(seed),
                    "config": str(config_path),
                    "stage1_dir": str(stage1_dir),
                    "stage1_checkpoint": str(
                        stage1_dir / "saves" / "stage1_native_best_lpips.pth"
                    ),
                }
            )

    config_root.mkdir(parents=True, exist_ok=True)
    registry_path = config_root / "run_registry.json"
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(registry_path)
    return registry_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/configs/balls.json"
        ),
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "configs/experiments/matrix_a_g_deterministic"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "outputs/matrix_a_g_deterministic"
        ),
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANTS),
        choices=list(VARIANTS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()

    generate(
        base_config=args.base_config,
        config_root=args.config_root,
        output_root=args.output_root,
        variants=args.variants,
        seeds=args.seeds,
    )


if __name__ == "__main__":
    main()
