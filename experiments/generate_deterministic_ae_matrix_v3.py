#!/usr/bin/env python3
"""Generate deterministic K=3 balls AE ablation configs, revision v3.

Revision v3 is a compact six-run matrix.  Every condition uses the same
tracking-ramp warmup recipe, so the only intended differences are background
modelling and scale/proposal modelling.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path


TRACKING_RAMP_WARMUP = {
    "sequence_encoder_mode": "tracking",
    "offset_warmup_epochs": 10,
    "offset_warmup_ramp_epochs": 5,
    "offset_warmup_force_framewise": True,
    "offset_warmup_force_framewise_during_ramp": False,
    "offset_std": 0.2,
}

RGB_BACKGROUND = {
    "use_fixed_background": True,
    "learn_fixed_background": False,
    "learn_fixed_RGB_background": True,
}

NO_RGB_BACKGROUND = {
    "use_fixed_background": True,
    "learn_fixed_background": True,
    "learn_fixed_RGB_background": False,
}

FULL_IMAGE_HEATMAP_PROPOSAL = {
    "proposal_type": "full_image_heatmap",
    "proposal_selection_method": "variance_nms",
    "n_proposal_candidates": 12,
}

PATCH_PROPOSAL = {
    "proposal_type": "patch",
    "proposal_selection_method": None,
    "n_proposal_candidates": None,
}

NO_SCALE = {
    "use_scale": False,
    "scale_mode": "fixed",
}

BOUNDED_SCALE = {
    "scale_min": 0.15,
    "scale_max": 0.35,
}

PATCH_BURNIN_SCALE = {
    **PATCH_PROPOSAL,
    "use_scale": True,
    "scale_mode": "burnin_mean",
    **BOUNDED_SCALE,
}

PROPOSAL_LOCAL_HEAD_SCALE = {
    **FULL_IMAGE_HEATMAP_PROPOSAL,
    "use_scale": True,
    "scale_mode": "proposal_local_head",
    "proposal_scale_head_init": 0.25,
    **BOUNDED_SCALE,
}


VARIANTS = {
    "ae_k3_rgb_bg_no_scale_tracking_ramp_warmup": {
        **RGB_BACKGROUND,
        **FULL_IMAGE_HEATMAP_PROPOSAL,
        **NO_SCALE,
        **TRACKING_RAMP_WARMUP,
    },
    "ae_k3_no_rgb_bg_no_scale_tracking_ramp_warmup": {
        **NO_RGB_BACKGROUND,
        **FULL_IMAGE_HEATMAP_PROPOSAL,
        **NO_SCALE,
        **TRACKING_RAMP_WARMUP,
    },
    "ae_k3_rgb_bg_patch_burnin_scale_tracking_ramp_warmup": {
        **RGB_BACKGROUND,
        **PATCH_BURNIN_SCALE,
        **TRACKING_RAMP_WARMUP,
    },
    "ae_k3_no_rgb_bg_patch_burnin_scale_tracking_ramp_warmup": {
        **NO_RGB_BACKGROUND,
        **PATCH_BURNIN_SCALE,
        **TRACKING_RAMP_WARMUP,
    },
    "ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup": {
        **RGB_BACKGROUND,
        **PROPOSAL_LOCAL_HEAD_SCALE,
        **TRACKING_RAMP_WARMUP,
    },
    "ae_k3_no_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup": {
        **NO_RGB_BACKGROUND,
        **PROPOSAL_LOCAL_HEAD_SCALE,
        **TRACKING_RAMP_WARMUP,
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
    "dataset_kwargs": {
        "train_window_mode": "non_overlapping",
    },
    "use_recentering": True,
    "recenter_update_position": False,
    "recenter_weight_mode": "alpha",
    "use_depth": False,
    "use_transparency": False,
    "composition_mode": "premult_alpha",
    "load_model": False,
    "pretrained_path": None,
    "checkpoint_load_mode": "resume",
}


def _load_json(path):
    return json.loads(Path(path).read_text())


def _validate_config(config, *, variant):
    if config.get("n_kp_enc") != 3:
        raise ValueError(f"{variant}: expected n_kp_enc=3")

    for key, expected in TRACKING_RAMP_WARMUP.items():
        if config.get(key) != expected:
            raise ValueError(
                f"{variant}: expected {key}={expected!r}, "
                f"got {config.get(key)!r}"
            )

    if config.get("use_scale"):
        if config.get("scale_min") is None or config.get("scale_max") is None:
            raise ValueError(f"{variant}: use_scale=True requires scale bounds")
        if not (0.0 < config["scale_min"] < config["scale_max"] <= 1.0):
            raise ValueError(
                f"{variant}: invalid scale bounds "
                f"{config['scale_min']}, {config['scale_max']}"
            )

    if config.get("proposal_type") == "full_image_heatmap":
        if config.get("proposal_selection_method") != "variance_nms":
            raise ValueError(
                f"{variant}: full-image heatmap variants must use variance_nms"
            )
        if config.get("n_proposal_candidates") != 12:
            raise ValueError(
                f"{variant}: full-image heatmap variants must use "
                "n_proposal_candidates=12"
            )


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
        "description": (
            "Deterministic K=3 balls AE ablation matrix v3.  Six runs, all "
            "using tracking-ramp warmup; use_scale=True runs are bounded."
        ),
        "base_config": str(base_config),
        "output_root": str(output_root),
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
                    "run_prefix": f"_deterministic_v3_{variant}_seed{seed}",
                }
            )
            _validate_config(config, variant=variant)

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

    if len(registry["runs"]) != len(variants) * len(seeds):
        raise RuntimeError("Internal registry length mismatch")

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
            "configs/experiments/matrix_a_g_deterministic_v3"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "outputs/matrix_a_g_deterministic_v3"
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
