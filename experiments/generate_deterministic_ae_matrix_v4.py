#!/usr/bin/env python3
"""Generate deterministic K=3 balls AE heatmap-freeze ablation configs.

Revision v4 keeps the best v3 condition fixed:

    ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup

and varies only:

1. which part of the full-image proposal module is frozen, and
2. whether the pure proposal/offset-disabled warmup lasts 10 or 20 epochs.

The freeze epoch is intentionally tied to ``offset_warmup_epochs`` so the
proposal branch is frozen exactly when the tracking-ramp phase begins.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path


RGB_BACKGROUND = {
    "use_fixed_background": True,
    "learn_fixed_background": False,
    "learn_fixed_RGB_background": True,
}

FULL_IMAGE_HEATMAP_PROPOSAL = {
    "proposal_type": "full_image_heatmap",
    "proposal_selection_method": "variance_nms",
    "n_proposal_candidates": 12,
}

PROPOSAL_LOCAL_HEAD_SCALE = {
    **FULL_IMAGE_HEATMAP_PROPOSAL,
    "use_scale": True,
    "scale_mode": "proposal_local_head",
    "proposal_scale_head_init": 0.25,
    "scale_min": 0.15,
    "scale_max": 0.35,
}


def tracking_ramp_warmup(offset_warmup_epochs):
    return {
        "sequence_encoder_mode": "tracking",
        "offset_warmup_epochs": int(offset_warmup_epochs),
        "offset_warmup_ramp_epochs": 5,
        "offset_warmup_force_framewise": True,
        "offset_warmup_force_framewise_during_ramp": False,
        "offset_std": 0.2,
    }


def freeze_at_warmup(target, offset_warmup_epochs):
    return {
        "proposal_freeze_epoch": int(offset_warmup_epochs),
        "proposal_freeze_target": str(target),
    }


VARIANTS = {
    "ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup_freeze_heatmap_warmup10": {
        **RGB_BACKGROUND,
        **PROPOSAL_LOCAL_HEAD_SCALE,
        **tracking_ramp_warmup(10),
        **freeze_at_warmup("heatmap", 10),
    },
    "ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup_freeze_full_proposal_warmup10": {
        **RGB_BACKGROUND,
        **PROPOSAL_LOCAL_HEAD_SCALE,
        **tracking_ramp_warmup(10),
        **freeze_at_warmup("full", 10),
    },
    "ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup_freeze_heatmap_warmup20": {
        **RGB_BACKGROUND,
        **PROPOSAL_LOCAL_HEAD_SCALE,
        **tracking_ramp_warmup(20),
        **freeze_at_warmup("heatmap", 20),
    },
    "ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup_freeze_full_proposal_warmup20": {
        **RGB_BACKGROUND,
        **PROPOSAL_LOCAL_HEAD_SCALE,
        **tracking_ramp_warmup(20),
        **freeze_at_warmup("full", 20),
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
    if config.get("proposal_type") != "full_image_heatmap":
        raise ValueError(f"{variant}: expected full_image_heatmap proposal")
    if config.get("proposal_selection_method") != "variance_nms":
        raise ValueError(f"{variant}: expected proposal_selection_method=variance_nms")
    if config.get("n_proposal_candidates") != 12:
        raise ValueError(f"{variant}: expected n_proposal_candidates=12")
    if config.get("scale_mode") != "proposal_local_head":
        raise ValueError(f"{variant}: expected scale_mode=proposal_local_head")
    if config.get("scale_min") != 0.15 or config.get("scale_max") != 0.35:
        raise ValueError(f"{variant}: expected scale bounds [0.15, 0.35]")
    if config.get("proposal_freeze_epoch") != config.get("offset_warmup_epochs"):
        raise ValueError(
            f"{variant}: proposal_freeze_epoch must equal offset_warmup_epochs"
        )
    if config.get("proposal_freeze_target") not in {"heatmap", "full"}:
        raise ValueError(
            f"{variant}: proposal_freeze_target must be heatmap or full"
        )
    if config.get("offset_warmup_ramp_epochs") != 5:
        raise ValueError(f"{variant}: expected offset_warmup_ramp_epochs=5")
    if config.get("offset_warmup_force_framewise") is not True:
        raise ValueError(f"{variant}: expected offset_warmup_force_framewise=True")
    if config.get("offset_warmup_force_framewise_during_ramp") is not False:
        raise ValueError(
            f"{variant}: expected offset_warmup_force_framewise_during_ramp=False"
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
            "Deterministic K=3 balls AE ablation matrix v4.  Four runs "
            "testing heatmap-only versus full-proposal freezing at the "
            "start of either a 10-epoch or 20-epoch offset warmup."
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
                    "run_prefix": f"_deterministic_v4_{variant}_seed{seed}",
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
            "configs/experiments/matrix_a_g_deterministic_v4"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "outputs/matrix_a_g_deterministic_v4"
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
