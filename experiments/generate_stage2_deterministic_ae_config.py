#!/usr/bin/env python3
"""Generate a deterministic stage-2 AE config from the v4 recipe."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

# Keep compatibility with the h5py version used in the ddlp environment.
if not hasattr(np, "float"):
    np.float = float  # type: ignore[attr-defined]

import h5py

try:
    from experiments.source_provenance import source_state
except ModuleNotFoundError:
    from source_provenance import source_state


VARIANT_SUFFIX = (
    "stage2_rgb_burnin_bg_proposal_local_head_scale_"
    "tracking_ramp_warmup_freeze_heatmap_warmup20"
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _source_state(repo_dir: Path) -> dict:
    return source_state(repo_dir)


def _infer_num_dynamic_objects(data_root: Path) -> int | None:
    train_file = data_root / "train.hdf5"
    if not train_file.is_file():
        return None
    with h5py.File(train_file, "r") as h5:
        if "num_dynamic_objects" in h5.attrs:
            return int(h5.attrs["num_dynamic_objects"])
        if "positions" in h5:
            return int(h5["positions"].shape[2])
    return None


def generate(
    *,
    base_config: Path,
    config_root: Path,
    output_root: Path,
    data_root: Path,
    dataset_label: str,
    ds_name: str,
    n_kp_enc: int,
    num_dynamic_objects: int | None,
    proposal_scale_head_init: float,
    scale_min: float,
    scale_max: float,
    num_static_frames: int,
    timestep_horizon: int,
    cond_steps: int | None,
    seed: int,
    attribute_mode: str = "fixed",
    variant_name: str | None = None,
    proposal_freeze_epoch: int = 20,
    train_window_mode: str = "non_overlapping",
    batch_size: int | None = None,
    num_epochs: int | None = None,
    train_window_stride: int | None = None,
    source_revision: str | None = None,
    source_diff_sha256: str | None = None,
    resume_checkpoint: Path | None = None,
    profile_name: str | None = None,
    topk: int | None = None,
) -> Path:
    base = _load_json(base_config)
    inferred_dynamic = _infer_num_dynamic_objects(data_root)
    if num_dynamic_objects is None:
        num_dynamic_objects = inferred_dynamic
    if num_dynamic_objects is None:
        num_dynamic_objects = n_kp_enc
    num_dynamic_objects = int(num_dynamic_objects)
    n_kp_enc = int(n_kp_enc)
    topk = n_kp_enc if topk is None else int(topk)
    if topk < 1 or topk > n_kp_enc:
        raise ValueError("topk must be between 1 and n_kp_enc")
    active_slots = max(1, min(n_kp_enc, num_dynamic_objects))
    if cond_steps is None:
        cond_steps = int(timestep_horizon)
    attribute_mode = str(attribute_mode).strip().lower()
    if attribute_mode not in {"fixed", "framewise"}:
        raise ValueError("attribute_mode must be 'fixed' or 'framewise'")
    variant = (
        str(variant_name).strip()
        if variant_name is not None
        else f"ae_k{n_kp_enc}_{VARIANT_SUFFIX}"
    )
    if not variant:
        raise ValueError("variant_name cannot be empty")
    train_window_mode = str(train_window_mode).strip().lower()
    if train_window_mode not in {
        "random",
        "non_overlapping",
        "sliding",
        "strided",
    }:
        raise ValueError(f"unsupported train_window_mode={train_window_mode!r}")
    if train_window_stride is not None and int(train_window_stride) <= 0:
        raise ValueError("train_window_stride must be positive")
    if train_window_mode == "strided" and train_window_stride is None:
        raise ValueError("strided windows require train_window_stride")
    if (source_revision is None) != (source_diff_sha256 is None):
        raise ValueError(
            "source_revision and source_diff_sha256 must be supplied together"
        )
    if resume_checkpoint is not None:
        resume_checkpoint = Path(resume_checkpoint).expanduser().resolve()
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(resume_checkpoint)
    stage1_dir = output_root / dataset_label / variant / f"seed_{seed}"
    config = deepcopy(base)
    if source_revision is None:
        config.update(_source_state(Path(__file__).resolve().parents[1]))
    else:
        config.update(
            {
                "source_revision": str(source_revision),
                "source_diff_sha256": str(source_diff_sha256),
            }
        )
    config.update(
        {
            "ds": ds_name,
            "root": str(data_root),
            "seed": int(seed),
            "dataset_label": dataset_label,
            "deterministic_ae_variant": variant,
            "run_prefix": (
                f"_{dataset_label}_deterministic_{variant}_seed{seed}"
            ),
            "output_dir": str(stage1_dir),
            "attribute_temporality": attribute_mode,
            "ae_profile": profile_name,

            # Keep a K-slot architecture while recording the number of
            # dynamic targets in this particular stage-2 variant.  Static
            # obstacles remain in the RGB frames and are handled through the
            # background/environment pathway rather than dynamic slots.
            "n_kp_enc": n_kp_enc,
            "topk": topk,
            "n_active": active_slots,
            "stage2_n_active": active_slots,
            "num_dynamic_objects": num_dynamic_objects,
            "train_animation_horizon": 60,
            "validation_horizon": 100,
            "validation_cond_steps": int(cond_steps),
            "num_static_frames": int(num_static_frames),
            "timestep_horizon": int(timestep_horizon),
            "cond_steps": int(cond_steps),

            # Deterministic AE from scratch.
            "deterministic_model": True,
            "dynamics_mode": "none",
            "training_stage": "native_ddlp",
            "start_dyn_epoch": 0,
            "warmup_epoch": 0,
            "load_model": resume_checkpoint is not None,
            "pretrained_path": (
                str(resume_checkpoint) if resume_checkpoint is not None else None
            ),
            "checkpoint_load_mode": "resume",

            # The v4 tracking/proposal recipe at the requested slot count.
            "proposal_type": "full_image_heatmap",
            "proposal_selection_method": "variance_nms",
            "n_proposal_candidates": 16,
            "proposal_freeze_epoch": int(proposal_freeze_epoch),
            "proposal_freeze_target": "heatmap",
            "sequence_encoder_mode": "tracking",
            "offset_warmup_epochs": 20,
            "offset_warmup_ramp_epochs": 5,
            "offset_warmup_force_framewise": True,
            "offset_warmup_force_framewise_during_ramp": False,
            "offset_std": 0.2,

            # Proposal-local scale with bounds adjusted for stage-2 object sizes.
            "use_scale": True,
            "scale_mode": "proposal_local_head",
            "proposal_scale_head_init": float(proposal_scale_head_init),
            "proposal_scale_residual_init": 0.0,
            "scale_min": float(scale_min),
            "scale_max": float(scale_max),

            # Static properties should be burn-in quantities, not future
            # averages.  Stage-2 has static obstacles, so use a per-video
            # background latent rather than a global RGB background.
            "content_mode": "burnin_mean",
            "background_mode": "burnin_mean",
            "use_sequence_shared_bg": False,
            "use_fixed_background": False,
            "learn_fixed_background": True,
            "learn_fixed_RGB_background": False,

            "use_recentering": True,
            "recenter_update_position": False,
            "recenter_weight_mode": "alpha",
            "use_depth": False,
            "use_transparency": False,
            "composition_mode": "premult_alpha",

            # Context is intentionally excluded from the controlled
            # attribute-temporality comparison.
            "proposal_context_mode": "none",
            "proposal_context_validation": "strict",

            # Train on short non-overlapping windows from the 60-frame train
            # episodes. Validation episodes are 960 frames but the AE validation
            # path only consumes the configured window length.
            "dataset_kwargs": {
                "train_window_mode": train_window_mode,
            },
        }
    )
    if train_window_stride is not None:
        config["dataset_kwargs"]["train_window_stride"] = int(
            train_window_stride
        )
    if attribute_mode == "framewise":
        config.update(
            {
                "content_mode": "framewise_debug",
                "background_mode": "framewise_debug",
                "scale_mode": "proposal_local_head_framewise",
            }
        )
    if batch_size is not None:
        config["batch_size"] = int(batch_size)
    if num_epochs is not None:
        config["num_epochs"] = int(num_epochs)

    config_path = config_root / dataset_label / variant / f"seed_{seed}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    registry = {
        "description": (
            f"Deterministic K={n_kp_enc} stage-2 AE trained from scratch with the "
            "successful v4 heatmap-freeze/proposal-local-scale recipe."
        ),
        "base_config": str(base_config),
        "data_root": str(data_root),
        "dataset_label": dataset_label,
        "ds": ds_name,
        "n_kp_enc": n_kp_enc,
        "num_dynamic_objects": num_dynamic_objects,
        "n_active": active_slots,
        "runs": [
            {
                "dataset": dataset_label,
                "ds": ds_name,
                "variant": variant,
                "seed": int(seed),
                "config": str(config_path),
                "stage1_dir": str(stage1_dir),
                "stage1_checkpoint": str(
                    stage1_dir / "saves" / "stage1_native_best_lpips.pth"
                ),
            }
        ],
    }
    registry_path = (
        config_root / dataset_label / f"run_registry_{variant}.json"
    )
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(config_path)
    return config_path


def main() -> None:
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
            "configs/experiments/stage2_deterministic_ae"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "outputs/stage2_deterministic_ae"
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/data/stage2_balls_hdf5"
        ),
    )
    parser.add_argument(
        "--dataset-label",
        default="stage2_balls",
        help=(
            "Label used only for config/output folder names. The loader "
            "dataset remains --ds-name."
        ),
    )
    parser.add_argument(
        "--ds-name",
        default="stage2_balls",
        help="Dataset key passed to get_video_dataset().",
    )
    parser.add_argument("--n-kp-enc", type=int, default=4)
    parser.add_argument("--topk", type=int)
    parser.add_argument(
        "--num-dynamic-objects",
        type=int,
        default=None,
        help=(
            "Number of true dynamic objects. Defaults to train.hdf5 attrs "
            "when available, otherwise n_kp_enc."
        ),
    )
    parser.add_argument("--proposal-scale-head-init", type=float, default=0.22)
    parser.add_argument("--scale-min", type=float, default=0.10)
    parser.add_argument("--scale-max", type=float, default=0.35)
    parser.add_argument("--num-static-frames", type=int, default=10)
    parser.add_argument("--timestep-horizon", type=int, default=20)
    parser.add_argument(
        "--attribute-mode",
        choices=["fixed", "framewise"],
        default="fixed",
    )
    parser.add_argument("--variant-name", default=None)
    parser.add_argument("--cond-steps", type=int, default=None)
    parser.add_argument("--proposal-freeze-epoch", type=int, default=20)
    parser.add_argument(
        "--train-window-mode",
        choices=["random", "non_overlapping", "sliding", "strided"],
        default="non_overlapping",
    )
    parser.add_argument("--train-window-stride", type=int)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--source-revision")
    parser.add_argument("--source-diff-sha256")
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--profile-name")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(
        base_config=args.base_config.expanduser().resolve(),
        config_root=args.config_root.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        data_root=args.data_root.expanduser().resolve(),
        dataset_label=args.dataset_label,
        ds_name=args.ds_name,
        n_kp_enc=args.n_kp_enc,
        num_dynamic_objects=args.num_dynamic_objects,
        proposal_scale_head_init=args.proposal_scale_head_init,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        num_static_frames=args.num_static_frames,
        timestep_horizon=args.timestep_horizon,
        cond_steps=args.cond_steps,
        seed=args.seed,
        attribute_mode=args.attribute_mode,
        variant_name=args.variant_name,
        proposal_freeze_epoch=args.proposal_freeze_epoch,
        train_window_mode=args.train_window_mode,
        train_window_stride=args.train_window_stride,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        source_revision=args.source_revision,
        source_diff_sha256=args.source_diff_sha256,
        resume_checkpoint=args.resume_checkpoint,
        profile_name=args.profile_name,
        topk=args.topk,
    )


if __name__ == "__main__":
    main()
