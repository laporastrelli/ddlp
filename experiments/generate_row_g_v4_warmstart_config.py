#!/usr/bin/env python3
"""Generate a row-G full-VAE config warm-started from the v4 deterministic AE."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


DEFAULT_SOURCE_RUN = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/"
    "matrix_a_g_deterministic_v4/balls/"
    "ae_k3_rgb_bg_proposal_local_head_scale_tracking_ramp_warmup_"
    "freeze_heatmap_warmup20/seed_0"
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _checkpoint_path(source_run: Path, alias: str) -> Path:
    names = {
        "best": "stage1_native_best.pth",
        "best_lpips": "stage1_native_best_lpips.pth",
        "last": "stage1_native_last.pth",
    }
    if alias not in names:
        raise ValueError(f"Unknown checkpoint alias {alias!r}")
    return source_run / "saves" / names[alias]


def generate(
    *,
    base_config: Path,
    config_root: Path,
    output_root: Path,
    source_run: Path,
    checkpoint_path: Path | None,
    checkpoint_alias: str,
    allow_missing_checkpoint: bool,
    dataset_root: Path | None,
    seed: int,
    variant_name: str = "G_v4_warmstart",
    position_prior_type: str | None = None,
    disable_warmstart: bool = False,
    velocity_smoother_type: str | None = None,
    velocity_smoother_mode: str | None = None,
    velocity_smoother_d_model: int | None = None,
    velocity_smoother_d_state: int | None = None,
    velocity_smoother_n_layers: int | None = None,
    velocity_smoother_dropout: float | None = None,
    velocity_smoother_residual_init: float | None = None,
    velocity_smoother_fir_window: int | None = None,
    collision_transition_mode: str | None = None,
    collision_bounded_residual_use_eta: bool | None = None,
    collision_bounded_residual_eta_mode: str | None = None,
    collision_bounded_residual_eta_min_px: float | None = None,
    collision_bounded_residual_eta_max_px: float | None = None,
    collision_bounded_residual_eta_init_px: float | None = None,
    train_window_mode: str | None = None,
    train_window_stride: int | None = None,
    latent_overshooting_enabled: bool | None = None,
    latent_overshooting_horizons: str | list[int] | None = None,
    latent_overshooting_beta: float | None = None,
    latent_overshooting_start_epoch: int | None = None,
    latent_overshooting_ramp_epochs: int | None = None,
    latent_overshooting_detach_posterior_anchor: bool | None = None,
    latent_overshooting_detach_posterior_target: bool | None = None,
    latent_overshooting_fields: str | list[str] | None = None,
    timestep_horizon_extended: int | None = None,
    position_prior_lag: int | None = None,
) -> Path:
    base = _load_json(base_config)
    source_checkpoint = (
        checkpoint_path
        if checkpoint_path is not None
        else _checkpoint_path(source_run, checkpoint_alias)
    )
    if not source_checkpoint.is_file() and not allow_missing_checkpoint:
        raise FileNotFoundError(source_checkpoint)

    variant_name = str(variant_name).strip()
    if not variant_name:
        raise ValueError("variant_name cannot be empty")

    stage1_dir = output_root / "balls" / variant_name / f"seed_{seed}" / "stage1"
    stage2_dir = output_root / "balls" / variant_name / f"seed_{seed}" / "stage2"
    config = deepcopy(base)
    config.update(
        {
            "seed": int(seed),
            "experiment_cell": variant_name,
            "run_prefix": f"_matrix_{variant_name}_seed{seed}",
            "output_dir": str(stage1_dir),
            "stage2_output_dir": str(stage2_dir),
            "num_epochs": 75,

            # Row-G representation: matched physical slots, position-only
            # dynamics, and static non-position latents.  Keep the v4 fixed
            # RGB background pathway for the BALLS_INTERACTION warm start; the
            # source deterministic AE did not train the background
            # encoder/decoder path used by background_mode='burnin_mean'.
            "n_kp_enc": 3,
            "topk": 3,
            "content_mode": "burnin_mean",
            "background_mode": "burnin_mean",
            "scale_mode": "proposal_local_head",
            "use_sequence_shared_bg": False,
            "use_fixed_background": True,
            "learn_fixed_background": False,
            "learn_fixed_RGB_background": True,
            "use_scale": True,
            "scale_min": 0.15,
            "scale_max": 0.35,
            "proposal_scale_head_init": 0.25,

            # Successful v4 proposal/geometry recipe.
            "proposal_type": "full_image_heatmap",
            "proposal_selection_method": "variance_nms",
            "n_proposal_candidates": 12,
            "proposal_freeze_epoch": 0,
            "proposal_freeze_target": "heatmap",
            "sequence_encoder_mode": "tracking",
            "offset_warmup_epochs": 0,
            "offset_warmup_ramp_epochs": 0,
            "offset_warmup_force_framewise": False,
            "offset_warmup_force_framewise_during_ramp": False,
            "offset_std": 0.2,
            "use_recentering": True,
            "recenter_update_position": False,
            "recenter_weight_mode": "alpha",
            "use_depth": False,
            "use_transparency": False,
            "composition_mode": "premult_alpha",

            # Go directly into stochastic VAE training, but delay the
            # newly-initialized dynamics/free-collision prior until epoch 5 so
            # the stochastic posterior can settle around the warm-started AE
            # representation first.  ``start_dyn_epoch`` is honored only by
            # dynamics_mode='scheduled'.
            "deterministic_model": False,
            "posterior_stochastic_start_epoch": 0,
            "noisy_warmup_enabled": False,
            "dynamics_mode": "scheduled",
            "start_dyn_epoch": 5,
            "warmup_epoch": 0,
            "beta_dyn_ramp_epochs": 0,

            # Row-G/free-collision prior.
            "position_prior_type": "free_collision",
            "resolved_position_prior_type": "free_collision",
            "dynamics_prior_type": "free_collision",
            "attribute_prior_type": "static_broadcast",
            "dynamics_environment_enabled": True,
            "dynamics_environment_grid_size": 8,
            "dynamics_acceleration_bound_enabled": False,
            "position_bound_loss_weight": 0.01,

            # Deterministic-AE -> full-VAE warm start.
            "load_model": True,
            "pretrained_path": str(source_checkpoint),
            "checkpoint_load_mode": "weights_only",
            "reset_posterior_logvar_on_load": True,
            "ignore_incompatible_checkpoint_shapes": True,
            "warmstart_source_run": str(source_run),
            "warmstart_checkpoint_alias": checkpoint_alias,
            "warmstart_checkpoint": str(source_checkpoint),
        }
    )
    if dataset_root is not None:
        config["root"] = str(dataset_root)

    if position_prior_type is not None:
        prior = str(position_prior_type).strip().lower()
        prior_aliases = {
            "free_collision": "free_collision",
            "collision": "free_collision",
            "relative": "free_collision",
            "free_collision_no_scale_content": (
                "free_collision_no_scale_content"
            ),
            "free_collision_no_static": (
                "free_collision_no_scale_content"
            ),
            "relative_position_native_delta_no_scale_content": (
                "relative_position_native_delta_no_scale_content"
            ),
            "relative_position_native_delta_no_static": (
                "relative_position_native_delta_no_scale_content"
            ),
            "position_only_native_delta": "position_only_native_delta",
            "native_delta_position": "position_only_native_delta",
            "absolute_delta_position": "position_only_native_delta",
            "q_only_delta": "position_only_native_delta",
            "scale_conditioned_native_delta": (
                "scale_conditioned_native_delta"
            ),
            "scale_conditioned_position_only_native_delta": (
                "scale_conditioned_native_delta"
            ),
            "native_delta_scale": "scale_conditioned_native_delta",
            "scale_content_conditioned_native_delta": (
                "scale_content_conditioned_native_delta"
            ),
            "scale_and_content_conditioned_native_delta": (
                "scale_content_conditioned_native_delta"
            ),
            "native_delta_scale_content": (
                "scale_content_conditioned_native_delta"
            ),
            "scale_pair_bias_native_delta": (
                "scale_pair_bias_native_delta"
            ),
            "scale_attention_bias_native_delta": (
                "scale_pair_bias_native_delta"
            ),
            "scale_content_pair_bias_native_delta": (
                "scale_content_pair_bias_native_delta"
            ),
            "scale_content_attention_bias_native_delta": (
                "scale_content_pair_bias_native_delta"
            ),
            "absolute_position": "absolute_position",
            "legacy": "legacy",
        }
        if prior not in prior_aliases:
            raise ValueError(f"Unknown position_prior_type {position_prior_type!r}")
        prior = prior_aliases[prior]
        config.update(
            {
                "position_prior_type": prior,
                "resolved_position_prior_type": prior,
                "dynamics_prior_type": prior,
                "attribute_prior_type": "static_broadcast",
            }
        )
        if prior in {
            "scale_pair_bias_native_delta",
            "scale_content_pair_bias_native_delta",
        }:
            # Pair-bias variants condition only the existing particle
            # attention logits and intentionally do not consume environment
            # tokens.
            config.update(
                {
                    "dynamics_environment_enabled": False,
                    "dynamics_pair_bias_hidden_dim": 64,
                    "dynamics_pair_bias_symmetric": True,
                    "dynamics_pair_bias_max_abs": 1.0,
                    "dynamics_pair_bias_num_layers": 2,
                    "dynamics_pair_bias_detach_static": True,
                }
            )
            if prior == "scale_content_pair_bias_native_delta":
                config["dynamics_pair_bias_content_norm"] = "layernorm"
        elif prior == "free_collision_no_scale_content":
            config.update(
                {
                    "collision_use_scale_features": False,
                    "collision_use_content_features": False,
                    "collision_use_velocity_features": True,
                    "collision_transition_mode": "velocity_increment",
                }
            )
        elif prior == "relative_position_native_delta_no_scale_content":
            config.update(
                {
                    "collision_use_scale_features": False,
                    "collision_use_content_features": False,
                    "collision_use_velocity_features": False,
                    "collision_transition_mode": "position_delta",
                }
            )

    if disable_warmstart:
        config.update(
            {
                "load_model": False,
                "pretrained_path": None,
                "checkpoint_load_mode": "resume",
                "reset_posterior_logvar_on_load": False,
                "ignore_incompatible_checkpoint_shapes": False,
                "warmstart_source_run": None,
                "warmstart_checkpoint_alias": None,
                "warmstart_checkpoint": None,
                "posterior_stochastic_start_epoch": 11,
                "dynamics_mode": "scheduled",
                "start_dyn_epoch": 16,
                "beta_dyn_ramp_epochs": 0,
                "offset_warmup_epochs": 7,
                "offset_warmup_ramp_epochs": 4,
                "offset_warmup_force_framewise": True,
                "offset_warmup_force_framewise_during_ramp": False,
                "proposal_freeze_epoch": 7,
                "proposal_freeze_target": "heatmap",
            }
        )

    smoother_updates = {
        "velocity_smoother_type": velocity_smoother_type,
        "velocity_smoother_mode": velocity_smoother_mode,
        "velocity_smoother_d_model": velocity_smoother_d_model,
        "velocity_smoother_d_state": velocity_smoother_d_state,
        "velocity_smoother_n_layers": velocity_smoother_n_layers,
        "velocity_smoother_dropout": velocity_smoother_dropout,
        "velocity_smoother_residual_init": velocity_smoother_residual_init,
        "velocity_smoother_fir_window": velocity_smoother_fir_window,
    }
    config.update(
        {
            key: value
            for key, value in smoother_updates.items()
            if value is not None
        }
    )
    collision_updates = {
        "collision_transition_mode": collision_transition_mode,
        "collision_bounded_residual_use_eta": (
            collision_bounded_residual_use_eta
        ),
        "collision_bounded_residual_eta_mode": (
            collision_bounded_residual_eta_mode
        ),
        "collision_bounded_residual_eta_min_px": (
            collision_bounded_residual_eta_min_px
        ),
        "collision_bounded_residual_eta_max_px": (
            collision_bounded_residual_eta_max_px
        ),
        "collision_bounded_residual_eta_init_px": (
            collision_bounded_residual_eta_init_px
        ),
    }
    config.update(
        {
            key: value
            for key, value in collision_updates.items()
            if value is not None
        }
    )
    if train_window_mode is not None:
        dataset_kwargs = deepcopy(config.get("dataset_kwargs", {}))
        dataset_kwargs["train_window_mode"] = train_window_mode
        if train_window_stride is not None:
            dataset_kwargs["train_window_stride"] = int(train_window_stride)
        config["dataset_kwargs"] = dataset_kwargs

    if latent_overshooting_horizons is not None:
        if isinstance(latent_overshooting_horizons, str):
            horizons = [
                int(piece.strip())
                for piece in latent_overshooting_horizons.split(",")
                if piece.strip()
            ]
        else:
            horizons = [int(h) for h in latent_overshooting_horizons]
        config["latent_overshooting_horizons"] = horizons
    if latent_overshooting_fields is not None:
        if isinstance(latent_overshooting_fields, str):
            fields = [
                field.strip()
                for field in latent_overshooting_fields.split(",")
                if field.strip()
            ]
        else:
            fields = [str(field) for field in latent_overshooting_fields]
        config["latent_overshooting_fields"] = fields
    overshooting_updates = {
        "latent_overshooting_enabled": latent_overshooting_enabled,
        "latent_overshooting_beta": latent_overshooting_beta,
        "latent_overshooting_start_epoch": latent_overshooting_start_epoch,
        "latent_overshooting_ramp_epochs": latent_overshooting_ramp_epochs,
        "latent_overshooting_detach_posterior_anchor": (
            latent_overshooting_detach_posterior_anchor
        ),
        "latent_overshooting_detach_posterior_target": (
            latent_overshooting_detach_posterior_target
        ),
        "timestep_horizon_extended": timestep_horizon_extended,
        "position_prior_lag": position_prior_lag,
    }
    config.update(
        {
            key: value
            for key, value in overshooting_updates.items()
            if value is not None
        }
    )

    config_path = (
        config_root / "balls" / variant_name / f"seed_{seed}.json"
    )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    registry = {
        "description": f"Row-G full VAE warm-started from deterministic v4 AE ({variant_name}).",
        "base_config": str(base_config),
        "source_run": str(source_run),
        "checkpoint_alias": checkpoint_alias,
        "runs": [
            {
                "dataset": "balls",
                "cell": variant_name,
                "seed": int(seed),
                "config": str(config_path),
                "stage1_dir": str(stage1_dir),
                "stage1_checkpoint": str(stage1_dir / "saves" / "stage1_native_best_lpips.pth"),
                "stage2_dir": str(stage2_dir),
                "stage2_checkpoint": str(stage2_dir / "saves" / "stage2_rollout_best.pth"),
            }
        ],
    }
    registry_name = (
        "run_registry.json"
        if variant_name == "G_v4_warmstart"
        else f"run_registry_{variant_name}.json"
    )
    registry_path = config_root / registry_name
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(config_path)
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "configs/experiments/matrix_a_g/balls/G/seed_0.json"
        ),
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "configs/experiments/matrix_a_g_row_g_v4_warmstart"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g"
        ),
    )
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help=(
            "Explicit v4 warm-start checkpoint path. This can be a "
            "placeholder when --allow-missing-checkpoint is set."
        ),
    )
    parser.add_argument(
        "--variant-name",
        default="G_v4_warmstart",
        help=(
            "Experiment/output variant name. Defaults to the original "
            "G_v4_warmstart."
        ),
    )
    parser.add_argument(
        "--checkpoint-alias",
        choices=["best", "best_lpips", "last"],
        default="best",
    )
    parser.add_argument(
        "--allow-missing-checkpoint",
        action="store_true",
        help=(
            "Generate the config even when the selected warm-start "
            "checkpoint is not present locally."
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional BALLS_INTERACTION root written into the generated config.",
    )
    parser.add_argument(
        "--position-prior-type",
        choices=[
            "free_collision",
            "free_collision_no_scale_content",
            "free_collision_no_static",
            "relative_position_native_delta_no_scale_content",
            "relative_position_native_delta_no_static",
            "position_only_native_delta",
            "native_delta_position",
            "absolute_delta_position",
            "q_only_delta",
            "scale_conditioned_native_delta",
            "scale_conditioned_position_only_native_delta",
            "native_delta_scale",
            "scale_content_conditioned_native_delta",
            "scale_and_content_conditioned_native_delta",
            "native_delta_scale_content",
            "scale_pair_bias_native_delta",
            "scale_attention_bias_native_delta",
            "scale_content_pair_bias_native_delta",
            "scale_content_attention_bias_native_delta",
            "absolute_position",
            "legacy",
        ],
        default=None,
        help=(
            "Optional position-prior override. Use "
            "position_only_native_delta for the q-only native residual "
            "absolute-prior ablation, or scale_conditioned_native_delta "
            "for its static two-coordinate scale-conditioned counterpart. "
            "Use scale_content_conditioned_native_delta to additionally "
            "condition on the slot-aligned static content aggregate. "
            "Use scale_pair_bias_native_delta or "
            "scale_content_pair_bias_native_delta to preserve q-only "
            "tokens and inject static attributes only through "
            "cross-particle attention biases."
            " Use free_collision_no_scale_content to retain relative "
            "velocity dynamics while removing scale/content feature slots, "
            "or relative_position_native_delta_no_scale_content to also "
            "remove explicit velocity inputs and predict delta-q."
        ),
    )
    parser.add_argument(
        "--disable-warmstart",
        action="store_true",
        help="Train the generated G-style config from scratch.",
    )
    parser.add_argument("--velocity-smoother-type", default=None)
    parser.add_argument(
        "--velocity-smoother-mode",
        choices=["direct", "full", "residual"],
        default=None,
    )
    parser.add_argument("--velocity-smoother-d-model", type=int, default=None)
    parser.add_argument("--velocity-smoother-d-state", type=int, default=None)
    parser.add_argument(
        "--velocity-smoother-n-layers",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--velocity-smoother-dropout",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--velocity-smoother-residual-init",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--velocity-smoother-fir-window",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--collision-transition-mode",
        choices=["velocity_increment", "bounded_residual", "position_delta"],
        default=None,
    )
    eta_group = parser.add_mutually_exclusive_group()
    eta_group.add_argument(
        "--collision-bounded-residual-use-eta",
        dest="collision_bounded_residual_use_eta",
        action="store_true",
        default=None,
    )
    eta_group.add_argument(
        "--collision-bounded-residual-no-eta",
        dest="collision_bounded_residual_use_eta",
        action="store_false",
    )
    parser.add_argument(
        "--collision-bounded-residual-eta-mode",
        choices=["learned_global", "fixed_global"],
        default=None,
    )
    parser.add_argument(
        "--collision-bounded-residual-eta-min-px",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--collision-bounded-residual-eta-max-px",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--collision-bounded-residual-eta-init-px",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--train-window-mode",
        choices=["sliding", "random", "strided", "non_overlapping"],
        default=None,
        help=(
            "Optional override for dataset_kwargs.train_window_mode. "
            "Use with --train-window-stride for strided training."
        ),
    )
    parser.add_argument(
        "--train-window-stride",
        type=int,
        default=None,
        help="Optional dataset_kwargs.train_window_stride override.",
    )
    over_group = parser.add_mutually_exclusive_group()
    over_group.add_argument(
        "--latent-overshooting-enabled",
        dest="latent_overshooting_enabled",
        action="store_true",
        default=None,
    )
    over_group.add_argument(
        "--latent-overshooting-disabled",
        dest="latent_overshooting_enabled",
        action="store_false",
    )
    parser.add_argument(
        "--latent-overshooting-horizons",
        default=None,
        help="Comma-separated overshooting horizons, e.g. 2,4,8.",
    )
    parser.add_argument(
        "--latent-overshooting-beta",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--latent-overshooting-start-epoch",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--latent-overshooting-ramp-epochs",
        type=int,
        default=None,
    )
    anchor_group = parser.add_mutually_exclusive_group()
    anchor_group.add_argument(
        "--latent-overshooting-detach-posterior-anchor",
        dest="latent_overshooting_detach_posterior_anchor",
        action="store_true",
        default=None,
    )
    anchor_group.add_argument(
        "--latent-overshooting-no-detach-posterior-anchor",
        dest="latent_overshooting_detach_posterior_anchor",
        action="store_false",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--latent-overshooting-detach-posterior-target",
        dest="latent_overshooting_detach_posterior_target",
        action="store_true",
        default=None,
    )
    target_group.add_argument(
        "--latent-overshooting-no-detach-posterior-target",
        dest="latent_overshooting_detach_posterior_target",
        action="store_false",
    )
    parser.add_argument(
        "--latent-overshooting-fields",
        default=None,
        help="Comma-separated latent fields. Currently only position is implemented.",
    )
    parser.add_argument("--timestep-horizon-extended", type=int, default=None)
    parser.add_argument("--position-prior-lag", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(
        base_config=args.base_config.expanduser().resolve(),
        config_root=args.config_root.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        source_run=args.source_run.expanduser().resolve(),
        checkpoint_path=(
            args.checkpoint_path.expanduser().resolve()
            if args.checkpoint_path is not None
            else None
        ),
        checkpoint_alias=args.checkpoint_alias,
        allow_missing_checkpoint=args.allow_missing_checkpoint,
        dataset_root=(
            args.dataset_root.expanduser().resolve()
            if args.dataset_root is not None
            else None
        ),
        seed=args.seed,
        variant_name=args.variant_name,
        position_prior_type=args.position_prior_type,
        disable_warmstart=args.disable_warmstart,
        velocity_smoother_type=args.velocity_smoother_type,
        velocity_smoother_mode=args.velocity_smoother_mode,
        velocity_smoother_d_model=args.velocity_smoother_d_model,
        velocity_smoother_d_state=args.velocity_smoother_d_state,
        velocity_smoother_n_layers=args.velocity_smoother_n_layers,
        velocity_smoother_dropout=args.velocity_smoother_dropout,
        velocity_smoother_residual_init=(
            args.velocity_smoother_residual_init
        ),
        velocity_smoother_fir_window=args.velocity_smoother_fir_window,
        collision_transition_mode=args.collision_transition_mode,
        collision_bounded_residual_use_eta=(
            args.collision_bounded_residual_use_eta
        ),
        collision_bounded_residual_eta_mode=(
            args.collision_bounded_residual_eta_mode
        ),
        collision_bounded_residual_eta_min_px=(
            args.collision_bounded_residual_eta_min_px
        ),
        collision_bounded_residual_eta_max_px=(
            args.collision_bounded_residual_eta_max_px
        ),
        collision_bounded_residual_eta_init_px=(
            args.collision_bounded_residual_eta_init_px
        ),
        train_window_mode=args.train_window_mode,
        train_window_stride=args.train_window_stride,
        latent_overshooting_enabled=args.latent_overshooting_enabled,
        latent_overshooting_horizons=args.latent_overshooting_horizons,
        latent_overshooting_beta=args.latent_overshooting_beta,
        latent_overshooting_start_epoch=(
            args.latent_overshooting_start_epoch
        ),
        latent_overshooting_ramp_epochs=(
            args.latent_overshooting_ramp_epochs
        ),
        latent_overshooting_detach_posterior_anchor=(
            args.latent_overshooting_detach_posterior_anchor
        ),
        latent_overshooting_detach_posterior_target=(
            args.latent_overshooting_detach_posterior_target
        ),
        latent_overshooting_fields=args.latent_overshooting_fields,
        timestep_horizon_extended=args.timestep_horizon_extended,
        position_prior_lag=args.position_prior_lag,
    )


if __name__ == "__main__":
    main()
