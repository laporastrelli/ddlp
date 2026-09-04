from modules.position_dynamics import V2ModeBPositionPrior

from .collision import FreeCollisionPositionPrior
from .absolute import (
    AllForegroundPairBiasNativeDeltaPrior,
    AbsolutePositionTransformerPrior,
    PositionOnlyNativeDeltaPrior,
    PositionVelocityNativeDeltaPrior,
    ScaleContentPairBiasNativeDeltaPrior,
    ScaleContentConditionedNativeDeltaPrior,
    ScaleConditionedNativeDeltaPrior,
    ScalePairBiasNativeDeltaPrior,
    TemporalAllForegroundPairBiasNativeDeltaPrior,
)
from .long_range import GenericLongRangeAccelerationTransformerPrior


DATASET_MOTION_PROFILES = {
    "twobody": "generic_long_range_acceleration",
    "threebody": "generic_long_range_acceleration",
    "balls": "free_collision",
    "stage2_balls": "free_collision",
}


def resolve_position_prior_type(prior_type, dataset_name=None):
    if prior_type is None:
        return "legacy"
    normalized = str(prior_type).strip().lower()
    aliases = {
        "legacy": "legacy",
        "pint": "legacy",
        "full_ddlp": "legacy",
        "v2_mode_b": "generic_relational_v2",
        "mode_b": "generic_relational_v2",
        "relative_pint": "generic_relational_v2",
        "generic_relational_v2": "generic_relational_v2",
        "generic_long_range": "generic_long_range_acceleration",
        "long_range": "generic_long_range_acceleration",
        "generic_long_range_acceleration": "generic_long_range_acceleration",
        "free_collision": "free_collision",
        "collision": "free_collision",
        "free_collision_no_scale_content": (
            "free_collision_no_scale_content"
        ),
        "free_collision_no_static": "free_collision_no_scale_content",
        "relative_position_native_delta_no_scale_content": (
            "relative_position_native_delta_no_scale_content"
        ),
        "relative_position_native_delta_no_static": (
            "relative_position_native_delta_no_scale_content"
        ),
        "absolute_position": "absolute_position",
        "legacy_position_only": "absolute_position",
        "position_only_native_delta": "position_only_native_delta",
        "native_delta_position": "position_only_native_delta",
        "absolute_delta_position": "position_only_native_delta",
        "q_only_delta": "position_only_native_delta",
        "position_velocity_native_delta": (
            "position_velocity_native_delta"
        ),
        "velocity_native_delta": "position_velocity_native_delta",
        "position_velocity_delta": "position_velocity_native_delta",
        "scale_conditioned_native_delta": "scale_conditioned_native_delta",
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
        "all_foreground_pair_bias_native_delta": (
            "all_foreground_pair_bias_native_delta"
        ),
        "all_fg_pair_bias_native_delta": (
            "all_foreground_pair_bias_native_delta"
        ),
        "temporal_all_foreground_pair_bias_native_delta": (
            "temporal_all_foreground_pair_bias_native_delta"
        ),
        "temporal_all_fg_pair_bias_native_delta": (
            "temporal_all_foreground_pair_bias_native_delta"
        ),
        "dataset_default": "dataset_default",
        "auto": "dataset_default",
    }
    if normalized not in aliases:
        raise ValueError(f"Unknown position prior type: {prior_type}")
    resolved = aliases[normalized]
    if resolved == "dataset_default":
        dataset_key = str(dataset_name).strip().lower()
        if dataset_key not in DATASET_MOTION_PROFILES:
            raise ValueError(
                f"No dataset motion profile for {dataset_name!r}"
            )
        resolved = DATASET_MOTION_PROFILES[dataset_key]
    return resolved


def build_position_prior(prior_type, *, dataset_name=None, **kwargs):
    resolved = resolve_position_prior_type(prior_type, dataset_name)
    if resolved == "legacy":
        return None, resolved
    if resolved == "generic_relational_v2":
        v2_keys = {
            "block_size",
            "relation_dim",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "temporal_relative_bias",
            "particle_index_bias",
            "max_delta",
            "image_size",
            "std_min_px",
            "std_init_px",
            "std_max_px",
        }
        return (
            V2ModeBPositionPrior(
                **{key: value for key, value in kwargs.items() if key in v2_keys}
            ),
            resolved,
        )
    if resolved == "generic_long_range_acceleration":
        long_range_keys = {
            "block_size",
            "image_size",
            "edge_dim",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "aggregation",
            "dt",
            "content_dim",
            "content_embed_dim",
            "acceleration_bound_enabled",
            "max_acceleration_px",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "velocity_smoother_type",
            "velocity_smoother_mode",
            "velocity_smoother_d_model",
            "velocity_smoother_d_state",
            "velocity_smoother_n_layers",
            "velocity_smoother_dropout",
            "velocity_smoother_residual_init",
            "velocity_smoother_fir_window",
        }
        return (
            GenericLongRangeAccelerationTransformerPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in long_range_keys
                }
            ),
            resolved,
        )
    if resolved == "absolute_position":
        absolute_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
        }
        return (
            AbsolutePositionTransformerPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in absolute_keys
                }
            ),
            resolved,
        )
    if resolved == "position_only_native_delta":
        native_delta_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
        }
        return (
            PositionOnlyNativeDeltaPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in native_delta_keys
                }
            ),
            resolved,
        )
    if resolved == "position_velocity_native_delta":
        position_velocity_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "dt",
        }
        return (
            PositionVelocityNativeDeltaPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in position_velocity_keys
                }
            ),
            resolved,
        )
    if resolved == "scale_conditioned_native_delta":
        scale_native_delta_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "scale_min",
            "scale_max",
        }
        return (
            ScaleConditionedNativeDeltaPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in scale_native_delta_keys
                }
            ),
            resolved,
        )
    if resolved == "scale_content_conditioned_native_delta":
        scale_content_native_delta_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "scale_min",
            "scale_max",
            "content_dim",
        }
        return (
            ScaleContentConditionedNativeDeltaPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in scale_content_native_delta_keys
                }
            ),
            resolved,
        )
    if resolved == "scale_pair_bias_native_delta":
        scale_pair_bias_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "scale_min",
            "scale_max",
            "pair_bias_hidden_dim",
            "pair_bias_symmetric",
            "pair_bias_max_abs",
            "pair_bias_num_layers",
            "pair_bias_detach_static",
        }
        return (
            ScalePairBiasNativeDeltaPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in scale_pair_bias_keys
                }
            ),
            resolved,
        )
    if resolved == "scale_content_pair_bias_native_delta":
        scale_content_pair_bias_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "scale_min",
            "scale_max",
            "content_dim",
            "pair_bias_hidden_dim",
            "pair_bias_symmetric",
            "pair_bias_max_abs",
            "pair_bias_num_layers",
            "pair_bias_detach_static",
            "pair_bias_content_norm",
        }
        return (
            ScaleContentPairBiasNativeDeltaPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in scale_content_pair_bias_keys
                }
            ),
            resolved,
        )
    if resolved == "all_foreground_pair_bias_native_delta":
        all_foreground_pair_bias_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "content_dim",
            "pair_bias_hidden_dim",
            "pair_bias_symmetric",
            "pair_bias_max_abs",
            "pair_bias_num_layers",
            "pair_bias_detach_static",
            "pair_bias_content_norm",
        }
        return (
            AllForegroundPairBiasNativeDeltaPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in all_foreground_pair_bias_keys
                }
            ),
            resolved,
        )
    if resolved == "temporal_all_foreground_pair_bias_native_delta":
        temporal_all_foreground_pair_bias_keys = {
            "block_size",
            "image_size",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "max_delta",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "content_dim",
            "pair_bias_hidden_dim",
            "pair_bias_symmetric",
            "pair_bias_max_abs",
            "pair_bias_directional_max_abs",
            "pair_bias_num_layers",
            "pair_bias_detach_static",
            "pair_bias_content_norm",
        }
        return (
            TemporalAllForegroundPairBiasNativeDeltaPrior(
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key in temporal_all_foreground_pair_bias_keys
                }
            ),
            resolved,
        )
    if resolved in {
        "free_collision",
        "free_collision_no_scale_content",
        "relative_position_native_delta_no_scale_content",
    }:
        collision_keys = {
            "block_size",
            "image_size",
            "edge_dim",
            "hidden_dim",
            "n_head",
            "n_layer",
            "dropout",
            "dt",
            "fixed_scale_value",
            "environment_grid_size",
            "environment_enabled",
            "cdim",
            "content_dim",
            "content_embed_dim",
            "std_min_px",
            "std_init_px",
            "std_max_px",
            "velocity_smoother_type",
            "velocity_smoother_mode",
            "velocity_smoother_d_model",
            "velocity_smoother_d_state",
            "velocity_smoother_n_layers",
            "velocity_smoother_dropout",
            "velocity_smoother_residual_init",
            "velocity_smoother_fir_window",
            "collision_transition_mode",
            "collision_bounded_residual_use_eta",
            "collision_bounded_residual_eta_mode",
            "collision_bounded_residual_eta_min_px",
            "collision_bounded_residual_eta_max_px",
            "collision_bounded_residual_eta_init_px",
            "collision_use_scale_features",
            "collision_use_content_features",
            "collision_use_velocity_features",
            "max_delta",
        }
        collision_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in collision_keys
        }
        if resolved == "free_collision_no_scale_content":
            collision_kwargs.update(
                {
                    "collision_use_scale_features": False,
                    "collision_use_content_features": False,
                    "collision_use_velocity_features": True,
                    "collision_transition_mode": "velocity_increment",
                }
            )
        elif resolved == "relative_position_native_delta_no_scale_content":
            collision_kwargs.update(
                {
                    "collision_use_scale_features": False,
                    "collision_use_content_features": False,
                    "collision_use_velocity_features": False,
                    "collision_transition_mode": "position_delta",
                }
            )
        return (
            FreeCollisionPositionPrior(**collision_kwargs),
            resolved,
        )
    raise AssertionError(f"Unhandled resolved prior type: {resolved}")
