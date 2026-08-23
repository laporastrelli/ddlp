def stage6_position_model_kwargs(config):
    """Optional position-posterior/prior kwargs with legacy-safe defaults."""
    return {
        "dynamics_prior_type": config.get("dynamics_prior_type", "legacy"),
        "position_prior_type": config.get("position_prior_type"),
        "dataset_name": config.get("ds"),
        "num_static_frames": config.get("num_static_frames", 4),
        "dynamics_temporal_relative_bias": config.get(
            "dynamics_temporal_relative_bias", True
        ),
        "dynamics_particle_index_bias": config.get(
            "dynamics_particle_index_bias", False
        ),
        "dynamics_relation_dim": config.get("dynamics_relation_dim", 64),
        "dynamics_max_delta": config.get("dynamics_max_delta", 1.0),
        "dynamics_pair_bias_hidden_dim": config.get(
            "dynamics_pair_bias_hidden_dim", 64
        ),
        "dynamics_pair_bias_symmetric": config.get(
            "dynamics_pair_bias_symmetric", True
        ),
        "dynamics_pair_bias_max_abs": config.get(
            "dynamics_pair_bias_max_abs", 1.0
        ),
        "dynamics_pair_bias_num_layers": config.get(
            "dynamics_pair_bias_num_layers", 2
        ),
        "dynamics_pair_bias_detach_static": config.get(
            "dynamics_pair_bias_detach_static", True
        ),
        "dynamics_pair_bias_content_norm": config.get(
            "dynamics_pair_bias_content_norm", "layernorm"
        ),
        "dynamics_dt": config.get("dynamics_dt", 1.0),
        "dynamics_relation_aggregation": config.get(
            "dynamics_relation_aggregation",
            config.get("relation_aggregation", "gated_sum"),
        ),
        "dynamics_acceleration_bound_enabled": config.get(
            "dynamics_acceleration_bound_enabled", False
        ),
        "dynamics_max_acceleration_px": config.get(
            "dynamics_max_acceleration_px", 1.0
        ),
        "dynamics_environment_enabled": config.get(
            "dynamics_environment_enabled", True
        ),
        "dynamics_environment_grid_size": config.get(
            "dynamics_environment_grid_size", 8
        ),
        "velocity_smoother_type": config.get(
            "velocity_smoother_type", "none"
        ),
        "velocity_smoother_mode": config.get(
            "velocity_smoother_mode", "residual"
        ),
        "velocity_smoother_d_model": config.get(
            "velocity_smoother_d_model", 64
        ),
        "velocity_smoother_d_state": config.get(
            "velocity_smoother_d_state", 64
        ),
        "velocity_smoother_n_layers": config.get(
            "velocity_smoother_n_layers", 1
        ),
        "velocity_smoother_dropout": config.get(
            "velocity_smoother_dropout", 0.0
        ),
        "velocity_smoother_residual_init": config.get(
            "velocity_smoother_residual_init", 0.0
        ),
        "velocity_smoother_fir_window": config.get(
            "velocity_smoother_fir_window", 3
        ),
        "collision_transition_mode": config.get(
            "collision_transition_mode", "velocity_increment"
        ),
        "collision_bounded_residual_use_eta": config.get(
            "collision_bounded_residual_use_eta", True
        ),
        "collision_bounded_residual_eta_mode": config.get(
            "collision_bounded_residual_eta_mode", "learned_global"
        ),
        "collision_bounded_residual_eta_min_px": config.get(
            "collision_bounded_residual_eta_min_px", 0.0
        ),
        "collision_bounded_residual_eta_max_px": config.get(
            "collision_bounded_residual_eta_max_px", 3.0
        ),
        "collision_bounded_residual_eta_init_px": config.get(
            "collision_bounded_residual_eta_init_px", 1.0
        ),
        "collision_use_scale_features": config.get(
            "collision_use_scale_features", True
        ),
        "collision_use_content_features": config.get(
            "collision_use_content_features", True
        ),
        "collision_use_velocity_features": config.get(
            "collision_use_velocity_features", True
        ),
        "position_bound_loss_weight": config.get(
            "position_bound_loss_weight", 0.0
        ),
        "attribute_prior_type": config.get(
            "attribute_prior_type", "static_broadcast"
        ),
        "posterior_position_mode": config.get(
            "posterior_position_mode", "legacy"
        ),
        "posterior_logvar_parameterization": config.get(
            "posterior_logvar_parameterization", "unbounded"
        ),
        "posterior_std_min_px": config.get("posterior_std_min_px", 0.1),
        "posterior_std_init_px": config.get("posterior_std_init_px", 0.5),
        "posterior_std_max_px": config.get("posterior_std_max_px", 4.0),
        "tracking_position_source": config.get(
            "tracking_position_source", "sample"
        ),
        "background_mode": config.get("background_mode"),
        "prior_proposal_selection_method": config.get(
            "prior_proposal_selection_method"
        ),
    }


def proposal_context_indices_for_epoch(config, epoch, sequence_length=None):
    """Return proposal-context frame indices, or None for legacy first-frame init."""
    mode = str(config.get("proposal_context_mode", "none")).strip().lower()
    if mode in {"", "none", "off", "false", "disabled", "legacy", "first_frame"}:
        return None
    if mode not in {"strided", "strided_warmup"}:
        raise ValueError(f"Unknown proposal_context_mode: {mode}")

    if mode == "strided_warmup":
        until_epoch = config.get("proposal_context_until_epoch", None)
        if until_epoch is not None and int(epoch) >= int(until_epoch):
            return None

    stride = max(1, int(config.get("proposal_context_stride", 1)))
    num_frames = config.get("proposal_context_num_frames", None)
    if num_frames is not None:
        num_frames = max(1, int(num_frames))

    if sequence_length is not None:
        max_frame = int(sequence_length) - 1
    else:
        max_frame = int(config.get("timestep_horizon", 0))
    configured_max_frame = config.get("proposal_context_max_frame", None)
    if configured_max_frame is not None:
        max_frame = int(configured_max_frame)
    if sequence_length is not None:
        max_frame = min(max_frame, int(sequence_length) - 1)
    max_frame = max(0, max_frame)

    indices = list(range(0, max_frame + 1, stride))
    if num_frames is not None:
        indices = indices[:num_frames]
    if not indices:
        indices = [0]
    return indices


def proposal_context_diagnostics(
    config,
    epoch,
    *,
    sequence_length=None,
    use_tracking_encoder=None,
):
    indices = proposal_context_indices_for_epoch(
        config, epoch, sequence_length=sequence_length
    )
    mode = str(config.get("proposal_context_mode", "none")).strip().lower()
    aggregate = str(config.get("proposal_context_aggregate", "pool_nms"))
    validation = str(
        config.get("proposal_context_validation", "warn")
    ).strip().lower()
    if validation not in {"off", "warn", "strict"}:
        raise ValueError(
            "proposal_context_validation must be 'off', 'warn', or 'strict'"
        )
    requested = indices is not None
    consumed = requested and bool(use_tracking_encoder)
    if not requested:
        reason = "not_requested_for_epoch"
    elif use_tracking_encoder is None:
        reason = "encoder_branch_unknown"
    elif not use_tracking_encoder:
        reason = "framewise_encoder_ignores_context"
    else:
        reason = "consumed_by_tracking_encoder"
    if validation == "strict" and requested and not consumed:
        raise ValueError(
            "Proposal context was requested but cannot be consumed: "
            f"epoch={epoch}, mode={mode}, frames={indices}, reason={reason}"
        )
    return {
        "context_requested": requested,
        "context_consumed": consumed,
        "context_indices": [] if indices is None else indices,
        "encoder_branch": (
            "unknown"
            if use_tracking_encoder is None
            else ("tracking" if use_tracking_encoder else "framewise")
        ),
        "reason_not_consumed": None if consumed else reason,
        "mode": mode,
        "aggregate": aggregate,
        "validation": validation,
    }


def proposal_context_log_message(
    config,
    epoch,
    sequence_length=None,
    use_tracking_encoder=None,
):
    diagnostics = proposal_context_diagnostics(
        config,
        epoch,
        sequence_length=sequence_length,
        use_tracking_encoder=use_tracking_encoder,
    )
    return (
        "proposal context "
        f"requested={diagnostics['context_requested']}, "
        f"consumed={diagnostics['context_consumed']}, "
        f"mode={diagnostics['mode']}, "
        f"frames={diagnostics['context_indices']}, "
        f"aggregate={diagnostics['aggregate']}, "
        f"encoder={diagnostics['encoder_branch']}, "
        f"reason={diagnostics['reason_not_consumed']}, "
        f"validation={diagnostics['validation']}"
    )
