def stage6_position_model_kwargs(config):
    """Optional position-posterior/prior kwargs with legacy-safe defaults."""
    return {
        "dynamics_prior_type": config.get("dynamics_prior_type", "legacy"),
        "position_prior_type": config.get("position_prior_type"),
        "dataset_name": config.get("ds"),
        "dynamics_temporal_relative_bias": config.get(
            "dynamics_temporal_relative_bias", True
        ),
        "dynamics_particle_index_bias": config.get(
            "dynamics_particle_index_bias", False
        ),
        "dynamics_relation_dim": config.get("dynamics_relation_dim", 64),
        "dynamics_max_delta": config.get("dynamics_max_delta", 1.0),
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
    }
