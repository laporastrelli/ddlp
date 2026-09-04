import torch

from models import ObjectDynamicsDLP
from utils.model_config import proposal_context_diagnostics


def _tiny_model(
    scale_mode,
    *,
    residual_init=0.0,
    content_mode="framewise_debug",
    background_mode="framewise_debug",
    num_static_frames=2,
    position_prior_type=None,
    attribute_prior_type="static_broadcast",
    use_depth=False,
    use_transparency=False,
):
    return ObjectDynamicsDLP(
        cdim=3,
        enc_channels=(8, 8, 16),
        prior_channels=(8, 8, 16),
        image_size=32,
        n_kp=1,
        patch_size=8,
        n_kp_enc=2,
        n_kp_prior=2,
        learned_feature_dim=3,
        bg_learned_feature_dim=3,
        anchor_s=0.25,
        timestep_horizon=3,
        num_static_frames=num_static_frames,
        pint_layers=1,
        pint_heads=1,
        pint_dim=16,
        filtering_heuristic="variance",
        use_depth=use_depth,
        use_transparency=use_transparency,
        use_scale=True,
        use_recentering=True,
        composition_mode="premult_alpha",
        content_mode=content_mode,
        background_mode=background_mode,
        scale_mode=scale_mode,
        scale_min=0.10,
        scale_max=0.35,
        proposal_type="full_image_heatmap",
        proposal_selection_method="variance_nms",
        n_proposal_candidates=4,
        proposal_scale_head_init=0.20,
        proposal_scale_residual_init=residual_init,
        dynamics_environment_enabled=False,
        position_prior_type=position_prior_type,
        attribute_prior_type=attribute_prior_type,
        attribute_dynamics_history_length=3,
    )


def test_static_and_framewise_proposal_scale_have_same_checkpoint_schema():
    torch.manual_seed(7)
    fixed = _tiny_model("proposal_local_head")
    torch.manual_seed(7)
    framewise = _tiny_model("proposal_local_head_framewise")

    fixed_state = fixed.state_dict()
    framewise_state = framewise.state_dict()
    assert fixed_state.keys() == framewise_state.keys()
    for key in fixed_state:
        assert fixed_state[key].shape == framewise_state[key].shape
        assert torch.equal(fixed_state[key], framewise_state[key])


def test_framewise_proposal_scale_backpropagates_to_reference_and_residual():
    torch.manual_seed(11)
    model = _tiny_model("proposal_local_head_framewise")
    video = torch.rand(1, 3, 3, 32, 32)

    output = model(
        video,
        deterministic=True,
        run_dynamics=False,
        use_tracking_encoder=False,
        num_static_frames=2,
    )
    assert output["mu_scale"].shape == (3, 2, 2)
    assert output["context_requested"] is False
    assert output["context_consumed"] is False
    assert output["encoder_branch"] == "framewise"

    output["mu_scale"].sum().backward()
    residual_grad = (
        model.fg_module.particle_attribute_enc.scale_xy_head.weight.grad
    )
    assert residual_grad is not None
    assert residual_grad.abs().sum() > 0

    reference_grad = sum(
        parameter.grad.abs().sum()
        for parameter in model.fg_module.proposal_module.scale_net.parameters()
        if parameter.grad is not None
    )
    assert reference_grad > 0


def test_framewise_attribute_ae_static_training_step():
    torch.manual_seed(17)
    model = _tiny_model("proposal_local_head_framewise")
    # calc_elbo_static expects timestep_horizon + 1 frames.
    video = torch.rand(1, 4, 3, 32, 32)
    output = model(
        video,
        deterministic=True,
        run_dynamics=False,
        use_tracking_encoder=False,
        num_static_frames=2,
    )
    losses = model.calc_elbo_static(
        video,
        output,
        beta_kl=0.05,
        recon_loss_type="mse",
    )
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["loss_rec"])
    assert torch.isfinite(losses["loss_kl_scale"])


def test_decode_helpers_preserve_only_framewise_attribute_variation():
    fixed = _tiny_model(
        "proposal_local_head",
        content_mode="burnin_mean",
        background_mode="burnin_mean",
    )
    framewise = _tiny_model("proposal_local_head_framewise")
    batch_size, steps, slots = 1, 3, 2
    features = torch.arange(18.0).view(batch_size * steps, slots, 3)
    scales = torch.arange(12.0).view(batch_size * steps, slots, 2)
    backgrounds = torch.arange(9.0).view(batch_size * steps, 3)

    fixed_features, fixed_feature_static = fixed._build_decode_features(
        features, features, batch_size, steps, num_static_frames=2
    )
    frame_features, frame_feature_static = framewise._build_decode_features(
        features, features, batch_size, steps, num_static_frames=2
    )
    assert fixed_feature_static is not None
    assert torch.equal(frame_features, features)
    assert frame_feature_static is None
    assert fixed_features.view(batch_size, steps, slots, 3).var(dim=1).sum() == 0

    fixed_scales, fixed_scale_static = fixed._build_decode_scales(
        scales, scales, batch_size, steps, num_static_frames=2
    )
    frame_scales, frame_scale_static = framewise._build_decode_scales(
        scales, scales, batch_size, steps, num_static_frames=2
    )
    assert fixed_scale_static is not None
    assert torch.equal(frame_scales, scales)
    assert frame_scale_static is None
    assert fixed_scales.view(batch_size, steps, slots, 2).var(dim=1).sum() == 0

    fixed_bg, fixed_bg_static = fixed._build_decode_background(
        backgrounds, batch_size, steps, num_static_frames=2
    )
    frame_bg, frame_bg_static = framewise._build_decode_background(
        backgrounds, batch_size, steps, num_static_frames=2
    )
    assert fixed_bg_static is not None
    assert torch.equal(frame_bg, backgrounds)
    assert frame_bg_static is None
    assert fixed_bg.view(batch_size, steps, 3).var(dim=1).sum() == 0


def test_static_scale_resolver_reuses_decode_scale_and_configured_burnin():
    static_model = _tiny_model(
        "burnin_mean",
        num_static_frames=2,
    )
    framewise_model = _tiny_model(
        "framewise_debug",
        num_static_frames=2,
    )
    batch_size, steps, slots = 1, 3, 2
    scales = torch.arange(12.0).view(
        batch_size * steps, slots, 2
    )

    static_decode, static = static_model._build_decode_scales(
        scales,
        scales,
        batch_size,
        steps,
        static_model.num_static_frames,
    )
    resolved_static = static_model._resolve_static_scale_for_prior(
        static_decode,
        static,
        batch_size,
        steps,
        static_model.num_static_frames,
    )
    assert resolved_static is static
    assert torch.equal(
        static_decode.view(batch_size, steps, slots, 2),
        static[:, None].expand(-1, steps, -1, -1),
    )

    framewise_decode, framewise_static = (
        framewise_model._build_decode_scales(
            scales,
            scales,
            batch_size,
            steps,
            framewise_model.num_static_frames,
        )
    )
    resolved_framewise = (
        framewise_model._resolve_static_scale_for_prior(
            framewise_decode,
            framewise_static,
            batch_size,
            steps,
            framewise_model.num_static_frames,
        )
    )
    expected = scales.view(
        batch_size, steps, slots, 2
    )[:, :2].mean(dim=1)
    assert torch.equal(resolved_framewise, expected)


def test_object_dynamics_wires_static_scale_into_scale_conditioned_prior():
    torch.manual_seed(31)
    model = _tiny_model(
        "proposal_local_head",
        content_mode="burnin_mean",
        background_mode="burnin_mean",
        num_static_frames=2,
        position_prior_type="scale_conditioned_native_delta",
    )
    video = torch.rand(1, 3, 3, 32, 32)
    output = model(
        video,
        deterministic=True,
        use_tracking_encoder=False,
        run_dynamics=True,
    )
    assert model.position_prior_type == "scale_conditioned_native_delta"
    assert model.position_dyn_module.scale_min == 0.1
    assert model.position_dyn_module.scale_max == 0.35
    assert output["z_scale_static"].shape == (1, 2, 2)
    assert output["mu_dyn"].shape == (1, 2, 2, 2)
    expected_scale = model._scale_norm_from_logits(
        output["z_scale_static"]
    )
    assert torch.allclose(
        output["dynamics_diagnostics"]["scale_norm"],
        expected_scale,
    )


def test_object_dynamics_wires_burnin_content_into_scale_content_prior():
    torch.manual_seed(35)
    model = _tiny_model(
        "proposal_local_head",
        content_mode="burnin_mean",
        background_mode="burnin_mean",
        num_static_frames=2,
        position_prior_type="scale_content_conditioned_native_delta",
    )
    video = torch.rand(1, 3, 3, 32, 32)
    output = model(
        video,
        deterministic=True,
        use_tracking_encoder=False,
        run_dynamics=True,
    )
    expected_content = output["mu_features"].view(
        1, 3, 2, 3
    )[:, :2].mean(dim=1)
    assert (
        model.position_prior_type
        == "scale_content_conditioned_native_delta"
    )
    assert output["mu_dyn"].shape == (1, 2, 2, 2)
    assert torch.equal(
        output["dynamics_diagnostics"]["content_static"],
        expected_content,
    )


def test_object_dynamics_wires_position_velocity_native_delta_prior():
    torch.manual_seed(33)
    model = _tiny_model(
        "proposal_local_head_framewise",
        num_static_frames=2,
        position_prior_type="position_velocity_native_delta",
    )
    video = torch.rand(1, 3, 3, 32, 32)
    output = model(
        video,
        deterministic=True,
        use_tracking_encoder=False,
        run_dynamics=True,
    )

    assert model.position_prior_type == "position_velocity_native_delta"
    assert model.position_dyn_module.input_projection[0].in_features == 4
    assert output["mu_dyn"].shape == (1, 2, 2, 2)
    assert output["logvar_dyn"].shape == (1, 2, 2, 2)
    assert output["dynamics_diagnostics"]["velocity"].shape == (
        1,
        2,
        2,
        2,
    )
    assert output["dynamics_diagnostics"]["delta_velocity"].shape == (
        1,
        2,
        2,
        2,
    )


def test_object_dynamics_wires_static_attributes_into_pair_bias_priors():
    video = torch.rand(1, 3, 3, 32, 32)
    for prior_type, expects_content in (
        ("scale_pair_bias_native_delta", False),
        ("scale_content_pair_bias_native_delta", True),
    ):
        torch.manual_seed(36)
        model = _tiny_model(
            "proposal_local_head",
            content_mode="burnin_mean",
            background_mode="burnin_mean",
            num_static_frames=2,
            position_prior_type=prior_type,
        )
        output = model(
            video,
            deterministic=True,
            use_tracking_encoder=False,
            run_dynamics=True,
        )
        diagnostics = output["dynamics_diagnostics"]
        assert model.position_prior_type == prior_type
        assert output["mu_dyn"].shape == (1, 2, 2, 2)
        assert diagnostics["pair_attention_bias"].shape == (
            1,
            1,
            2,
            2,
        )
        # The adapter starts as an exact q-only prior.
        assert torch.count_nonzero(
            diagnostics["pair_attention_bias"]
        ) == 0
        assert (
            "content_static" in diagnostics
        ) is expects_content


def test_object_dynamics_builds_all_foreground_pair_bias_attributes():
    torch.manual_seed(38)
    video = torch.rand(1, 3, 3, 32, 32)
    model = _tiny_model(
        "proposal_local_head",
        content_mode="framewise_debug",
        background_mode="framewise_debug",
        num_static_frames=2,
        position_prior_type="all_foreground_pair_bias_native_delta",
        use_depth=True,
        use_transparency=True,
    )
    output = model(
        video,
        deterministic=True,
        use_tracking_encoder=False,
        run_dynamics=True,
    )
    diagnostics = output["dynamics_diagnostics"]
    attributes = diagnostics["pair_attributes_static"]
    assert attributes.shape == (1, 2, 7)
    assert diagnostics["pair_attention_bias"].shape == (1, 1, 2, 2)
    assert attributes[..., :2].abs().max() <= 1.0
    assert attributes[..., -2:].abs().max() <= 1.0
    assert torch.count_nonzero(diagnostics["pair_attention_bias"]) == 0


def test_object_dynamics_builds_and_rolls_out_temporal_pair_bias_attributes():
    torch.manual_seed(39)
    video = torch.rand(1, 3, 3, 32, 32)
    model = _tiny_model(
        "proposal_local_head",
        content_mode="framewise_debug",
        background_mode="framewise_debug",
        num_static_frames=2,
        position_prior_type=(
            "temporal_all_foreground_pair_bias_native_delta"
        ),
        attribute_prior_type="all_native",
        use_depth=True,
        use_transparency=True,
    )
    output = model(
        video,
        deterministic=True,
        use_tracking_encoder=False,
        run_dynamics=True,
    )
    diagnostics = output["dynamics_diagnostics"]
    attributes = diagnostics["pair_attributes_history"]
    assert attributes.shape == (1, 2, 2, 7)
    assert diagnostics["pair_attention_bias"].shape == (
        1,
        1,
        2,
        2,
        2,
        2,
    )
    assert attributes[..., :2].abs().max() <= 1.0
    assert attributes[..., -2:].abs().max() <= 1.0

    model.eval()
    prediction, latents = model.sample(
        video,
        cond_steps=2,
        num_steps=1,
        deterministic=True,
        return_z=True,
    )
    assert prediction.shape == video.shape
    assert latents["z_pos"].shape == (1, 3, 2, 2)
    assert latents["z_scale"].shape == (1, 3, 2, 2)
    assert latents["z_obj_on"].shape == (1, 3, 2)
    assert latents["z_depth"].shape == (1, 3, 2, 1)


def test_scale_conditioned_rollout_reuses_static_scale_for_future_decode():
    torch.manual_seed(37)
    model = _tiny_model(
        "proposal_local_head",
        content_mode="burnin_mean",
        background_mode="burnin_mean",
        num_static_frames=2,
        position_prior_type="scale_conditioned_native_delta",
    ).eval()
    video = torch.rand(1, 3, 3, 32, 32)
    prediction, latents = model.sample(
        video,
        cond_steps=2,
        num_steps=1,
        deterministic=True,
        return_z=True,
    )
    assert prediction.shape == video.shape
    assert latents["z_scale"].shape == (1, 3, 2, 2)
    assert (
        latents["z_scale"].var(dim=1, unbiased=False).max()
        == 0
    )


def test_scale_content_rollout_accepts_static_content_conditioning():
    torch.manual_seed(39)
    model = _tiny_model(
        "proposal_local_head",
        content_mode="burnin_mean",
        background_mode="burnin_mean",
        num_static_frames=2,
        position_prior_type="scale_content_conditioned_native_delta",
    ).eval()
    video = torch.rand(1, 3, 3, 32, 32)
    prediction, latents = model.sample(
        video,
        cond_steps=2,
        num_steps=1,
        deterministic=True,
        return_z=True,
    )
    assert prediction.shape == video.shape
    assert latents["z_features"].shape == (1, 3, 2, 3)
    assert torch.equal(
        latents["z_features"][:, -1],
        latents["z_features"][:, :2].mean(dim=1),
    )


def test_context_diagnostics_report_ignored_framewise_context():
    config = {
        "proposal_context_mode": "strided_warmup",
        "proposal_context_until_epoch": 20,
        "proposal_context_stride": 6,
        "proposal_context_num_frames": 5,
        "proposal_context_max_frame": 30,
        "proposal_context_validation": "warn",
    }
    diagnostics = proposal_context_diagnostics(
        config,
        0,
        sequence_length=31,
        use_tracking_encoder=False,
    )
    assert diagnostics["context_requested"] is True
    assert diagnostics["context_consumed"] is False
    assert diagnostics["context_indices"] == [0, 6, 12, 18, 24]
    assert diagnostics["encoder_branch"] == "framewise"
    assert diagnostics["reason_not_consumed"] == "framewise_encoder_ignores_context"


def test_strict_context_validation_rejects_an_ignored_context():
    config = {
        "proposal_context_mode": "strided",
        "proposal_context_stride": 2,
        "proposal_context_validation": "strict",
    }
    try:
        proposal_context_diagnostics(
            config,
            0,
            sequence_length=5,
            use_tracking_encoder=False,
        )
    except ValueError as error:
        assert "requested but cannot be consumed" in str(error)
    else:
        raise AssertionError("strict validation accepted an ignored context")
