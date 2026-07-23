import torch

from models import ObjectDynamicsDLP
from utils.model_config import proposal_context_diagnostics


def _tiny_model(
    scale_mode,
    *,
    residual_init=0.0,
    content_mode="framewise_debug",
    background_mode="framewise_debug",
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
        pint_layers=1,
        pint_heads=1,
        pint_dim=16,
        filtering_heuristic="variance",
        use_depth=False,
        use_transparency=False,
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
