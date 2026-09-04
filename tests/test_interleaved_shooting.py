from copy import deepcopy

import pytest
import torch

from experiments.generate_sparse_ms_configs import (
    _native_42_control_config,
    _refinement_config,
    _training_config,
)
from models import ObjectDynamicsDLP
from utils.loss_functions import calc_reconstruction_loss
from utils.interleaved_shooting import (
    A_SHOOTING_FIELDS,
    B_DYNAMIC_SHOOTING_FIELDS,
    G_POSITION_SHOOTING_FIELDS,
    V2_POSITION_SHOOTING_FIELDS,
    _position_only_states,
    enumerate_prior_block_placements,
    sample_random_prior_block_schedule,
    shooting_anchor_indices,
    shooting_frame_masks,
    interleaved_forward_and_loss,
    shooting_activation_fraction,
    stratified_shooting_batch_mask,
    validate_interleaved_config,
)


def _config(**overrides):
    config = {
        "probabilistic_regime": "interleaved",
        "train_sequence_length": 42,
        "cond_steps": 10,
        "timestep_horizon": 10,
        "shooting_anchor_spacing": 8,
        "shooting_anchor_posterior": "filtering",
        "shooting_sample_mode": "rsample",
        "shooting_anchor_tracking_seed": "predictive_prior_mean",
        "shooting_detach_tracking_seed": True,
        "shooting_bptt_mode": "within_segment",
        "shooting_loss_normalization": "per_frame",
        "shooting_anchor_kl_multiplier": 1.0,
        "shooting_state_fields": list(A_SHOOTING_FIELDS),
        "resolved_position_prior_type": "legacy",
        "recon_loss_type": "mse",
        "latent_overshooting_enabled": False,
    }
    config.update(overrides)
    return config


def _random_config(**overrides):
    config = {
        "probabilistic_regime": "interleaved",
        "shooting_schedule_mode": "random_prior_blocks",
        "train_sequence_length": 11,
        "cond_steps": 10,
        "timestep_horizon": 10,
        "num_static_frames": 4,
        "shooting_block_lengths": [2, 3],
        "shooting_num_blocks": [1, 2],
        "shooting_num_blocks_prob": [0.5, 0.5],
        "shooting_min_posterior_gap": 1,
        "shooting_terminal_posterior": True,
        "shooting_schedule_scope": "batch",
        "shooting_state_fields": list(A_SHOOTING_FIELDS),
        "resolved_position_prior_type": "legacy",
        "recon_loss_type": "mse",
        "latent_overshooting_enabled": False,
        "seed": 0,
    }
    config.update(overrides)
    return config


def _v2_random_config(*, position_only=False, activation="abrupt", **overrides):
    config = _random_config(
        shooting_objective_version=2,
        resolved_position_prior_type="position_only_native_delta",
        attribute_prior_type="all_native",
        use_scale=True,
        use_depth=False,
        use_transparency=False,
        shooting_state_fields=list(
            V2_POSITION_SHOOTING_FIELDS
            if position_only
            else B_DYNAMIC_SHOOTING_FIELDS
        ),
        shooting_attribute_source=("posterior" if position_only else "prior"),
        shooting_attribute_kl_scope=(
            "all_dynamic_frames" if position_only else "posterior_anchors"
        ),
        shooting_prior_frame_tracking_seed="predictive_prior_mean",
        shooting_reentry_anchor_tracking_seed="predictive_prior_mean",
        shooting_consecutive_anchor_tracking_seed="previous_posterior",
        shooting_reconstruction_normalization="fixed_sequence_length",
        shooting_apply_dynamic_discount=True,
        shooting_anchor_kl_normalization="discounted_anchor_mean",
        shooting_position_bound_loss=True,
        shooting_empty_schedule_matches_native=True,
        shooting_activation_mode=activation,
        shooting_activation_start_epoch=15,
        shooting_activation_full_epoch=35,
        position_bound_loss_weight=0.01,
    )
    config.pop("shooting_anchor_tracking_seed", None)
    if position_only:
        config.update(
            {
                "shooting_attribute_stop_gradient": (
                    "prior_frame_reconstruction_only"
                ),
                "shooting_attribute_history_source": "posterior",
                "shooting_attribute_position_conditioning": "hybrid",
            }
        )
    config.update(overrides)
    return config


def test_v2_factorial_config_resolves_scope_and_tracking_policies():
    full = validate_interleaved_config(_v2_random_config())
    position = validate_interleaved_config(
        _v2_random_config(position_only=True)
    )
    assert full["shooting_latent_scope"] == "full_state"
    assert full["shooting_attribute_kl_scope"] == "posterior_anchors"
    assert position["shooting_latent_scope"] == "position_only"
    assert position["shooting_attribute_kl_scope"] == "all_dynamic_frames"
    assert (
        position["shooting_consecutive_anchor_tracking_seed"]
        == "previous_posterior"
    )


@pytest.mark.parametrize(
    "epoch,expected",
    [(14, 0.0), (15, 0.0), (20, 0.25), (25, 0.5), (30, 0.75), (35, 1.0), (60, 1.0)],
)
def test_gentle_activation_fraction(epoch, expected):
    resolved = validate_interleaved_config(
        _v2_random_config(activation="stratified_linear")
    )
    assert shooting_activation_fraction(resolved, epoch) == expected


def test_stratified_mask_has_exact_evenly_distributed_count():
    mask = stratified_shooting_batch_mask(11, 0.5)
    assert sum(mask) == 6
    selected = [index for index, active in enumerate(mask) if active]
    assert max(b - a for a, b in zip(selected, selected[1:])) <= 2
    assert stratified_shooting_batch_mask(5, 0.0) == (False,) * 5
    assert stratified_shooting_batch_mask(5, 1.0) == (True,) * 5


def test_position_only_state_detaches_only_decode_attributes():
    def value(*shape):
        return torch.randn(*shape, requires_grad=True)

    anchor_output = {
        "mu_q": value(1, 2, 2),
        "z": value(1, 2, 2),
        "z_scale_decode": value(1, 2, 2),
        "obj_on": value(1, 2),
        "z_depth": value(1, 2, 1),
        "z_features": value(1, 2, 3),
        "z_bg": value(1, 3),
    }
    rollout_position = value(1, 1, 2, 2)
    history, decoded = _position_only_states(
        anchor_output, rollout_position
    )
    assert history.position is rollout_position
    assert decoded.position is rollout_position
    for name in ("scale", "presence", "depth", "content", "background"):
        assert getattr(history, name).requires_grad
        assert not getattr(decoded, name).requires_grad
    reconstruction_proxy = decoded.position.sum()
    for name in ("scale", "presence", "depth", "content", "background"):
        reconstruction_proxy = reconstruction_proxy + getattr(
            decoded, name
        ).sum()
    position_grad, scale_grad, content_grad = torch.autograd.grad(
        reconstruction_proxy,
        (
            rollout_position,
            anchor_output["z_scale_decode"],
            anchor_output["z_features"],
        ),
        allow_unused=True,
    )
    assert position_grad is not None
    assert scale_grad is None
    assert content_grad is None


@pytest.mark.parametrize("spacing", [2, 3, 4, 8, 16, 32])
def test_anchor_schedule_starts_at_context_boundary(spacing):
    anchors = shooting_anchor_indices(42, 10, spacing)
    assert anchors[0] == 10
    assert anchors == tuple(range(10, 42, spacing))


def test_masks_partition_sequence_without_overlap():
    masks = shooting_frame_masks(42, 10, 8)
    stacked = sum(mask.to(dtype=int) for mask in masks.values())
    assert stacked.tolist() == [1] * 42
    assert masks["context"].sum().item() == 10
    assert masks["anchor"].nonzero().flatten().tolist() == [10, 18, 26, 34]
    assert masks["prior_generated"].sum().item() == 28


def test_config_derives_boundaries_and_stage():
    resolved = validate_interleaved_config(_config())
    assert resolved["training_stage"] == "sparse_variational_multiple_shooting"
    assert resolved["future_frames"] == 32
    assert resolved["shooting_state_fields"] == A_SHOOTING_FIELDS


def test_factorized_g_only_shoots_position():
    resolved = validate_interleaved_config(
        _config(
            resolved_position_prior_type="position_only_native_delta",
            shooting_state_fields=list(G_POSITION_SHOOTING_FIELDS),
        )
    )
    assert resolved["shooting_state_fields"] == G_POSITION_SHOOTING_FIELDS


def test_random_config_resolves_six_frame_mask_domain_and_terminal_anchor():
    resolved = validate_interleaved_config(_random_config())
    assert resolved["shooting_schedule_mode"] == "random_prior_blocks"
    assert resolved["shooting_dynamic_start"] == 4
    assert resolved["shooting_dynamic_stop"] == 10
    assert resolved["shooting_terminal_index"] == 10
    assert resolved["shooting_block_lengths"] == (2, 3)
    assert resolved["shooting_num_blocks"] == (1, 2)
    assert resolved["shooting_num_blocks_prob"] == (0.5, 0.5)
    assert "shooting_anchor_spacing" not in resolved


def test_random_config_rejects_fixed_anchor_spacing():
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_interleaved_config(
            _random_config(shooting_anchor_spacing=2)
        )


def test_random_schedule_is_reproducible_and_respects_block_constraints():
    resolved = validate_interleaved_config(_random_config())
    for schedule_seed in range(100):
        first = sample_random_prior_block_schedule(
            resolved, schedule_seed=schedule_seed
        )
        second = sample_random_prior_block_schedule(
            resolved, schedule_seed=schedule_seed
        )
        assert first == second
        assert first["num_blocks"] in {1, 2}
        assert set(first["block_lengths"]).issubset({2, 3})
        assert set(first["prior_indices"]).issubset(set(range(4, 10)))
        assert 10 not in first["prior_indices"]
        blocks = first["blocks"]
        for previous, following in zip(blocks, blocks[1:]):
            assert following[0] - (previous[0] + previous[1]) >= 1


def test_random_schedule_num_block_probability_is_empirically_balanced():
    resolved = validate_interleaved_config(_random_config())
    draws = [
        sample_random_prior_block_schedule(
            resolved, schedule_seed=schedule_seed
        )["num_blocks"]
        for schedule_seed in range(2000)
    ]
    fraction_two = sum(value == 2 for value in draws) / len(draws)
    assert 0.45 < fraction_two < 0.55


def test_prior_block_enumerator_enforces_posterior_gap():
    placements = enumerate_prior_block_placements(
        4, 10, (2, 2), min_posterior_gap=1
    )
    assert placements
    assert all(
        second[0] >= first[0] + first[1] + 1
        for placement in placements
        for first, second in zip(placement, placement[1:])
    )


@pytest.mark.parametrize(
    "redundant_key",
    [
        "training_stage",
        "shooting_enabled",
        "shooting_future_frames",
        "shooting_context_frames",
        "shooting_anchor_start",
    ],
)
def test_redundant_interleaved_keys_are_rejected(redundant_key):
    with pytest.raises(ValueError, match="redundant"):
        validate_interleaved_config(_config(**{redundant_key: True}))


def _manifest():
    return {
        "training_budget": {
            "train_sequence_length": 42,
            "train_steps_per_epoch": 3683,
            "batch_size": 32,
            "gradient_accumulation_steps": 1,
            "effective_batch_size": 32,
        },
        "refinement_budget": {"num_epochs": 20, "max_train_steps": 20000},
    }


def test_g_training_factory_preserves_deterministic_ae_warm_start():
    base = {
        "load_model": True,
        "pretrained_path": "/tmp/deterministic-ae.pth",
        "checkpoint_load_mode": "weights_only",
        "training_stage": "native_ddlp",
    }
    spec = {
        "training_num_epochs": 75,
        "training_initialization": "deterministic_autoencoder",
        "shooting_state_fields": ["position"],
    }
    config = _training_config(
        deepcopy(base), _manifest(), "G_absolute_position", spec, 8, 2
    )
    assert config["load_model"] is True
    assert config["pretrained_path"] == "/tmp/deterministic-ae.pth"
    assert config["checkpoint_load_mode"] == "weights_only"
    assert "training_stage" not in config
    assert "shooting_enabled" not in config
    assert "shooting_future_frames" not in config
    assert config["batch_size"] == 32
    assert config["gradient_accumulation_steps"] == 1
    assert config["effective_batch_size"] == 32


def test_refinement_factory_resets_optimizer_and_uses_configured_lr():
    spec = {
        "refinement_checkpoint": "/tmp/native-best-lpips.pth",
        "refinement_lr": 2.0e-5,
        "shooting_state_fields": ["position"],
    }
    config = _refinement_config(
        {}, _manifest(), "G_absolute_position", spec, 16, 1
    )
    assert config["checkpoint_load_mode"] == "weights_only"
    assert config["pretrained_path"] == spec["refinement_checkpoint"]
    assert config["lr"] == spec["refinement_lr"]
    assert config["max_train_steps"] == 20000
    assert config["reset_posterior_logvar_on_load"] is False
    assert config["ignore_incompatible_checkpoint_shapes"] is False


def test_refinement_factory_allows_model_specific_full_epoch_budget():
    spec = {
        "refinement_checkpoint": "/tmp/native-best-lpips.pth",
        "refinement_lr": 2.0e-5,
        "refinement_max_train_steps": None,
        "shooting_state_fields": ["position"],
    }
    config = _refinement_config(
        {}, _manifest(), "G_absolute_position", spec, 16, 1
    )
    assert config["num_epochs"] == 20
    assert config["max_train_steps"] is None


def test_native_control_uses_same_42_frame_budget_without_shooting_keys():
    spec = {
        "training_num_epochs": 150,
        "training_initialization": "scratch",
        "shooting_state_fields": list(A_SHOOTING_FIELDS),
    }
    config = _native_42_control_config(
        {}, _manifest(), "A", spec, seed=0
    )
    assert config["probabilistic_regime"] == "native"
    assert config["timestep_horizon"] == 41
    assert config["train_sequence_length"] == 42
    assert not any(key.startswith("shooting_") for key in config)


def _tiny_model(
    position_prior_type,
    attribute_prior_type="static_broadcast",
    *,
    timestep_horizon=3,
    framewise_attributes=False,
):
    factorized = position_prior_type != "legacy"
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
        timestep_horizon=timestep_horizon,
        num_static_frames=2,
        pint_layers=1,
        pint_heads=1,
        pint_dim=16,
        filtering_heuristic="variance",
        use_depth=not factorized,
        use_transparency=not factorized,
        use_scale=True,
        use_recentering=True,
        composition_mode="premult_alpha",
        content_mode=(
            "framewise_debug"
            if framewise_attributes or not factorized
            else "burnin_mean"
        ),
        background_mode=(
            "framewise_debug"
            if framewise_attributes or not factorized
            else "burnin_mean"
        ),
        scale_mode=(
            "framewise_debug"
            if framewise_attributes or not factorized
            else "burnin_mean"
        ),
        scale_min=0.10,
        scale_max=0.35,
        proposal_type="full_image_heatmap",
        proposal_selection_method="variance_nms",
        n_proposal_candidates=4,
        dynamics_environment_enabled=False,
        position_prior_type=(
            "position_only_native_delta" if factorized else None
        ),
        attribute_prior_type=attribute_prior_type,
        position_bound_loss_weight=0.01,
    )


def _run_v2(model, video, resolved, *, shooting_active, discount):
    return interleaved_forward_and_loss(
        model,
        video,
        resolved_config=resolved,
        schedule_seed=13,
        shooting_active=shooting_active,
        deterministic=True,
        warmup=False,
        noisy=False,
        train_enc_prior=True,
        num_static_frames=2,
        apply_bg_shuffle=False,
        offset_scale=1.0,
        beta_kl=0.1,
        beta_dyn=0.1,
        beta_rec=1.0,
        beta_dyn_rec=1.0,
        kl_balance=0.001,
        recon_loss_type="mse",
        recon_loss_func=None,
        dynamic_discount=discount,
    )


@pytest.mark.parametrize("position_only", [False, True])
def test_v2_random_blocks_use_required_kl_scope_tracking_and_normalization(
    position_only,
):
    torch.manual_seed(41)
    model = _tiny_model(
        "position_only_native_delta",
        attribute_prior_type="all_native",
        timestep_horizon=5,
        framewise_attributes=True,
    ).eval()
    one_frame_refinement = []
    original_forward = model.forward

    def recording_forward(x, *args, **kwargs):
        if x.shape[1] == 1:
            one_frame_refinement.append(
                bool(kwargs.get("continuation_refinement_iter", True))
            )
        return original_forward(x, *args, **kwargs)

    model.forward = recording_forward
    video = torch.rand(1, 6, 3, 32, 32)
    resolved = validate_interleaved_config(
        _v2_random_config(
            position_only=position_only,
            train_sequence_length=6,
            cond_steps=5,
            timestep_horizon=5,
            num_static_frames=2,
            shooting_block_lengths=[2],
            shooting_num_blocks=[1],
            shooting_num_blocks_prob=[1.0],
        )
    )
    discount = torch.tensor([1.0, 0.75, 0.5, 0.25])
    output, losses = _run_v2(
        model,
        video,
        resolved,
        shooting_active=True,
        discount=discount,
    )
    prior = set(output["shooting_prior_indices"])
    anchors = set(output["shooting_anchor_indices"])
    assert prior | anchors == set(range(2, 6))
    assert prior.isdisjoint(anchors)
    assert 5 in anchors
    assert losses["shooting_reconstruction_denominator"].item() == 6
    assert torch.allclose(
        losses["shooting_dynamic_discount_sum"], discount.sum()
    )
    rec_per_frame = calc_reconstruction_loss(
        video.flatten(0, 1),
        output["shooting_full_rec"].flatten(0, 1),
        loss_type="mse",
        reduction="none",
    ).view(1, 6)
    expected_rec = (
        rec_per_frame[:, :2].sum()
        + (rec_per_frame[:, 2:] * discount).sum()
    ) / 6.0
    assert torch.allclose(losses["loss_rec"], expected_rec)
    expected_attr_frames = 4 if position_only else len(anchors)
    assert losses["shooting_num_attribute_kl_frames"].item() == expected_attr_frames
    assert losses["shooting_num_position_kl_frames"].item() == len(anchors)
    assert len(output["shooting_shadow_posterior_indices"]) == (
        len(prior) if position_only else 0
    )
    encoded_dynamic_indices = (
        list(range(2, 6))
        if position_only
        else output["shooting_anchor_indices"]
    )
    expected_refinement = [
        index in prior or index - 1 in prior
        for index in encoded_dynamic_indices
    ]
    assert one_frame_refinement == expected_refinement
    previous_was_prior = False
    for time_index in range(2, 6):
        source = output["shooting_tracking_seed_sources"].get(time_index)
        if time_index in prior or previous_was_prior:
            if source is not None:
                assert source == "predictive_prior_mean"
                assert torch.equal(
                    output["shooting_tracking_seeds"][time_index],
                    output["shooting_position_prior_means"][time_index],
                )
        else:
            assert source == "previous_posterior"
        previous_was_prior = time_index in prior
    losses["loss"].backward()
    assert any(
        parameter.grad is not None
        for parameter in model.position_dyn_module.parameters()
    )
    assert any(
        parameter.grad is not None
        for parameter in model.attribute_dyn_module.parameters()
    )


def test_v2_empty_schedule_matches_native_b_objective():
    torch.manual_seed(43)
    model = _tiny_model(
        "position_only_native_delta",
        attribute_prior_type="all_native",
        timestep_horizon=5,
        framewise_attributes=True,
    ).eval()
    video = torch.rand(1, 6, 3, 32, 32)
    discount = torch.tensor([1.0, 0.75, 0.5, 0.25])
    resolved = validate_interleaved_config(
        _v2_random_config(
            activation="none",
            train_sequence_length=6,
            cond_steps=5,
            timestep_horizon=5,
            num_static_frames=2,
            shooting_block_lengths=[2],
            shooting_num_blocks=[1],
            shooting_num_blocks_prob=[1.0],
        )
    )
    with torch.no_grad():
        native_output = model(
            video,
            x_prior=video,
            deterministic=True,
            forward_dyn=True,
            run_dynamics=True,
            num_static_frames=2,
            use_tracking_encoder=True,
        )
        native_losses = model.calc_elbo(
            video,
            native_output,
            warmup=False,
            beta_kl=0.1,
            beta_dyn=0.1,
            beta_rec=1.0,
            kl_balance=0.001,
            dynamic_discount=discount,
            recon_loss_type="mse",
            recon_loss_func=None,
            beta_dyn_rec=1.0,
            num_static=2,
            noisy=False,
        )
        output, losses = _run_v2(
            model,
            video,
            resolved,
            shooting_active=False,
            discount=discount,
        )
    assert output["shooting_prior_indices"] == []
    assert output["shooting_anchor_indices"] == [2, 3, 4, 5]
    assert set(output["shooting_tracking_seed_sources"].values()) == {
        "previous_posterior"
    }
    for key in (
        "loss_rec",
        "kl",
        "kl_dyn_position",
        "kl_dyn_attributes",
        "kl_dyn",
        "loss_position_bound",
        "loss",
    ):
        assert torch.allclose(
            losses[key], native_losses[key], atol=2e-5, rtol=2e-5
        ), key


@pytest.mark.parametrize(
    "position_prior_type,attribute_prior_type,state_fields",
    [
        ("legacy", "static_broadcast", list(A_SHOOTING_FIELDS)),
        (
            "position_only_native_delta",
            "static_broadcast",
            list(G_POSITION_SHOOTING_FIELDS),
        ),
        (
            "position_only_native_delta",
            "all_native",
            list(B_DYNAMIC_SHOOTING_FIELDS),
        ),
    ],
)
def test_tiny_model_random_blocks_forward_and_backward(
    position_prior_type, attribute_prior_type, state_fields
):
    torch.manual_seed(31)
    model = _tiny_model(
        position_prior_type,
        attribute_prior_type=attribute_prior_type,
        timestep_horizon=5,
    )
    encoded_sequence_lengths = []
    original_forward = model.forward

    def recording_forward(x, *args, **kwargs):
        encoded_sequence_lengths.append(x.shape[1])
        return original_forward(x, *args, **kwargs)

    model.forward = recording_forward
    video = torch.rand(1, 6, 3, 32, 32)
    resolved = validate_interleaved_config(
        {
            "probabilistic_regime": "interleaved",
            "shooting_schedule_mode": "random_prior_blocks",
            "train_sequence_length": 6,
            "cond_steps": 5,
            "timestep_horizon": 5,
            "num_static_frames": 2,
            "shooting_block_lengths": [2],
            "shooting_num_blocks": [1],
            "shooting_num_blocks_prob": [1.0],
            "shooting_min_posterior_gap": 1,
            "shooting_terminal_posterior": True,
            "shooting_schedule_scope": "batch",
            "shooting_state_fields": state_fields,
            "resolved_position_prior_type": position_prior_type,
            "attribute_prior_type": attribute_prior_type,
            "use_depth": position_prior_type == "legacy",
            "use_transparency": position_prior_type == "legacy",
            "use_scale": True,
            "recon_loss_type": "mse",
        }
    )
    output, losses = interleaved_forward_and_loss(
        model,
        video,
        resolved_config=resolved,
        schedule_seed=13,
        deterministic=True,
        warmup=False,
        noisy=False,
        train_enc_prior=True,
        num_static_frames=2,
        apply_bg_shuffle=False,
        offset_scale=1.0,
        beta_kl=0.1,
        beta_dyn=0.1,
        beta_rec=1.0,
        beta_dyn_rec=1.0,
        kl_balance=0.001,
        recon_loss_type="mse",
        recon_loss_func=None,
        dynamic_discount=torch.ones(5),
    )
    assert output["shooting_full_rec"].shape == video.shape
    assert len(output["shooting_prior_indices"]) == 2
    assert set(output["shooting_prior_indices"]).issubset({2, 3, 4})
    assert output["shooting_anchor_indices"][-1] == 5
    # Only the static prefix and posterior dynamic frames are encoded.
    assert encoded_sequence_lengths == [2, 1, 1]
    assert losses["shooting_num_blocks"].item() == 1
    assert losses["shooting_num_prior_frames"].item() == 2
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert any(
        parameter.grad is not None
        for parameter in model.get_parameters()
        if parameter.requires_grad
    )


@pytest.mark.parametrize(
    "position_prior_type,state_fields",
    [
        ("legacy", list(A_SHOOTING_FIELDS)),
        ("position_only_native_delta", list(G_POSITION_SHOOTING_FIELDS)),
    ],
)
def test_tiny_model_sparse_forward_and_backward(
    position_prior_type, state_fields
):
    torch.manual_seed(5)
    model = _tiny_model(position_prior_type)
    encoded_sequence_lengths = []
    original_forward = model.forward

    def recording_forward(x, *args, **kwargs):
        encoded_sequence_lengths.append(x.shape[1])
        return original_forward(x, *args, **kwargs)

    model.forward = recording_forward
    video = torch.rand(1, 6, 3, 32, 32)
    resolved = validate_interleaved_config(
        {
            "probabilistic_regime": "interleaved",
            "train_sequence_length": 6,
            "cond_steps": 3,
            "timestep_horizon": 3,
            "shooting_anchor_spacing": 2,
            "shooting_state_fields": state_fields,
            "resolved_position_prior_type": position_prior_type,
            "recon_loss_type": "mse",
        }
    )
    output, losses = interleaved_forward_and_loss(
        model,
        video,
        resolved_config=resolved,
        deterministic=True,
        warmup=False,
        noisy=False,
        train_enc_prior=True,
        num_static_frames=2,
        apply_bg_shuffle=False,
        offset_scale=1.0,
        beta_kl=0.1,
        beta_dyn=0.1,
        beta_rec=1.0,
        beta_dyn_rec=1.0,
        kl_balance=0.001,
        recon_loss_type="mse",
        recon_loss_func=None,
        dynamic_discount=torch.ones(3),
    )
    assert output["shooting_anchor_indices"] == [3, 5]
    assert output["shooting_full_rec"].shape == video.shape
    # Prefix 0:3 and anchor 5 are encoded; non-anchor frame 4 is not.
    assert encoded_sequence_lengths == [4, 1]
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert any(
        parameter.grad is not None
        for parameter in model.get_parameters()
        if parameter.requires_grad
    )


def test_legacy_elbo_matches_partition_mean_objective():
    torch.manual_seed(17)
    model = _tiny_model("legacy").eval()
    video = torch.rand(1, 4, 3, 32, 32)

    with torch.no_grad():
        output = model(
            video,
            deterministic=True,
            forward_dyn=True,
            num_static_frames=2,
        )
        common = {
            "warmup": False,
            "beta_kl": 0.1,
            "beta_dyn": 0.2,
            "beta_rec": 1.0,
            "kl_balance": 0.001,
            "recon_loss_type": "mse",
            "beta_dyn_rec": 1.0,
            "num_static": 2,
            "noisy": False,
        }
        losses = model.calc_elbo(
            video,
            output,
            dynamic_discount=torch.ones(2),
            **common,
        )
        doubled_discount_losses = model.calc_elbo(
            video,
            output,
            dynamic_discount=torch.full((2,), 2.0),
            **common,
        )

    rec_per_frame = calc_reconstruction_loss(
        video.flatten(0, 1),
        output["rec"],
        loss_type="mse",
        reduction="none",
    ).view(1, 4)
    assert torch.allclose(losses["loss_rec"], rec_per_frame.mean())
    assert torch.allclose(
        losses["kl_dyn"],
        doubled_discount_losses["kl_dyn"],
        atol=1e-5,
        rtol=1e-5,
    )
    expected = (
        common["beta_rec"] * losses["loss_rec"]
        + common["beta_kl"] * losses["kl"]
        + common["beta_dyn"] * losses["kl_dyn"]
        + losses["loss_proposal"]
    )
    assert torch.allclose(losses["loss"], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "attribute_prior_type,expected_static_frames",
    [
        ("static_broadcast", 4),
        ("all_native", 2),
    ],
)
def test_factorized_elbo_preserves_g_and_partition_scales_b(
    attribute_prior_type, expected_static_frames
):
    torch.manual_seed(23)
    model = _tiny_model(
        "position_only_native_delta",
        attribute_prior_type=attribute_prior_type,
    ).eval()
    video = torch.rand(1, 4, 3, 32, 32)
    static_frame_counts = []
    original_calc_elbo_static = model.calc_elbo_static

    def recording_calc_elbo_static(x, model_output, *args, **kwargs):
        static_frame_counts.append(x.shape[1])
        return original_calc_elbo_static(
            x, model_output, *args, **kwargs
        )

    model.calc_elbo_static = recording_calc_elbo_static
    discount = torch.tensor([1.0, 0.25])
    beta_dyn_rec = 0.25
    common = {
        "warmup": False,
        "beta_kl": 0.1,
        "beta_dyn": 0.2,
        "beta_rec": 1.0,
        "kl_balance": 0.001,
        "recon_loss_type": "mse",
        "beta_dyn_rec": beta_dyn_rec,
        "num_static": 2,
        "noisy": False,
    }

    with torch.no_grad():
        output = model(
            video,
            deterministic=True,
            forward_dyn=True,
            num_static_frames=2,
        )
        losses = model.calc_elbo(
            video,
            output,
            dynamic_discount=discount,
            **common,
        )

    rec_per_frame = calc_reconstruction_loss(
        video.flatten(0, 1),
        output["rec"],
        loss_type="mse",
        reduction="none",
    ).view(1, 4)
    if attribute_prior_type == "all_native":
        expected_rec = (
            rec_per_frame[0, :2].sum()
            + beta_dyn_rec
            * (
                rec_per_frame[0, 2] * discount[0]
                + rec_per_frame[0, 3] * discount[1]
            )
        ) / 4.0
    else:
        expected_rec = rec_per_frame.mean()

    assert static_frame_counts == [expected_static_frames]
    assert torch.allclose(
        losses["loss_rec"], expected_rec, atol=1e-6, rtol=1e-6
    )
    expected_total = (
        common["beta_rec"] * losses["loss_rec"]
        + common["beta_kl"] * losses["kl"]
        + common["beta_dyn"] * losses["kl_dyn"]
        + losses["loss_proposal"]
    )
    assert torch.allclose(
        losses["loss"], expected_total, atol=1e-5, rtol=1e-5
    )
