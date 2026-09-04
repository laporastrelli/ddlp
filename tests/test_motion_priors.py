import json
from pathlib import Path

import pytest
import torch

from modules.motion_priors.base import (
    finite_difference_velocity,
    normalized_to_pixel_coordinates,
    pixel_to_normalized_coordinates,
)
from modules.motion_priors.absolute import (
    AllForegroundPairBiasNativeDeltaPrior,
    PositionOnlyNativeDeltaPrior,
    PositionVelocityNativeDeltaPrior,
    ScaleContentPairBiasNativeDeltaPrior,
    ScaleContentConditionedNativeDeltaPrior,
    ScaleConditionedNativeDeltaPrior,
    ScalePairBiasNativeDeltaPrior,
    StaticPairAttentionBias,
    TemporalAllForegroundPairBiasNativeDeltaPrior,
    TemporalPairAttentionBias,
)
from modules.motion_priors.collision import FreeCollisionPositionPrior
from modules.motion_priors.factory import (
    build_position_prior,
    resolve_position_prior_type,
)
from modules.motion_priors.long_range import (
    GenericLongRangeAccelerationTransformerPrior,
)


def _long_range(**kwargs):
    defaults = dict(
        block_size=5,
        image_size=64,
        edge_dim=16,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        content_dim=0,
    )
    defaults.update(kwargs)
    return GenericLongRangeAccelerationTransformerPrior(**defaults)


def test_coordinate_roundtrip_and_velocity():
    q = torch.tensor(
        [[[[0.0, 0.0]], [[0.25, -0.5]], [[0.5, -1.0]]]]
    )
    pixel = normalized_to_pixel_coordinates(q, 64)
    assert torch.allclose(pixel_to_normalized_coordinates(pixel, 64), q)
    velocity = finite_difference_velocity(pixel)
    assert torch.allclose(velocity[:, 1], pixel[:, 1] - pixel[:, 0])


def test_acceleration_bound_is_disabled_by_default():
    prior = _long_range()
    assert prior.acceleration_bound_enabled is False


def test_optional_pair_acceleration_bound():
    prior = _long_range(
        acceleration_bound_enabled=True, max_acceleration_px=0.25
    )
    q = torch.randn(2, 5, 3, 2).tanh()
    output = prior(q)
    assert output["pair_acceleration_px"].abs().max() <= 0.250001


def test_long_range_acceleration_is_common_boost_invariant():
    torch.manual_seed(1)
    prior = _long_range().eval()
    q = 0.1 * torch.randn(1, 5, 3, 2)
    boost_px = torch.tensor([0.2, -0.1])
    time = torch.arange(5).view(1, 5, 1, 1)
    boosted = q + time * boost_px.view(1, 1, 1, 2) / 32.0
    output = prior(q)
    boosted_output = prior(boosted)
    assert torch.allclose(
        output["acceleration_px"],
        boosted_output["acceleration_px"],
        atol=1e-5,
        rtol=1e-5,
    )
    expected_shift = (
        (torch.arange(5) + 1).view(1, 5, 1, 1)
        * boost_px.view(1, 1, 1, 2)
        / 32.0
    )
    # At index zero there is no preceding frame from which to infer a boost.
    assert torch.allclose(
        boosted_output["mu"][:, 1:] - output["mu"][:, 1:],
        expected_shift[:, 1:],
        atol=1e-5,
        rtol=1e-5,
    )


def test_collision_zero_messages_preserve_constant_velocity():
    prior = FreeCollisionPositionPrior(
        block_size=5,
        image_size=64,
        edge_dim=16,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        environment_enabled=False,
    )
    for parameter in prior.object_interactor.parameters():
        parameter.data.zero_()
    q0 = torch.tensor([[-0.5, 0.2], [0.4, -0.3]])
    velocity = torch.tensor([[0.01, 0.02], [-0.02, 0.01]])
    q = torch.stack([q0 + step * velocity for step in range(5)], dim=0)
    output = prior(q.unsqueeze(0))
    assert torch.allclose(
        output["mu"][:, 1:],
        (q[1:] + velocity).unsqueeze(0),
        atol=1e-6,
    )


def _build_no_static_collision(prior_type, *, environment_enabled=False):
    prior, resolved = build_position_prior(
        prior_type,
        dataset_name="balls",
        block_size=5,
        image_size=64,
        edge_dim=16,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        content_dim=3,
        environment_enabled=environment_enabled,
        max_delta=0.25,
    )
    assert resolved == prior_type
    return prior


def test_no_static_collision_removes_scale_and_content_dimensions():
    prior = _build_no_static_collision(
        "free_collision_no_scale_content",
        environment_enabled=True,
    )
    assert prior.geometry_adapter is None
    assert prior.object_interactor.content_projection is None
    assert prior.object_interactor.pair_input_dim == 6
    assert prior.environment_interactor.object_state.in_features == 34
    assert prior.environment_interactor.edge_bias[0].in_features == 3
    assert prior.environment_interactor.edge_value[0].in_features == 3


def test_no_static_collision_is_invariant_to_scale_and_content():
    torch.manual_seed(79)
    prior = _build_no_static_collision(
        "free_collision_no_scale_content"
    ).eval()
    with torch.no_grad():
        prior.object_interactor.velocity_message[-1].weight.normal_(std=0.2)
        prior.object_interactor.velocity_message[-1].bias.normal_(std=0.2)
    q = 0.2 * torch.randn(2, 5, 3, 2)
    output_a = prior(
        q,
        scale=torch.randn(2, 3, 2),
        content=torch.randn(2, 3, 3),
    )["mu"]
    output_b = prior(
        q,
        scale=10.0 * torch.randn(2, 3, 2),
        content=10.0 * torch.randn(2, 3, 3),
    )["mu"]
    assert torch.equal(output_a, output_b)


def test_relative_native_delta_has_only_relative_position_edges():
    prior = _build_no_static_collision(
        "relative_position_native_delta_no_scale_content",
        environment_enabled=True,
    )
    assert prior.collision_transition_mode == "position_delta"
    assert prior.geometry_adapter is None
    assert prior.object_interactor.content_projection is None
    assert prior.object_interactor.pair_input_dim == 3
    assert prior.environment_interactor.object_state.in_features == 32
    assert prior.environment_interactor.edge_bias[0].in_features == 3
    assert prior.environment_interactor.edge_value[0].in_features == 3


def test_relative_native_delta_is_identity_at_initialization():
    prior = _build_no_static_collision(
        "relative_position_native_delta_no_scale_content"
    ).eval()
    q = 0.2 * torch.randn(2, 5, 3, 2)
    output = prior(
        q,
        scale=torch.randn(2, 3, 2),
        content=torch.randn(2, 3, 3),
    )
    assert torch.equal(output["mu"], q)
    assert torch.count_nonzero(output["diagnostics"]["delta_q"]) == 0


def test_relative_native_delta_ignores_static_attributes_and_common_boost():
    torch.manual_seed(83)
    prior = _build_no_static_collision(
        "relative_position_native_delta_no_scale_content"
    ).eval()
    with torch.no_grad():
        prior.object_interactor.velocity_message[-1].weight.normal_(std=0.2)
        prior.object_interactor.velocity_message[-1].bias.normal_(std=0.2)
    q = 0.1 * torch.randn(2, 5, 3, 2)
    time = torch.arange(5, dtype=q.dtype).view(1, 5, 1, 1)
    common_boost = time * torch.tensor([0.01, -0.02]).view(1, 1, 1, 2)
    output = prior(
        q,
        scale=torch.randn(2, 3, 2),
        content=torch.randn(2, 3, 3),
    )
    boosted = prior(
        q + common_boost,
        scale=10.0 * torch.randn(2, 3, 2),
        content=10.0 * torch.randn(2, 3, 3),
    )
    assert torch.allclose(
        output["diagnostics"]["delta_q"],
        boosted["diagnostics"]["delta_q"],
        atol=1e-6,
        rtol=1e-6,
    )
    assert output["diagnostics"]["delta_q"].abs().max() <= 0.250001


@pytest.mark.parametrize(
    "prior_type",
    [
        "free_collision_no_scale_content",
        "relative_position_native_delta_no_scale_content",
    ],
)
def test_no_static_collision_priors_are_slot_permutation_equivariant(
    prior_type,
):
    torch.manual_seed(89)
    prior = _build_no_static_collision(prior_type).eval()
    with torch.no_grad():
        prior.object_interactor.velocity_message[-1].weight.normal_(std=0.2)
    q = 0.1 * torch.randn(2, 5, 3, 2)
    permutation = torch.tensor([2, 0, 1])
    output = prior(q)["mu"]
    permuted_output = prior(q[:, :, permutation])["mu"]
    assert torch.allclose(
        permuted_output,
        output[:, :, permutation],
        atol=1e-6,
        rtol=1e-6,
    )


def test_dataset_factory_resolution():
    assert (
        resolve_position_prior_type("dataset_default", "twobody")
        == "generic_long_range_acceleration"
    )
    assert (
        resolve_position_prior_type("dataset_default", "balls")
        == "free_collision"
    )
    assert (
        resolve_position_prior_type("native_delta_position", "balls")
        == "position_only_native_delta"
    )
    assert (
        resolve_position_prior_type("velocity_native_delta", "balls")
        == "position_velocity_native_delta"
    )
    assert (
        resolve_position_prior_type("native_delta_scale", "stage2_balls")
        == "scale_conditioned_native_delta"
    )
    assert (
        resolve_position_prior_type(
            "native_delta_scale_content", "stage2_balls"
        )
        == "scale_content_conditioned_native_delta"
    )
    assert (
        resolve_position_prior_type(
            "free_collision_no_static", "balls"
        )
        == "free_collision_no_scale_content"
    )
    assert (
        resolve_position_prior_type(
            "relative_position_native_delta_no_static", "balls"
        )
        == "relative_position_native_delta_no_scale_content"
    )


def test_position_only_native_delta_prior_is_q_only_residual():
    prior = PositionOnlyNativeDeltaPrior(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
    )
    q = torch.randn(2, 5, 3, 2).tanh()
    out = prior(q)
    assert out["mu"].shape == q.shape
    assert out["logvar"].shape == q.shape
    assert out["diagnostics"]["delta_q"].shape == q.shape
    assert "velocity" not in out


def test_factory_builds_position_only_native_delta_prior():
    prior, resolved = build_position_prior(
        "position_only_native_delta",
        dataset_name="balls",
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
    )
    assert resolved == "position_only_native_delta"
    assert isinstance(prior, PositionOnlyNativeDeltaPrior)


def test_position_velocity_native_delta_integrates_constant_velocity():
    prior = PositionVelocityNativeDeltaPrior(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        dt=1.0,
    ).eval()
    q0 = torch.tensor([[-0.5, 0.2], [0.4, -0.3]])
    velocity = torch.tensor([[0.01, 0.02], [-0.02, 0.01]])
    q = torch.stack([q0 + step * velocity for step in range(5)], dim=0)
    output = prior(q.unsqueeze(0))

    # The zero-initialized PINT head predicts delta_v=0.  Every transition
    # with a causal finite difference therefore follows constant velocity.
    assert torch.allclose(
        output["mu"][:, 1:],
        (q[1:] + velocity).unsqueeze(0),
        atol=1e-6,
    )
    assert torch.count_nonzero(
        output["diagnostics"]["delta_velocity"]
    ) == 0
    assert output["velocity"].shape == output["mu"].shape
    assert prior.input_projection[0].in_features == 4


def test_position_velocity_native_delta_rollout_recomputes_velocity():
    prior = PositionVelocityNativeDeltaPrior(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
    ).eval()
    q = torch.tensor(
        [[[[0.0, 0.0]], [[0.05, -0.02]]]], dtype=torch.float32
    )
    rollout = prior.sample(q, steps=3, deterministic=True)
    expected = torch.tensor(
        [
            [0.0, 0.0],
            [0.05, -0.02],
            [0.10, -0.04],
            [0.15, -0.06],
            [0.20, -0.08],
        ]
    ).view(1, 5, 1, 2)
    assert torch.allclose(rollout, expected, atol=1e-6)


def test_factory_builds_position_velocity_native_delta_prior():
    prior, resolved = build_position_prior(
        "position_velocity_native_delta",
        dataset_name="balls",
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        dt=0.5,
    )
    assert resolved == "position_velocity_native_delta"
    assert isinstance(prior, PositionVelocityNativeDeltaPrior)
    assert prior.dt == 0.5


def _scale_conditioned_native_delta(**kwargs):
    defaults = dict(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        scale_min=0.1,
        scale_max=0.35,
    )
    defaults.update(kwargs)
    return ScaleConditionedNativeDeltaPrior(**defaults)


def test_scale_conditioned_native_delta_requires_static_xy_scale():
    prior = _scale_conditioned_native_delta()
    q = torch.randn(2, 5, 3, 2).tanh()
    with pytest.raises(ValueError, match="requires static scale logits"):
        prior(q)
    with pytest.raises(ValueError, match=r"\[B,K,2\]"):
        prior(q, scale=torch.zeros(2, 5, 3, 2))
    with pytest.raises(ValueError, match=r"\[B,K,2\]"):
        prior(q, scale=torch.zeros(2, 3, 1))


def test_scale_conditioned_native_delta_uses_bounded_xy_scale():
    prior = _scale_conditioned_native_delta()
    q = torch.randn(2, 5, 3, 2).tanh()
    scale_logits = torch.tensor(
        [
            [[-1.0, 0.0], [0.5, 1.0], [2.0, -2.0]],
            [[0.2, -0.2], [0.7, -0.7], [1.5, -1.5]],
        ]
    )
    output = prior(q, scale=scale_logits)
    expected = 0.1 + 0.25 * torch.sigmoid(scale_logits)
    assert torch.allclose(
        output["diagnostics"]["scale_norm"], expected
    )
    assert output["mu"].shape == q.shape
    assert output["logvar"].shape == q.shape


def test_scale_conditioned_native_delta_migrates_q_only_checkpoint_exactly():
    old_prior = PositionOnlyNativeDeltaPrior(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
    ).eval()
    new_prior = _scale_conditioned_native_delta().eval()
    incompatible = new_prior.load_state_dict(
        old_prior.state_dict(), strict=False
    )
    assert set(incompatible.missing_keys) == {
        "scale_projection.0.weight",
        "scale_projection.0.bias",
        "scale_projection.2.weight",
        "scale_projection.2.bias",
    }
    assert not incompatible.unexpected_keys

    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    old_output = old_prior(q)
    new_output = new_prior(q, scale=scale)
    assert torch.equal(old_output["mu"], new_output["mu"])
    assert torch.equal(old_output["logvar"], new_output["logvar"])


def test_scale_conditioned_native_delta_can_learn_scale_dependence():
    torch.manual_seed(23)
    prior = _scale_conditioned_native_delta().eval()
    with torch.no_grad():
        prior.scale_projection[-1].weight.normal_(std=0.2)
        prior.output[-1].weight.normal_(std=0.2)

    q = torch.randn(2, 5, 3, 2).tanh()
    scale_a = torch.zeros(2, 3, 2)
    scale_b = scale_a.clone()
    scale_b[:, 0, 0] = 2.0
    output_a = prior(q, scale=scale_a)["mu"]
    output_b = prior(q, scale=scale_b)["mu"]
    assert not torch.allclose(output_a, output_b)

    prior.zero_grad(set_to_none=True)
    output_b.square().mean().backward()
    scale_grad = sum(
        parameter.grad.abs().sum()
        for parameter in prior.scale_projection.parameters()
        if parameter.grad is not None
    )
    assert scale_grad > 0


def test_scale_conditioned_native_delta_is_jointly_slot_permutation_equivariant():
    torch.manual_seed(29)
    prior = _scale_conditioned_native_delta().eval()
    with torch.no_grad():
        prior.scale_projection[-1].weight.normal_(std=0.2)
        prior.output[-1].weight.normal_(std=0.2)

    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    permutation = torch.tensor([2, 0, 1])
    output = prior(q, scale=scale)["mu"]
    permuted_output = prior(
        q[:, :, permutation],
        scale=scale[:, permutation],
    )["mu"]
    assert torch.allclose(
        permuted_output,
        output[:, :, permutation],
        atol=1e-6,
        rtol=1e-6,
    )


def test_factory_builds_scale_conditioned_native_delta_prior():
    prior, resolved = build_position_prior(
        "scale_conditioned_native_delta",
        dataset_name="stage2_balls",
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        scale_min=0.1,
        scale_max=0.35,
    )
    assert resolved == "scale_conditioned_native_delta"
    assert isinstance(prior, ScaleConditionedNativeDeltaPrior)
    assert prior.scale_min == 0.1
    assert prior.scale_max == 0.35


def _scale_content_conditioned_native_delta(**kwargs):
    defaults = dict(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        scale_min=0.1,
        scale_max=0.35,
        content_dim=3,
    )
    defaults.update(kwargs)
    return ScaleContentConditionedNativeDeltaPrior(**defaults)


def test_scale_content_native_delta_requires_static_slot_content():
    prior = _scale_content_conditioned_native_delta()
    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    with pytest.raises(ValueError, match="requires static content"):
        prior(q, scale=scale)
    with pytest.raises(
        ValueError, match=r"\[B,K,content_dim\]"
    ):
        prior(
            q,
            scale=scale,
            content=torch.zeros(2, 5, 3, 3),
        )
    with pytest.raises(
        ValueError, match=r"\[B,K,content_dim\]"
    ):
        prior(
            q,
            scale=scale,
            content=torch.zeros(2, 3, 2),
        )


def test_scale_content_native_delta_migrates_scale_checkpoint_exactly():
    scale_prior = _scale_conditioned_native_delta().eval()
    content_prior = _scale_content_conditioned_native_delta().eval()
    incompatible = content_prior.load_state_dict(
        scale_prior.state_dict(), strict=False
    )
    assert set(incompatible.missing_keys) == {
        "content_projection.0.weight",
        "content_projection.0.bias",
        "content_projection.2.weight",
        "content_projection.2.bias",
    }
    assert not incompatible.unexpected_keys

    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    content = torch.randn(2, 3, 3)
    scale_output = scale_prior(q, scale=scale)
    content_output = content_prior(
        q,
        scale=scale,
        content=content,
    )
    assert torch.equal(scale_output["mu"], content_output["mu"])
    assert torch.equal(
        scale_output["logvar"], content_output["logvar"]
    )


def test_scale_content_native_delta_can_learn_content_dependence():
    torch.manual_seed(41)
    prior = _scale_content_conditioned_native_delta().eval()
    with torch.no_grad():
        prior.content_projection[-1].weight.normal_(std=0.2)
        prior.output[-1].weight.normal_(std=0.2)

    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    content_a = torch.zeros(2, 3, 3)
    content_b = content_a.clone()
    content_b[:, 0, 0] = 2.0
    output_a = prior(
        q, scale=scale, content=content_a
    )["mu"]
    output_b = prior(
        q, scale=scale, content=content_b
    )["mu"]
    assert not torch.allclose(output_a, output_b)

    prior.zero_grad(set_to_none=True)
    output_b.square().mean().backward()
    content_grad = sum(
        parameter.grad.abs().sum()
        for parameter in prior.content_projection.parameters()
        if parameter.grad is not None
    )
    assert content_grad > 0


def test_scale_content_native_delta_is_jointly_slot_permutation_equivariant():
    torch.manual_seed(43)
    prior = _scale_content_conditioned_native_delta().eval()
    with torch.no_grad():
        prior.scale_projection[-1].weight.normal_(std=0.2)
        prior.content_projection[-1].weight.normal_(std=0.2)
        prior.output[-1].weight.normal_(std=0.2)

    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    content = torch.randn(2, 3, 3)
    permutation = torch.tensor([2, 0, 1])
    output = prior(q, scale=scale, content=content)["mu"]
    permuted_output = prior(
        q[:, :, permutation],
        scale=scale[:, permutation],
        content=content[:, permutation],
    )["mu"]
    assert torch.allclose(
        permuted_output,
        output[:, :, permutation],
        atol=1e-6,
        rtol=1e-6,
    )


def test_factory_builds_scale_content_conditioned_native_delta_prior():
    prior, resolved = build_position_prior(
        "scale_content_conditioned_native_delta",
        dataset_name="stage2_balls",
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        scale_min=0.1,
        scale_max=0.35,
        content_dim=3,
    )
    assert resolved == "scale_content_conditioned_native_delta"
    assert isinstance(
        prior, ScaleContentConditionedNativeDeltaPrior
    )
    assert prior.content_dim == 3


def _scale_pair_bias_native_delta(**kwargs):
    defaults = dict(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=2,
        scale_min=0.1,
        scale_max=0.35,
        pair_bias_hidden_dim=16,
    )
    defaults.update(kwargs)
    return ScalePairBiasNativeDeltaPrior(**defaults)


def _scale_content_pair_bias_native_delta(**kwargs):
    defaults = dict(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=2,
        scale_min=0.1,
        scale_max=0.35,
        content_dim=3,
        pair_bias_hidden_dim=16,
    )
    defaults.update(kwargs)
    return ScaleContentPairBiasNativeDeltaPrior(**defaults)


def _all_foreground_pair_bias_native_delta(**kwargs):
    defaults = dict(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=2,
        content_dim=3,
        pair_bias_hidden_dim=16,
    )
    defaults.update(kwargs)
    return AllForegroundPairBiasNativeDeltaPrior(**defaults)


def _temporal_all_foreground_pair_bias_native_delta(**kwargs):
    defaults = dict(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=2,
        content_dim=3,
        pair_bias_hidden_dim=16,
    )
    defaults.update(kwargs)
    return TemporalAllForegroundPairBiasNativeDeltaPrior(**defaults)


def _activate_pair_bias_prior(prior):
    with torch.no_grad():
        prior.pair_bias_encoder.network[-1].weight.normal_(std=0.2)
        prior.output[-1].weight.normal_(std=0.2)


def test_static_pair_attention_bias_is_symmetric_bounded_and_off_diagonal():
    torch.manual_seed(47)
    encoder = StaticPairAttentionBias(
        attribute_dim=3,
        hidden_dim=16,
        n_head=4,
        symmetric=True,
        max_abs=1.25,
    )
    with torch.no_grad():
        encoder.network[-1].weight.normal_(std=0.5)
        encoder.network[-1].bias.normal_(std=0.5)
    bias = encoder(torch.randn(2, 3, 3))
    assert bias.shape == (2, 4, 3, 3)
    assert torch.allclose(bias, bias.transpose(-2, -1))
    assert bias.abs().max() <= 1.250001
    assert torch.equal(
        bias.diagonal(dim1=-2, dim2=-1),
        torch.zeros(2, 4, 3),
    )


def test_temporal_pair_attention_bias_is_symmetric_bounded_and_off_diagonal():
    torch.manual_seed(48)
    encoder = TemporalPairAttentionBias(
        attribute_dim=3,
        hidden_dim=16,
        n_head=4,
        symmetric=True,
        max_abs=1.25,
    )
    with torch.no_grad():
        encoder.network[-1].weight.normal_(std=0.5)
        encoder.network[-1].bias.normal_(std=0.5)
    bias = encoder(torch.randn(2, 5, 3, 3))
    assert bias.shape == (2, 4, 3, 5, 3, 5)
    assert torch.allclose(bias, bias.permute(0, 1, 4, 5, 2, 3))
    assert bias.abs().max() <= 1.250001
    for particle in range(3):
        assert torch.equal(
            bias[:, :, particle, :, particle, :],
            torch.zeros(2, 4, 5, 5),
        )


def test_temporal_pair_attention_bias_adds_signed_depth_direction():
    encoder = TemporalPairAttentionBias(
        attribute_dim=3,
        hidden_dim=4,
        n_head=1,
        symmetric=True,
        max_abs=1.25,
        directional_depth_index=2,
        directional_max_abs=0.75,
    )
    with torch.no_grad():
        encoder.directional_network[0].weight.zero_()
        encoder.directional_network[0].bias.zero_()
        encoder.directional_network[0].weight[0, -1] = 1.0
        encoder.directional_network[-1].weight.zero_()
        encoder.directional_network[-1].bias.zero_()
        encoder.directional_network[-1].weight[0, 0] = 1.0
    attributes = torch.tensor(
        [[[[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]]]
    )
    total, symmetric, directional = encoder.forward_components(attributes)
    assert torch.count_nonzero(symmetric) == 0
    assert torch.equal(total, directional)
    assert directional.abs().max() <= 0.750001
    assert not torch.equal(
        directional[:, :, 0, :, 1, :],
        directional[:, :, 1, :, 0, :],
    )
    assert torch.count_nonzero(
        directional[:, :, 0, :, 0, :]
    ) == 0


def test_temporal_all_foreground_pair_bias_contract_and_causality():
    torch.manual_seed(84)
    prior = _temporal_all_foreground_pair_bias_native_delta().eval()
    q = torch.randn(2, 5, 3, 2).tanh()
    attributes = torch.randn(2, 5, 3, 7)
    with pytest.raises(ValueError, match="requires pair_attributes"):
        prior(q)
    with pytest.raises(ValueError, match=r"\[B,T,K,7\]"):
        prior(q, pair_attributes=attributes[:, :-1])
    initial = prior(q, pair_attributes=attributes)
    assert initial["diagnostics"]["pair_attention_bias"].shape == (
        2,
        4,
        3,
        5,
        3,
        5,
    )
    assert torch.count_nonzero(
        initial["diagnostics"]["pair_attention_bias"]
    ) == 0
    assert prior.pair_bias_encoder.directional_depth_index == 5
    assert (
        prior.pair_bias_encoder.directional_network[0].in_features
        == 15
    )
    assert initial["diagnostics"][
        "pair_attention_bias_directional_depth"
    ].shape == initial["diagnostics"]["pair_attention_bias"].shape

    _activate_pair_bias_prior(prior)
    changed_q = q.clone()
    changed_attributes = attributes.clone()
    changed_q[:, -1] += 0.5
    changed_attributes[:, -1] += 2.0
    original = prior(q, pair_attributes=attributes)["mu"]
    changed = prior(
        changed_q,
        pair_attributes=changed_attributes,
    )["mu"]
    assert torch.allclose(
        original[:, :-1],
        changed[:, :-1],
        atol=1e-6,
        rtol=1e-6,
    )


def test_temporal_all_foreground_pair_bias_is_permutation_equivariant():
    torch.manual_seed(85)
    prior = _temporal_all_foreground_pair_bias_native_delta().eval()
    _activate_pair_bias_prior(prior)
    q = torch.randn(2, 5, 3, 2).tanh()
    attributes = torch.randn(2, 5, 3, 7)
    permutation = torch.tensor([2, 0, 1])
    output = prior(q, pair_attributes=attributes)["mu"]
    permuted = prior(
        q[:, :, permutation],
        pair_attributes=attributes[:, :, permutation],
    )["mu"]
    assert torch.allclose(
        permuted,
        output[:, :, permutation],
        atol=1e-6,
        rtol=1e-6,
    )


def test_all_foreground_pair_bias_requires_expected_attribute_shape():
    prior = _all_foreground_pair_bias_native_delta()
    q = torch.randn(2, 5, 3, 2).tanh()
    with pytest.raises(ValueError, match="all-foreground attributes"):
        prior(q)
    with pytest.raises(ValueError, match=r"\[B,K,7\]"):
        prior(q, pair_attributes=torch.randn(2, 3, 6))
    output = prior(q, pair_attributes=torch.randn(2, 3, 7))
    assert output["diagnostics"]["pair_attention_bias"].shape == (
        2,
        4,
        3,
        3,
    )
    assert torch.count_nonzero(
        output["diagnostics"]["pair_attention_bias"]
    ) == 0


def test_all_foreground_pair_bias_is_permutation_equivariant_and_detached():
    torch.manual_seed(83)
    prior = _all_foreground_pair_bias_native_delta().eval()
    _activate_pair_bias_prior(prior)
    q = torch.randn(2, 5, 3, 2).tanh()
    attributes = torch.randn(2, 3, 7, requires_grad=True)
    permutation = torch.tensor([2, 0, 1])
    output = prior(q, pair_attributes=attributes)["mu"]
    permuted = prior(
        q[:, :, permutation],
        pair_attributes=attributes[:, permutation],
    )["mu"]
    assert torch.allclose(
        permuted,
        output[:, :, permutation],
        atol=1e-6,
        rtol=1e-6,
    )
    output.square().mean().backward()
    assert attributes.grad is None


@pytest.mark.parametrize(
    "constructor,extra_kwargs",
    [
        (_scale_pair_bias_native_delta, {}),
        (
            _scale_content_pair_bias_native_delta,
            {"content": torch.randn(2, 3, 3)},
        ),
    ],
)
def test_pair_bias_native_delta_migrates_q_only_checkpoint_exactly(
    constructor,
    extra_kwargs,
):
    old_prior = PositionOnlyNativeDeltaPrior(
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=2,
    ).eval()
    new_prior = constructor().eval()
    incompatible = new_prior.load_state_dict(
        old_prior.state_dict(),
        strict=False,
    )
    assert set(incompatible.missing_keys) == {
        "pair_bias_encoder.network.0.weight",
        "pair_bias_encoder.network.0.bias",
        "pair_bias_encoder.network.2.weight",
        "pair_bias_encoder.network.2.bias",
    }
    assert not incompatible.unexpected_keys

    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    old_output = old_prior(q)
    new_output = new_prior(
        q,
        scale=scale,
        **extra_kwargs,
    )
    assert torch.equal(old_output["mu"], new_output["mu"])
    assert torch.equal(old_output["logvar"], new_output["logvar"])
    assert torch.count_nonzero(
        new_output["diagnostics"]["pair_attention_bias"]
    ) == 0


def test_pair_bias_defaults_to_last_two_or_all_available_layers():
    three_layer = _scale_pair_bias_native_delta(n_layer=3)
    assert three_layer.pair_bias_encoder.max_abs == 1.0
    assert three_layer.pair_bias_num_layers == 2
    assert three_layer.pair_bias_start_layer == 1

    one_layer = _scale_pair_bias_native_delta(n_layer=1)
    assert one_layer.pair_bias_num_layers == 1
    assert one_layer.pair_bias_start_layer == 0


def test_pair_bias_is_injected_only_into_configured_final_layers():
    prior = _scale_pair_bias_native_delta(n_layer=3).eval()
    seen_bias = []
    for block in prior.transformer.blocks:
        original_forward = block.attn.forward

        def record_forward(
            x,
            particle_attention_bias=None,
            *,
            _original_forward=original_forward,
        ):
            seen_bias.append(particle_attention_bias is not None)
            return _original_forward(
                x,
                particle_attention_bias=particle_attention_bias,
            )

        block.attn.forward = record_forward

    prior(
        torch.randn(1, 5, 3, 2).tanh(),
        scale=torch.randn(1, 3, 2),
    )
    assert seen_bias == [False, True, True]


def test_scale_pair_bias_can_change_attention_without_changing_q_tokens():
    torch.manual_seed(53)
    prior = _scale_pair_bias_native_delta().eval()
    _activate_pair_bias_prior(prior)
    q = torch.randn(2, 5, 3, 2).tanh()
    scale_a = torch.zeros(2, 3, 2)
    scale_b = scale_a.clone()
    scale_b[:, 0] = torch.tensor([2.0, -1.0])

    output_a = prior(q, scale=scale_a)
    output_b = prior(q, scale=scale_b)
    assert not torch.allclose(output_a["mu"], output_b["mu"])
    assert prior.input_projection[0].in_features == 2
    assert not hasattr(prior, "scale_projection")
    assert output_b["diagnostics"]["pair_attention_bias"].shape == (
        2,
        4,
        3,
        3,
    )


def test_scale_content_pair_bias_requires_static_slot_attributes():
    prior = _scale_content_pair_bias_native_delta()
    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    content = torch.randn(2, 3, 3)
    with pytest.raises(ValueError, match="static scale logits"):
        prior(q, content=content)
    with pytest.raises(ValueError, match="static content"):
        prior(q, scale=scale)
    with pytest.raises(ValueError, match=r"\[B,K,3\]"):
        prior(
            q,
            scale=scale,
            content=torch.randn(2, 5, 3, 3),
        )


def test_scale_content_pair_bias_can_learn_content_dependence():
    torch.manual_seed(59)
    prior = _scale_content_pair_bias_native_delta().eval()
    _activate_pair_bias_prior(prior)
    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    content_a = torch.randn(2, 3, 3)
    content_b = content_a.clone()
    content_b[:, 0] = torch.tensor([3.0, -2.0, 1.0])
    output_a = prior(
        q,
        scale=scale,
        content=content_a,
    )["mu"]
    output_b = prior(
        q,
        scale=scale,
        content=content_b,
    )["mu"]
    assert not torch.allclose(output_a, output_b)


@pytest.mark.parametrize(
    "constructor,extra_kwargs",
    [
        (_scale_pair_bias_native_delta, {}),
        (
            _scale_content_pair_bias_native_delta,
            {"content": torch.randn(2, 3, 3)},
        ),
    ],
)
def test_pair_bias_native_delta_is_jointly_slot_permutation_equivariant(
    constructor,
    extra_kwargs,
):
    torch.manual_seed(61)
    prior = constructor().eval()
    _activate_pair_bias_prior(prior)
    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2)
    permutation = torch.tensor([2, 0, 1])
    output = prior(q, scale=scale, **extra_kwargs)["mu"]
    permuted_kwargs = {
        key: value[:, permutation]
        for key, value in extra_kwargs.items()
    }
    permuted_output = prior(
        q[:, :, permutation],
        scale=scale[:, permutation],
        **permuted_kwargs,
    )["mu"]
    assert torch.allclose(
        permuted_output,
        output[:, :, permutation],
        atol=1e-6,
        rtol=1e-6,
    )


def test_pair_bias_static_attributes_are_detached_by_default():
    torch.manual_seed(67)
    prior = _scale_content_pair_bias_native_delta().eval()
    _activate_pair_bias_prior(prior)
    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2, requires_grad=True)
    content = torch.randn(2, 3, 3, requires_grad=True)
    output = prior(q, scale=scale, content=content)
    output["mu"].square().mean().backward()
    assert scale.grad is None
    assert content.grad is None
    adapter_grad = sum(
        parameter.grad.abs().sum()
        for parameter in prior.pair_bias_encoder.parameters()
        if parameter.grad is not None
    )
    assert adapter_grad > 0


def test_pair_bias_can_optionally_train_static_encoders_end_to_end():
    torch.manual_seed(71)
    prior = _scale_content_pair_bias_native_delta(
        pair_bias_detach_static=False,
        pair_bias_content_norm="none",
    ).eval()
    _activate_pair_bias_prior(prior)
    q = torch.randn(2, 5, 3, 2).tanh()
    scale = torch.randn(2, 3, 2, requires_grad=True)
    content = torch.randn(2, 3, 3, requires_grad=True)
    prior(q, scale=scale, content=content)["mu"].square().mean().backward()
    assert scale.grad is not None and scale.grad.abs().sum() > 0
    assert content.grad is not None and content.grad.abs().sum() > 0


def test_pair_bias_native_delta_remains_causal():
    torch.manual_seed(73)
    prior = _scale_pair_bias_native_delta().eval()
    _activate_pair_bias_prior(prior)
    q_a = torch.randn(2, 5, 3, 2).tanh()
    q_b = q_a.clone()
    q_b[:, -1] = torch.randn_like(q_b[:, -1]).tanh()
    scale = torch.randn(2, 3, 2)
    output_a = prior(q_a, scale=scale)["mu"]
    output_b = prior(q_b, scale=scale)["mu"]
    assert torch.allclose(
        output_a[:, :-1],
        output_b[:, :-1],
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "requested,resolved_type,expected_class",
    [
        (
            "scale_attention_bias_native_delta",
            "scale_pair_bias_native_delta",
            ScalePairBiasNativeDeltaPrior,
        ),
        (
            "scale_content_attention_bias_native_delta",
            "scale_content_pair_bias_native_delta",
            ScaleContentPairBiasNativeDeltaPrior,
        ),
        (
            "all_fg_pair_bias_native_delta",
            "all_foreground_pair_bias_native_delta",
            AllForegroundPairBiasNativeDeltaPrior,
        ),
        (
            "temporal_all_fg_pair_bias_native_delta",
            "temporal_all_foreground_pair_bias_native_delta",
            TemporalAllForegroundPairBiasNativeDeltaPrior,
        ),
    ],
)
def test_factory_builds_pair_bias_native_delta_priors(
    requested,
    resolved_type,
    expected_class,
):
    prior, resolved = build_position_prior(
        requested,
        dataset_name="stage2_balls",
        block_size=5,
        image_size=64,
        hidden_dim=32,
        n_head=4,
        n_layer=1,
        scale_min=0.1,
        scale_max=0.35,
        content_dim=3,
    )
    assert resolved == resolved_type
    assert isinstance(prior, expected_class)


@pytest.mark.parametrize(
    "variant,prior_type",
    [
        (
            "G_v4_warmstart_scale_pair_bias_native_delta_prior",
            "scale_pair_bias_native_delta",
        ),
        (
            "G_v4_warmstart_scale_content_pair_bias_native_delta_prior",
            "scale_content_pair_bias_native_delta",
        ),
    ],
)
def test_stage2_pair_bias_configs_preserve_q_only_training_recipe(
    variant,
    prior_type,
):
    root = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "matrix_a_g_stage2_balls_size1p5_vel1p5_dyn3"
        / "stage2_balls_size1p5_vel1p5_dyn3"
    )
    q_only = json.loads(
        (
            root
            / "G_v4_warmstart_position_only_native_delta_prior"
            / "seed_0.json"
        ).read_text()
    )
    pair_bias = json.loads(
        (root / variant / "seed_0.json").read_text()
    )
    variant_keys = {
        "run_prefix",
        "experiment_cell",
        "output_dir",
        "stage2_output_dir",
        "position_prior_type",
        "dynamics_prior_type",
        "resolved_position_prior_type",
        "dynamics_environment_enabled",
        "dynamics_pair_bias_hidden_dim",
        "dynamics_pair_bias_symmetric",
        "dynamics_pair_bias_max_abs",
        "dynamics_pair_bias_num_layers",
        "dynamics_pair_bias_detach_static",
        "dynamics_pair_bias_content_norm",
    }
    assert {
        key: value
        for key, value in q_only.items()
        if key not in variant_keys
    } == {
        key: value
        for key, value in pair_bias.items()
        if key not in variant_keys
    }
    assert pair_bias["position_prior_type"] == prior_type
    assert pair_bias["dynamics_prior_type"] == prior_type
    assert pair_bias["resolved_position_prior_type"] == prior_type
    assert pair_bias["dynamics_environment_enabled"] is False
    assert pair_bias["dynamics_pair_bias_symmetric"] is True
    assert pair_bias["dynamics_pair_bias_detach_static"] is True
    assert pair_bias["dynamics_pair_bias_num_layers"] == 2
    assert pair_bias["dynamics_pair_bias_max_abs"] == 1.0
    assert (
        "dynamics_pair_bias_content_norm" in pair_bias
    ) is ("content_pair_bias" in variant)


@pytest.mark.parametrize(
    "variant,prior_type,use_velocity,transition",
    [
        (
            "G_v4_warmstart_free_collision_no_scale_content",
            "free_collision_no_scale_content",
            True,
            "velocity_increment",
        ),
        (
            "G_v4_warmstart_relative_position_native_delta_no_scale_content_prior",
            "relative_position_native_delta_no_scale_content",
            False,
            "position_delta",
        ),
    ],
)
def test_balls_no_static_collision_configs_preserve_g_training_recipe(
    variant,
    prior_type,
    use_velocity,
    transition,
):
    root = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "matrix_a_g_row_g_v4_warmstart"
        / "balls"
    )
    baseline = json.loads(
        (root / "G_v4_warmstart" / "seed_0.json").read_text()
    )
    candidate = json.loads(
        (root / variant / "seed_0.json").read_text()
    )
    allowed_differences = {
        "run_prefix",
        "experiment_cell",
        "output_dir",
        "stage2_output_dir",
        "position_prior_type",
        "dynamics_prior_type",
        "resolved_position_prior_type",
        "collision_use_scale_features",
        "collision_use_content_features",
        "collision_use_velocity_features",
        "collision_transition_mode",
    }
    assert {
        key: value
        for key, value in baseline.items()
        if key not in allowed_differences
    } == {
        key: value
        for key, value in candidate.items()
        if key not in allowed_differences
    }
    assert candidate["position_prior_type"] == prior_type
    assert candidate["dynamics_prior_type"] == prior_type
    assert candidate["resolved_position_prior_type"] == prior_type
    assert candidate["collision_use_scale_features"] is False
    assert candidate["collision_use_content_features"] is False
    assert candidate["collision_use_velocity_features"] is use_velocity
    assert candidate["collision_transition_mode"] == transition
    assert candidate["dynamics_environment_enabled"] is True
    assert candidate["use_scale"] is True
    assert candidate["content_mode"] == "burnin_mean"


def test_generated_matrix_slot_counts_and_bound_default():
    registry_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "matrix_a_g"
        / "run_registry.json"
    )
    if not registry_path.exists():
        return
    registry = json.loads(registry_path.read_text())
    repo_root = Path(__file__).parents[1]
    for run in registry["runs"]:
        config_path = Path(run["config"])
        if not config_path.exists() and "configs" in config_path.parts:
            config_index = config_path.parts.index("configs")
            config_path = repo_root.joinpath(*config_path.parts[config_index:])
        config = json.loads(config_path.read_text())
        if run["dataset"] == "balls":
            expected = 3 if run["cell"] == "G" else 6
        else:
            expected = 2 if run["cell"] == "G" else 4
        assert config["n_kp_enc"] == expected
        assert not config["dynamics_acceleration_bound_enabled"]
