import json
from pathlib import Path

import torch

from modules.motion_priors.base import (
    finite_difference_velocity,
    normalized_to_pixel_coordinates,
    pixel_to_normalized_coordinates,
)
from modules.motion_priors.absolute import PositionOnlyNativeDeltaPrior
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
