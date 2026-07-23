import torch

from modules.motion_priors.collision import (
    BoundedResidualTransition,
    FreeCollisionPositionPrior,
)
from modules.motion_priors.factory import build_position_prior
from modules.motion_priors.velocity_smoothing import (
    FIRVelocitySmoother,
    IdentityVelocitySmoother,
    S4DVelocitySmoother,
)


def _positions(batch=2, time=6, particles=3):
    torch.manual_seed(2)
    velocity = 0.1 * torch.randn(batch, time, particles, 2)
    velocity[:, 0] = 0.0
    return velocity.cumsum(dim=1)


def test_identity_velocity_smoother_matches_raw_velocity():
    position = _positions()
    raw = torch.zeros_like(position)
    raw[:, 1:] = position[:, 1:] - position[:, :-1]
    smoothed, diagnostics = IdentityVelocitySmoother()(
        position, raw_velocity_px=raw
    )
    assert torch.allclose(smoothed, raw)
    assert torch.allclose(diagnostics["velocity_smoother_delta_px"], raw * 0)


def test_fir_velocity_smoother_shape_and_causality():
    position = _positions()
    raw = torch.zeros_like(position)
    raw[:, 1:] = position[:, 1:] - position[:, :-1]
    smoother = FIRVelocitySmoother(window=3)
    smoothed, _ = smoother(position, raw_velocity_px=raw)
    assert smoothed.shape == raw.shape

    perturbed = raw.clone()
    perturbed[:, -1] = perturbed[:, -1] + 10.0
    smoothed_perturbed, _ = smoother(position, raw_velocity_px=perturbed)
    assert torch.allclose(smoothed[:, :-1], smoothed_perturbed[:, :-1])


def test_s4d_residual_zero_initialization_matches_raw_velocity():
    position = _positions(batch=1, time=5, particles=2)
    raw = torch.zeros_like(position)
    raw[:, 1:] = position[:, 1:] - position[:, :-1]
    smoother = S4DVelocitySmoother(
        d_model=8,
        d_state=8,
        n_layers=1,
        mode="residual",
        residual_init=0.0,
    )
    smoothed, diagnostics = smoother(position, raw_velocity_px=raw)
    assert smoothed.shape == raw.shape
    assert torch.allclose(smoothed, raw)
    assert torch.allclose(
        diagnostics["velocity_smoother_residual_scale"],
        raw.new_tensor(0.0),
    )


def test_s4d_direct_mode_is_causal():
    position = _positions(batch=1, time=6, particles=2)
    raw = torch.zeros_like(position)
    raw[:, 1:] = position[:, 1:] - position[:, :-1]
    smoother = S4DVelocitySmoother(
        d_model=8,
        d_state=8,
        n_layers=1,
        mode="direct",
    ).eval()
    output, _ = smoother(position, raw_velocity_px=raw)
    perturbed = raw.clone()
    perturbed[:, -1] = perturbed[:, -1] + 5.0
    output_perturbed, _ = smoother(position, raw_velocity_px=perturbed)
    assert torch.allclose(
        output[:, :-1], output_perturbed[:, :-1], atol=1e-5, rtol=1e-5
    )


def test_s4d_smoother_is_slot_permutation_equivariant():
    position = _positions(batch=1, time=5, particles=3)
    raw = torch.zeros_like(position)
    raw[:, 1:] = position[:, 1:] - position[:, :-1]
    smoother = S4DVelocitySmoother(
        d_model=8,
        d_state=8,
        n_layers=1,
        mode="direct",
    ).eval()
    permutation = torch.tensor([2, 0, 1])
    output, _ = smoother(position, raw_velocity_px=raw)
    output_perm, _ = smoother(
        position[:, :, permutation],
        raw_velocity_px=raw[:, :, permutation],
    )
    assert torch.allclose(
        output[:, :, permutation], output_perm, atol=1e-5, rtol=1e-5
    )


def test_free_collision_none_smoother_still_forwards():
    prior = FreeCollisionPositionPrior(
        block_size=5,
        image_size=64,
        edge_dim=8,
        hidden_dim=16,
        n_head=4,
        n_layer=1,
        environment_enabled=False,
        velocity_smoother_type="none",
    )
    q = 0.1 * _positions(batch=1, time=5, particles=3)
    output = prior(q)
    assert output["mu"].shape == q.shape
    assert "smoothed_velocity_px" in output


def test_factory_builds_s4d_velocity_smoother():
    prior, resolved = build_position_prior(
        "free_collision",
        dataset_name="balls",
        block_size=5,
        image_size=64,
        edge_dim=8,
        hidden_dim=16,
        n_head=4,
        n_layer=1,
        environment_enabled=False,
        velocity_smoother_type="s4d",
        velocity_smoother_mode="residual",
        velocity_smoother_d_model=8,
        velocity_smoother_d_state=8,
    )
    assert resolved == "free_collision"
    assert isinstance(prior.velocity_smoother, S4DVelocitySmoother)
    assert prior.velocity_smoother.d_model == 8


def test_bounded_residual_eta_bounds_step_norm():
    transition = BoundedResidualTransition(
        hidden_dim=8,
        use_eta=True,
        eta_mode="learned_global",
        eta_min_px=0.0,
        eta_max_px=2.0,
        eta_init_px=1.0,
    )
    position = torch.zeros(2, 4, 3, 2)
    velocity = torch.zeros_like(position)
    raw = 100.0 * torch.ones_like(position)
    hidden = torch.zeros(2, 4, 3, 8)
    _, _, diagnostics = transition(position, velocity, raw, hidden)
    step = diagnostics["bounded_residual_step_px"]
    eta = diagnostics["bounded_residual_eta_px"]
    assert float(eta) <= 2.0
    assert step.norm(dim=-1).max() <= float(eta) + 1e-5


def test_bounded_residual_without_eta_is_one_pixel_bounded():
    transition = BoundedResidualTransition(
        hidden_dim=8,
        use_eta=False,
        eta_min_px=0.0,
        eta_max_px=2.0,
        eta_init_px=1.0,
    )
    position = torch.zeros(1, 4, 2, 2)
    velocity = torch.zeros_like(position)
    raw = 100.0 * torch.ones_like(position)
    hidden = torch.zeros(1, 4, 2, 8)
    _, _, diagnostics = transition(position, velocity, raw, hidden)
    step = diagnostics["bounded_residual_step_px"]
    assert step.norm(dim=-1).max() <= 1.0 + 1e-5


def test_free_collision_bounded_residual_zero_residual_preserves_velocity():
    prior = FreeCollisionPositionPrior(
        block_size=5,
        image_size=64,
        edge_dim=8,
        hidden_dim=16,
        n_head=4,
        n_layer=1,
        environment_enabled=False,
        collision_transition_mode="bounded_residual",
        collision_bounded_residual_use_eta=True,
    )
    for parameter in prior.object_interactor.parameters():
        parameter.data.zero_()
    q0 = torch.tensor([[-0.5, 0.2], [0.4, -0.3], [0.1, 0.1]])
    velocity = torch.tensor([[0.01, 0.02], [-0.02, 0.01], [0.0, -0.01]])
    q = torch.stack([q0 + step * velocity for step in range(5)], dim=0)
    output = prior(q.unsqueeze(0))
    assert torch.allclose(
        output["mu"][:, 1:],
        (q[1:] + velocity).unsqueeze(0),
        atol=1e-6,
    )
    assert "bounded_residual_step_px" in output


def test_factory_builds_bounded_residual_transition():
    prior, resolved = build_position_prior(
        "free_collision",
        dataset_name="balls",
        block_size=5,
        image_size=64,
        edge_dim=8,
        hidden_dim=16,
        n_head=4,
        n_layer=1,
        environment_enabled=False,
        collision_transition_mode="bounded_residual",
        collision_bounded_residual_use_eta=False,
    )
    assert resolved == "free_collision"
    assert prior.collision_transition_mode == "bounded_residual"
    assert prior.bounded_residual_transition is not None
    assert prior.bounded_residual_transition.use_eta is False
