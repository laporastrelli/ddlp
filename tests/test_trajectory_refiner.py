import copy

import torch

from modules.trajectory_refiner import TrajectoryResidualRefiner
from utils.trajectory_refinement import (
    apply_displacement_residual,
    build_refiner_features,
    decode_refined_positions,
)


def _batch(batch=2, horizon=6, objects=3, content=3, background=3):
    return {
        "d_prior": torch.randn(batch, horizon, objects, 2),
        "q_prior": torch.randn(batch, horizon, objects, 2),
        "q_context_last": torch.randn(batch, objects, 2),
        "static_scale": torch.randn(batch, objects, 2),
        "static_content": torch.randn(batch, objects, content),
        "object_on": torch.ones(batch, objects),
        "background_context": torch.randn(batch, background),
    }


def _refiner(mode, input_dim=15):
    return TrajectoryResidualRefiner(
        input_dim=input_dim,
        hidden_dim=32,
        layers=2,
        heads=4,
        mode=mode,
    ).eval()


def test_zero_initialization_reproduces_prior_for_every_slot():
    batch = _batch()
    features = build_refiner_features(batch)
    refiner = _refiner("causal_one_shot", features.shape[-1])
    residual = refiner(features)
    assert torch.equal(residual, torch.zeros_like(residual))
    refined_d, refined_q = apply_displacement_residual(
        batch["q_context_last"], batch["d_prior"], residual
    )
    expected_q = batch["q_context_last"][:, None] + torch.cumsum(
        batch["d_prior"], dim=1
    )
    assert torch.equal(refined_d, batch["d_prior"])
    assert torch.equal(refined_q, expected_q)


def test_target_residual_reconstructs_posterior_positions():
    q0 = torch.randn(2, 3, 2)
    d_prior = torch.randn(2, 5, 3, 2)
    d_posterior = torch.randn(2, 5, 3, 2)
    residual_target = d_posterior - d_prior
    refined_d, refined_q = apply_displacement_residual(
        q0, d_prior, residual_target
    )
    assert torch.allclose(refined_d, d_posterior)
    assert torch.allclose(
        refined_q, q0[:, None] + torch.cumsum(d_posterior, dim=1)
    )


def test_causal_output_cannot_see_future_but_bidirectional_can():
    torch.manual_seed(5)
    batch = _batch(batch=1, horizon=7)
    features = build_refiner_features(batch)
    causal = _refiner("causal_one_shot", features.shape[-1])
    bidirectional = _refiner("bidirectional_one_shot", features.shape[-1])
    bidirectional.load_state_dict(copy.deepcopy(causal.state_dict()))
    with torch.no_grad():
        causal.residual_head.weight.normal_(std=0.1)
        bidirectional.residual_head.load_state_dict(causal.residual_head.state_dict())
    changed = features.clone()
    changed[:, 5:] += 10.0
    with torch.no_grad():
        causal_before = causal(features)
        causal_after = causal(changed)
        bi_before = bidirectional(features)
        bi_after = bidirectional(changed)
    assert torch.allclose(causal_before[:, :5], causal_after[:, :5], atol=1e-6)
    assert not torch.allclose(bi_before[:, :5], bi_after[:, :5], atol=1e-6)


def test_c_and_d_have_identical_parameters_and_support_variable_horizons():
    torch.manual_seed(9)
    causal = _refiner("causal_one_shot")
    torch.manual_seed(9)
    bidirectional = _refiner("bidirectional_one_shot")
    assert sum(p.numel() for p in causal.parameters()) == sum(
        p.numel() for p in bidirectional.parameters()
    )
    for key, value in causal.state_dict().items():
        assert torch.equal(value, bidirectional.state_dict()[key])
    for horizon in (5, 8, 20, 70):
        features = build_refiner_features(_batch(horizon=horizon))
        assert causal(features).shape == (2, horizon, 3, 2)


def test_object_permutation_equivariance():
    batch = _batch()
    features = build_refiner_features(batch)
    refiner = _refiner("bidirectional_one_shot", features.shape[-1])
    with torch.no_grad():
        refiner.residual_head.weight.normal_(std=0.1)
    permutation = torch.tensor([2, 0, 1])
    with torch.no_grad():
        original = refiner(features)
        permuted = refiner(features[:, :, permutation])
    assert torch.allclose(permuted, original[:, :, permutation], atol=1e-6)


def test_posterior_targets_cannot_enter_refiner_features():
    batch = _batch()
    batch["residual_target"] = torch.randn_like(batch["d_prior"])
    before = build_refiner_features(batch)
    batch["residual_target"] = 1000.0 * torch.randn_like(batch["d_prior"])
    after = build_refiner_features(batch)
    assert torch.equal(before, after)


def test_zero_residual_decode_reproduces_prior_decode():
    class FakeModel:
        def decode_all(
            self, z, z_features, z_bg, obj_on, z_depth=None, z_scale=None
        ):
            signal = z.sum(dim=(1, 2))[:, None, None, None]
            return {"rec": signal.expand(-1, 3, 2, 2)}

    batch, time, objects = 2, 8, 3
    z_out = {
        "z_pos": torch.randn(batch, time, objects, 2),
        "z_features": torch.randn(batch, time, objects, 3),
        "z_bg_features": torch.randn(batch, time, 3),
        "z_obj_on": torch.ones(batch, time, objects),
        "z_depth": torch.zeros(batch, time, objects, 1),
        "z_scale": torch.ones(batch, time, objects, 2),
    }
    model = FakeModel()
    flat = z_out["z_pos"].reshape(batch * time, objects, 2)
    prior = model.decode_all(
        flat,
        z_out["z_features"].reshape(batch * time, objects, 3),
        z_out["z_bg_features"].reshape(batch * time, 3),
        z_out["z_obj_on"].reshape(batch * time, objects),
        z_depth=z_out["z_depth"].reshape(batch * time, objects, 1),
        z_scale=z_out["z_scale"].reshape(batch * time, objects, 2),
    )["rec"].reshape(batch, time, 3, 2, 2)
    refined, _ = decode_refined_positions(
        model, z_out, z_out["z_pos"][:, 3:], cond_steps=3
    )
    assert torch.equal(refined, prior)
