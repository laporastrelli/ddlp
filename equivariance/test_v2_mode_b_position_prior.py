import torch

from modules.position_dynamics import V2ModeBPositionPrior
from utils.loss_functions import calc_kl_diag_gaussians
from utils.variance_utils import bounded_logvar_parameters


def _build_prior():
    torch.manual_seed(7)
    model = V2ModeBPositionPrior(
        block_size=8,
        relation_dim=16,
        hidden_dim=32,
        n_head=4,
        n_layer=2,
        dropout=0.0,
        temporal_relative_bias=True,
        particle_index_bias=False,
        image_size=64,
        std_min_px=0.1,
        std_init_px=0.5,
        std_max_px=4.0,
    )
    model.eval()
    return model


def test_translation_equivariance_and_variance_invariance():
    model = _build_prior()
    q = 0.1 * torch.randn(2, 6, 3, 2)
    shift = torch.tensor([0.35, -0.2]).view(1, 1, 1, 2)

    out = model(q)
    shifted = model(q + shift)

    torch.testing.assert_close(shifted["mu"], out["mu"] + shift)
    torch.testing.assert_close(shifted["logvar"], out["logvar"])


def test_slot_permutation_equivariance():
    model = _build_prior()
    q = 0.1 * torch.randn(2, 6, 3, 2)
    permutation = torch.tensor([2, 0, 1])

    out = model(q)
    permuted = model(q[:, :, permutation])

    torch.testing.assert_close(
        permuted["mu"], out["mu"][:, :, permutation]
    )
    torch.testing.assert_close(
        permuted["logvar"], out["logvar"][:, :, permutation]
    )


def test_temporal_attention_is_causal():
    model = _build_prior()
    q = 0.1 * torch.randn(1, 6, 3, 2)
    changed_future = q.clone()
    changed_future[:, 4:] += 3.0

    out = model(q)
    changed = model(changed_future)

    torch.testing.assert_close(out["mu"][:, :4], changed["mu"][:, :4])
    torch.testing.assert_close(
        out["logvar"][:, :4], changed["logvar"][:, :4]
    )


def test_joint_kl_updates_posterior_and_prior():
    mu_q = torch.randn(2, 3, 2, requires_grad=True)
    logvar_q = torch.full_like(mu_q, 0.2, requires_grad=True)
    mu_p = torch.randn(2, 3, 2, requires_grad=True)
    logvar_p = torch.full_like(mu_p, -0.1, requires_grad=True)

    loss = calc_kl_diag_gaussians(
        mu_q, logvar_q, mu_p, logvar_p
    ).mean()
    loss.backward()

    assert mu_q.grad is not None and mu_q.grad.abs().sum() > 0
    assert logvar_q.grad is not None and logvar_q.grad.abs().sum() > 0
    assert mu_p.grad is not None and mu_p.grad.abs().sum() > 0
    assert logvar_p.grad is not None and logvar_p.grad.abs().sum() > 0


def test_pixel_logvar_bounds_are_ordered():
    logvar_min, logvar_init, logvar_max, _ = bounded_logvar_parameters(
        image_size=64,
        std_min_px=0.1,
        std_init_px=0.5,
        std_max_px=4.0,
    )
    assert logvar_min < logvar_init < logvar_max
