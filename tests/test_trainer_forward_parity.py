import copy
import json
from pathlib import Path

import torch

from train_ddlp import build_model_from_config as build_native_model
from train_ddlp_accelerate import (
    build_model_from_config as build_accelerate_model,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
FRAMEWISE_CONFIG = REPO_ROOT / (
    "configs/experiments/stage2_deterministic_ae_controlled/"
    "stage2_balls_size1p5_vel1p5_dyn3/"
    "ae_k5_framewise_attributes/seed_0.json"
)


def tiny_framewise_config():
    with FRAMEWISE_CONFIG.open() as handle:
        config = json.load(handle)
    config = copy.deepcopy(config)
    config.update(
        {
            "enc_channels": [8, 8, 16],
            "prior_channels": [8, 8, 16],
            "image_size": 32,
            "patch_size": 8,
            "n_kp_enc": 2,
            "n_kp_prior": 2,
            "topk": 2,
            "learned_feature_dim": 3,
            "timestep_horizon": 3,
            "pint_layers": 1,
            "pint_heads": 1,
            "pint_dim": 16,
            "dynamics_relation_dim": 16,
            "proposal_slot_attention_dim": 16,
            "n_proposal_candidates": 4,
            "num_static_frames": 2,
        }
    )
    return config


def test_native_and_accelerate_deterministic_forward_and_loss_match():
    config = tiny_framewise_config()
    torch.manual_seed(29)
    native_model = build_native_model(config).eval()
    torch.manual_seed(29)
    accelerate_model = build_accelerate_model(config).eval()

    video_generator = torch.Generator().manual_seed(31)
    video = torch.rand(1, 4, 3, 32, 32, generator=video_generator)
    forward_kwargs = {
        "deterministic": True,
        "run_dynamics": False,
        "forward_dyn": False,
        "use_tracking_encoder": False,
        "num_static_frames": 2,
        "offset_scale": 0.0,
    }
    native_output = native_model(video, **forward_kwargs)
    accelerate_output = accelerate_model(video, **forward_kwargs)

    for key in ("rec", "mu", "logvar", "mu_scale", "z_scale"):
        assert native_output[key].shape == accelerate_output[key].shape
        assert torch.allclose(
            native_output[key], accelerate_output[key], atol=0.0, rtol=0.0
        ), key

    loss_kwargs = {
        "beta_kl": config["beta_kl"],
        "beta_dyn": config["beta_dyn"],
        "beta_rec": config["beta_rec"],
        "kl_balance": config["kl_balance"],
        "recon_loss_type": "mse",
    }
    native_losses = native_model.calc_elbo_static(
        video, native_output, **loss_kwargs
    )
    accelerate_losses = accelerate_model.calc_elbo_static(
        video, accelerate_output, **loss_kwargs
    )
    assert native_losses.keys() == accelerate_losses.keys()
    for key, native_value in native_losses.items():
        accelerate_value = accelerate_losses[key]
        if torch.is_tensor(native_value):
            assert torch.allclose(
                native_value, accelerate_value, atol=0.0, rtol=0.0
            ), key
        else:
            assert native_value == accelerate_value
