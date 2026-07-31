import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from train_ddlp import build_model_from_config as build_native_model
from train_ddlp_accelerate import (
    build_model_from_config as build_accelerate_model,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "A": "configs/experiments/matrix_a_g/balls/A/seed_0.json",
    "B": "configs/experiments/matrix_a_g/balls/B/seed_0.json",
    "G": (
        "configs/experiments/matrix_a_g_row_g_v4_warmstart/balls/"
        "G_v4_warmstart/seed_0.json"
    ),
    "fixed_ae": (
        "configs/experiments/stage2_deterministic_ae_controlled/"
        "stage2_balls_size1p5_vel1p5_dyn3/"
        "ae_k5_fixed_attributes_controlled/seed_0.json"
    ),
    "framewise_ae": (
        "configs/experiments/stage2_deterministic_ae_controlled/"
        "stage2_balls_size1p5_vel1p5_dyn3/"
        "ae_k5_framewise_attributes/seed_0.json"
    ),
}

STATE_SCHEMA_SHA256 = {
    "A": "139aaff55dfd1117f0aa20a57cb6294db458f70745b5ee5be0b52818dc1cbaa4",
    "B": "da03f173a71e54875adb3ccb8ea9e9557acacc91eb1a379607c2aa1f069a17a2",
    "G": "b50ad61451ec51ddd24cedd856e2c244e9f489823968a39ecad96f7c01d68f7a",
    "fixed_ae": (
        "85d527d8c82f56dbd9ee8ef3e0a9493b057f229528276f98b1f9342c66f5b588"
    ),
    "framewise_ae": (
        "85d527d8c82f56dbd9ee8ef3e0a9493b057f229528276f98b1f9342c66f5b588"
    ),
}



def tiny_config(case_name):
    with (REPO_ROOT / CONFIGS[case_name]).open() as handle:
        config = json.load(handle)
    config = copy.deepcopy(config)
    config.update(
        {
            "enc_channels": [8, 8, 16],
            "prior_channels": [8, 8, 16],
            "image_size": 32,
            "patch_size": 8,
            "learned_feature_dim": 3,
            "pint_layers": 1,
            "pint_heads": 1,
            "pint_dim": 16,
            "dynamics_relation_dim": 16,
            "velocity_smoother_d_model": 16,
            "velocity_smoother_d_state": 16,
            "proposal_slot_attention_dim": 16,
            "n_proposal_candidates": max(8, int(config["n_kp_enc"])),
        }
    )
    return config


@pytest.mark.parametrize("case_name", CONFIGS)
def test_native_and_accelerate_build_identical_seeded_models(case_name):
    config = tiny_config(case_name)
    torch.manual_seed(123)
    native_model = build_native_model(config)
    native_state = {
        key: value.detach().clone()
        for key, value in native_model.state_dict().items()
    }
    schema_payload = [
        (key, list(value.shape), str(value.dtype))
        for key, value in native_state.items()
    ]
    schema_digest = hashlib.sha256(
        json.dumps(schema_payload, separators=(",", ":")).encode()
    ).hexdigest()
    assert schema_digest == STATE_SCHEMA_SHA256[case_name]

    torch.manual_seed(123)
    accelerate_model = build_accelerate_model(config)
    accelerate_state = accelerate_model.state_dict()

    assert type(native_model) is type(accelerate_model)
    assert native_state.keys() == accelerate_state.keys()
    for key, native_value in native_state.items():
        assert torch.equal(native_value, accelerate_state[key]), key

    for attribute in (
        "content_mode",
        "background_mode",
        "scale_mode",
        "attribute_prior_type",
        "dynamics_prior_type",
        "position_prior_type",
        "uses_factorized_position_prior",
    ):
        assert getattr(native_model, attribute) == getattr(
            accelerate_model, attribute
        )
