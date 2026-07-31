import inspect
import json
from pathlib import Path

import pytest

from eval.eval_full_rollout_mse import model_kwargs as rollout_model_kwargs
from models import ObjectDynamicsDLP
from utils.model_config import object_dynamics_model_kwargs


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_CASES = {
    "A": (
        "configs/experiments/matrix_a_g/balls/A/seed_0.json",
        {
            "n_kp_enc": 6,
            "dynamics_prior_type": "legacy",
            "position_prior_type": "legacy",
            "attribute_prior_type": "static_broadcast",
        },
    ),
    "B": (
        "configs/experiments/matrix_a_g/balls/B/seed_0.json",
        {
            "n_kp_enc": 6,
            "dynamics_prior_type": "free_collision",
            "attribute_prior_type": "all_native",
        },
    ),
    "G": (
        "configs/experiments/matrix_a_g_row_g_v4_warmstart/balls/"
        "G_v4_warmstart/seed_0.json",
        {
            "n_kp_enc": 3,
            "dynamics_prior_type": "free_collision",
            "attribute_prior_type": "static_broadcast",
            "content_mode": "burnin_mean",
            "background_mode": "burnin_mean",
            "scale_mode": "proposal_local_head",
        },
    ),
    "fixed_ae": (
        "configs/experiments/stage2_deterministic_ae_controlled/"
        "stage2_balls_size1p5_vel1p5_dyn3/"
        "ae_k5_fixed_attributes_controlled/seed_0.json",
        {
            "n_kp_enc": 5,
            "content_mode": "burnin_mean",
            "background_mode": "burnin_mean",
            "scale_mode": "proposal_local_head",
        },
    ),
    "framewise_ae": (
        "configs/experiments/stage2_deterministic_ae_controlled/"
        "stage2_balls_size1p5_vel1p5_dyn3/"
        "ae_k5_framewise_attributes/seed_0.json",
        {
            "n_kp_enc": 5,
            "content_mode": "framewise_debug",
            "background_mode": "framewise_debug",
            "scale_mode": "proposal_local_head_framewise",
        },
    ),
}


def load_case(name):
    relative_path, expected = CONFIG_CASES[name]
    with (REPO_ROOT / relative_path).open() as handle:
        return json.load(handle), expected


@pytest.mark.parametrize("case_name", CONFIG_CASES)
def test_real_configs_resolve_expected_model_contract(case_name):
    config, expected = load_case(case_name)
    kwargs = object_dynamics_model_kwargs(config)
    for key, value in expected.items():
        assert kwargs[key] == value


@pytest.mark.parametrize("case_name", CONFIG_CASES)
def test_resolved_keys_are_supported_by_object_dynamics_dlp(case_name):
    config, _ = load_case(case_name)
    kwargs = object_dynamics_model_kwargs(config)
    supported = inspect.signature(ObjectDynamicsDLP.__init__).parameters
    assert set(kwargs).issubset(supported)


@pytest.mark.parametrize("case_name", CONFIG_CASES)
def test_primary_rollout_builder_uses_canonical_contract(case_name):
    config, _ = load_case(case_name)
    assert rollout_model_kwargs(config) == object_dynamics_model_kwargs(config)


def test_proposal_scale_initialization_is_in_canonical_contract():
    config, _ = load_case("framewise_ae")
    kwargs = object_dynamics_model_kwargs(config)
    assert kwargs["proposal_scale_head_init"] == config["proposal_scale_head_init"]
    assert (
        kwargs["proposal_scale_residual_init"]
        == config["proposal_scale_residual_init"]
    )
