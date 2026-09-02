import json
from pathlib import Path

import pytest
import torch

from modules.attribute_dynamics import AttributeDynamicsDLP
from utils.model_config import object_dynamics_model_kwargs


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = (
    REPO_ROOT
    / "configs"
    / "experiments"
    / "matrix_b_native_delta_attribute_history"
    / "balls"
)
CELLS = {
    "B_native_delta_no_depth_no_transparency_full_history": 10,
    "B_native_delta_no_depth_no_transparency_markov1": 1,
}
A_CELL = "A_legacy_no_depth_no_transparency_matched"
POSITION_VELOCITY_CELL = (
    "B_position_velocity_native_delta_no_depth_no_transparency_full_history"
)


def make_module(history_length):
    torch.manual_seed(7)
    return AttributeDynamicsDLP(
        features_dim=3,
        bg_features_dim=3,
        hidden_dim=16,
        projection_dim=16,
        mode="all_native",
        n_head=1,
        n_layer=1,
        block_size=4,
        history_length=history_length,
        dropout=0.0,
        use_depth=False,
        use_transparency=False,
        use_scale=True,
    ).eval()


def make_inputs():
    torch.manual_seed(11)
    return (
        torch.randn(2, 3, 2, 2),
        torch.randn(2, 3, 2, 2),
        torch.ones(2, 3, 2),
        torch.zeros(2, 3, 2, 1),
        torch.randn(2, 3, 2, 3),
        torch.randn(2, 3, 3),
    )


def test_first_order_outputs_do_not_depend_on_earlier_frames():
    module = make_module(history_length=1)
    inputs = make_inputs()
    changed = tuple(value.clone() for value in inputs)
    for value in changed:
        value[:, 0] = value[:, 0] + 5.0

    with torch.no_grad():
        original_output = module(*inputs)
        changed_output = module(*changed)

    for key, original in original_output.items():
        changed_value = changed_output[key]
        if original is None:
            assert changed_value is None
            continue
        assert original.shape[1] == 3
        assert torch.allclose(
            original[:, 1:], changed_value[:, 1:], atol=1e-6, rtol=1e-6
        ), key
    assert not torch.allclose(
        original_output["mu_features"][:, 0],
        changed_output["mu_features"][:, 0],
    )


def test_full_history_preserves_sequence_shape():
    module = make_module(history_length=4)
    inputs = make_inputs()
    with torch.no_grad():
        output = module(*inputs)
    assert output["mu_features"].shape == (2, 3, 2, 3)
    assert output["mu_bg_features"].shape == (2, 3, 3)
    assert output["mu_scale"].shape == (2, 3, 2, 2)


def test_only_first_order_or_full_history_is_accepted():
    with pytest.raises(ValueError, match="first-order"):
        make_module(history_length=2)


@pytest.mark.parametrize("cell,history_length", CELLS.items())
def test_b_native_delta_configs_resolve_requested_contract(
    cell, history_length
):
    config_path = CONFIG_ROOT / cell / "seed_0.json"
    config = json.loads(config_path.read_text())
    kwargs = object_dynamics_model_kwargs(config)

    assert kwargs["position_prior_type"] == "position_only_native_delta"
    assert kwargs["attribute_prior_type"] == "all_native"
    assert kwargs["attribute_dynamics_history_length"] == history_length
    assert kwargs["use_depth"] is False
    assert kwargs["use_transparency"] is False
    assert kwargs["use_scale"] is True
    assert config["n_kp_enc"] == 6
    assert config["num_epochs"] == 75
    assert config["accelerate_num_processes"] == 2
    assert config["max_train_steps"] is None
    assert config["load_model"] is False
    assert config["pretrained_path"] is None


def test_b_native_delta_configs_only_differ_in_ablation_fields():
    configs = []
    for cell in CELLS:
        path = CONFIG_ROOT / cell / "seed_0.json"
        configs.append(json.loads(path.read_text()))

    ignored = {
        "attribute_dynamics_history_length",
        "experiment_cell",
        "output_dir",
        "run_prefix",
        "stage2_output_dir",
    }
    assert {
        key
        for key in configs[0]
        if key not in ignored and configs[0][key] != configs[1][key]
    } == set()


def test_position_velocity_cell_b_is_a_strict_motion_prior_ablation():
    baseline = json.loads(
        (
            CONFIG_ROOT
            / "B_native_delta_no_depth_no_transparency_full_history"
            / "seed_0.json"
        ).read_text()
    )
    candidate = json.loads(
        (CONFIG_ROOT / POSITION_VELOCITY_CELL / "seed_0.json").read_text()
    )
    allowed_differences = {
        "accelerate_num_processes",
        "dynamics_prior_type",
        "experiment_cell",
        "output_dir",
        "position_prior_type",
        "resolved_position_prior_type",
        "run_prefix",
        "stage2_output_dir",
    }
    differing_keys = {
        key
        for key in set(baseline) | set(candidate)
        if baseline.get(key) != candidate.get(key)
    }
    assert differing_keys == allowed_differences
    assert candidate["position_prior_type"] == (
        "position_velocity_native_delta"
    )
    assert candidate["dynamics_prior_type"] == (
        "position_velocity_native_delta"
    )
    assert candidate["resolved_position_prior_type"] == (
        "position_velocity_native_delta"
    )

    kwargs = object_dynamics_model_kwargs(candidate)
    assert kwargs["position_prior_type"] == (
        "position_velocity_native_delta"
    )
    assert kwargs["attribute_prior_type"] == "all_native"
    assert kwargs["attribute_dynamics_history_length"] == 10
    assert kwargs["use_depth"] is False
    assert kwargs["use_transparency"] is False
    assert candidate["num_epochs"] == 75
    assert candidate["accelerate_num_processes"] == 1
    assert candidate["load_model"] is False
    assert candidate["pretrained_path"] is None


def test_disabled_attributes_are_removed_from_native_prediction_contract():
    module = make_module(history_length=1)
    output = module(*make_inputs())

    assert module.predicted_fields == {"features", "background", "scale"}
    assert output["mu_depth"] is None
    assert output["logvar_depth"] is None
    assert output["obj_on_a"] is None
    assert output["obj_on_b"] is None


@pytest.mark.parametrize("deterministic", [True, False])
def test_disabled_attributes_remain_canonical_during_rollout(deterministic):
    module = make_module(history_length=1)
    q, scale, obj_on, depth, features, background = make_inputs()
    q = torch.cat([q, torch.full_like(q[:, :1], 9.0)], dim=1)
    obj_on = torch.full_like(obj_on, 0.25)
    depth = torch.full_like(depth, 3.0)

    with torch.no_grad():
        (
            scale_out,
            obj_on_out,
            depth_out,
            features_out,
            background_out,
        ) = module.sample_with_positions(
            q,
            scale,
            obj_on,
            depth,
            features,
            background,
            steps=1,
            deterministic=deterministic,
        )

    assert scale_out.shape[1] == 4
    assert features_out.shape[1] == 4
    assert background_out.shape[1] == 4
    assert torch.equal(obj_on_out[:, -1], torch.ones_like(obj_on_out[:, -1]))
    assert torch.equal(depth_out[:, -1], torch.zeros_like(depth_out[:, -1]))


@pytest.mark.parametrize(
    ("history_length", "expected_position_indices", "expected_attribute_indices"),
    [
        (1, [3], [2]),
        (4, [1, 2, 3], [0, 1, 2]),
    ],
)
def test_rollout_attribute_prior_consumes_current_predicted_position(
    history_length,
    expected_position_indices,
    expected_attribute_indices,
):
    module = make_module(history_length=history_length)
    q, scale, obj_on, depth, features, background = make_inputs()
    q = torch.cat([q, torch.full_like(q[:, :1], 9.0)], dim=1)
    captured = {}

    def capture_forward(
        q_input,
        scale_input,
        obj_on_input,
        depth_input,
        features_input,
        background_input,
    ):
        captured["q"] = q_input.clone()
        captured["scale"] = scale_input.clone()
        return {
            "mu_features": torch.zeros_like(features_input),
            "logvar_features": torch.zeros_like(features_input),
            "mu_bg_features": torch.zeros_like(background_input),
            "logvar_bg_features": torch.zeros_like(background_input),
            "mu_scale": torch.zeros_like(scale_input),
            "logvar_scale": torch.zeros_like(scale_input),
            "mu_depth": None,
            "logvar_depth": None,
            "obj_on_a": None,
            "obj_on_b": None,
        }

    module.forward = capture_forward
    module.sample_with_positions(
        q,
        scale,
        obj_on,
        depth,
        features,
        background,
        steps=1,
        deterministic=True,
    )

    assert torch.equal(captured["q"], q[:, expected_position_indices])
    assert torch.equal(captured["scale"], scale[:, expected_attribute_indices])
    assert torch.equal(captured["q"][:, -1], q[:, 3])



def test_matched_cell_a_differs_from_full_history_b_only_by_prior_mode():
    full_history = json.loads(
        (
            CONFIG_ROOT
            / "B_native_delta_no_depth_no_transparency_full_history"
            / "seed_0.json"
        ).read_text()
    )
    cell_a = json.loads(
        (CONFIG_ROOT / A_CELL / "seed_0.json").read_text()
    )
    allowed_differences = {
        "dynamics_prior_type",
        "experiment_cell",
        "output_dir",
        "position_prior_type",
        "resolved_position_prior_type",
        "run_prefix",
        "stage2_output_dir",
    }
    differing_keys = {
        key
        for key in set(full_history) | set(cell_a)
        if full_history.get(key) != cell_a.get(key)
    }
    assert differing_keys == allowed_differences

    kwargs = object_dynamics_model_kwargs(cell_a)
    assert kwargs["position_prior_type"] == "legacy"
    assert kwargs["attribute_prior_type"] == "all_native"
    assert kwargs["attribute_dynamics_history_length"] == 10
    assert kwargs["use_depth"] is False
    assert kwargs["use_transparency"] is False
    assert cell_a["num_epochs"] == 75
    assert cell_a["accelerate_num_processes"] == 2
    assert cell_a["max_train_steps"] is None
    assert cell_a["load_model"] is False
    assert cell_a["pretrained_path"] is None


def test_generated_registry_contains_exact_three_job_comparison():
    registry = json.loads(
        (CONFIG_ROOT.parent / "run_registry.json").read_text()
    )
    runs = registry["runs"]
    assert len(runs) == 3
    assert {run["cell"] for run in runs} == set(CELLS) | {A_CELL}
    assert all(run["num_epochs"] == 75 for run in runs)
    assert all(run["accelerate_num_processes"] == 2 for run in runs)
    assert all(run["initialization"] == "scratch" for run in runs)
