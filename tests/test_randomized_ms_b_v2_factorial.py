import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.generate_randomized_ms_b_v2_factorial import (
    CONFIG_ROOT,
    generate,
)
from eval.eval_ab_prior_rollout import _resolve_checkpoint
from utils.interleaved_shooting import validate_interleaved_config
from utils.rng_state import capture_rng_state, restore_rng_state


def test_generated_v2_factorial_artifacts_are_current_and_valid():
    registry_path = generate(check=True)
    registry = json.loads(registry_path.read_text())
    assert registry["factorial_axes"] == {
        "latent_scope": ["full_state", "position_only"],
        "activation": ["abrupt", "stratified_linear"],
    }
    seed_zero = [run for run in registry["runs"] if run["seed"] == 0]
    assert {run["cell"] for run in seed_zero} == {
        "B-TF",
        "B-Full-Abrupt-v2",
        "B-Pos-Abrupt",
        "B-Full-Gentle",
        "B-Pos-Gentle",
    }
    for run in registry["runs"]:
        config = json.loads(Path(run["config"]).read_text())
        resolved = validate_interleaved_config(config)
        assert resolved["shooting_objective_version"] == 2
        assert config["train_sequence_length"] == 11
        assert config["require_rng_state_on_resume"] is True
        assert config["validation_horizon"] == 100
        assert config["validation_cond_steps"] == 10
        assert config["eval_im_metrics"] is True
        assert config["pretrained_path"].endswith(
            f"seed_{run['seed']}/stage1/saves/stage1_native_last.pth"
        )


def test_trunks_stop_after_epoch_14_and_use_native_objective():
    registry = json.loads((CONFIG_ROOT / "trunk_registry.json").read_text())
    assert len(registry["runs"]) == 3
    for run in registry["runs"]:
        config = json.loads(Path(run["config"]).read_text())
        assert config["num_epochs"] == 15
        assert config["probabilistic_regime"] == "native"
        assert config["load_model"] is False
        assert run["stage1_checkpoint"].endswith(
            "stage1/saves/stage1_native_last.pth"
        )


def test_rng_state_round_trip_reproduces_all_cpu_streams():
    random.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    state = capture_rng_state()
    expected = (
        random.random(),
        np.random.rand(3),
        torch.rand(3),
    )
    random.random()
    np.random.rand(3)
    torch.rand(3)
    restore_rng_state(state)
    actual = (
        random.random(),
        np.random.rand(3),
        torch.rand(3),
    )
    assert actual[0] == expected[0]
    assert np.array_equal(actual[1], expected[1])
    assert torch.equal(actual[2], expected[2])


def test_rollout_evaluator_resolves_sparse_ms_checkpoint_aliases(tmp_path):
    saves = tmp_path / "saves"
    saves.mkdir()
    expected = saves / "stage1_sparse_ms_best_lpips.pth"
    expected.touch()
    assert _resolve_checkpoint(tmp_path, "best_lpips") == expected
