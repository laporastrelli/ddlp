import pytest
import numpy as np

from eval.run_balls_perturbation_amplification import (
    _assert_exact_oracle_rows,
    _per_timestep_rmse,
    _vector_mse,
)
from eval.summarize_balls_perturbation_amplification import (
    _display_token,
    _position_mse_per_timestep,
)


def test_vector_mse_matches_squared_euclidean_convention():
    predicted = np.asarray([[[3.0, 4.0]]])
    target = np.zeros_like(predicted)

    assert _vector_mse(predicted, target) == pytest.approx(25.0)
    np.testing.assert_allclose(_per_timestep_rmse(predicted, target), [5.0])


def test_exact_oracle_gate_accepts_only_zero_errors():
    exact = {
        "episode_index": 0,
        "sim_position_mse": 0.0,
        "sim_velocity_mse": 0.0,
        "sim_overlap_mismatch_count": 0,
        "sim_overlap_mismatch_rate": 0.0,
        "sim_frame_mse": 0.0,
    }
    _assert_exact_oracle_rows(
        [exact],
        cell="G",
        anchor=11,
        require_frames=True,
    )

    inexact = {**exact, "sim_position_mse": 1.0e-16}
    with pytest.raises(RuntimeError, match="Exact oracle replay gate failed"):
        _assert_exact_oracle_rows(
            [inexact],
            cell="G",
            anchor=11,
            require_frames=True,
        )


def test_position_mse_per_timestep_uses_squared_euclidean_distance():
    predicted = np.asarray(
        [
            [
                [[3.0, 4.0], [0.0, 2.0]],
                [[0.0, 0.0], [6.0, 8.0]],
            ]
        ]
    )
    target = np.zeros_like(predicted)

    np.testing.assert_allclose(
        _position_mse_per_timestep(predicted, target),
        [14.5, 50.0],
    )


def test_display_token_hyphenates_machine_names():
    assert _display_token("posterior_residual") == "posterior-residual"
    assert _display_token("position_velocity") == "position-velocity"
