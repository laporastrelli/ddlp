import pytest
import numpy as np
import torch

from eval.run_balls_perturbation_amplification import (
    _assert_exact_oracle_rows,
    _initial_state_for_mode,
    _per_timestep_rmse,
    _select_episode_rows,
    _simulation_window,
    _vector_mse,
)
from eval.metrics.residual_scaling import (
    DEFAULT_RESIDUAL_SCALES,
    local_log_scaling_exponent,
    parse_residual_scales,
    persistent_saturation_time,
)
from eval.balls_interaction_simulator import BallsInteractionSimulator
from eval.metrics.perturbation_correlations import (
    direct_frame_rmse,
    direct_position_rmse,
    error_curve_correlations,
    frame_error_curves,
    position_error_curves,
)
from eval.summarize_balls_perturbation_amplification import (
    _aggregate,
    _display_token,
    _position_mse_per_timestep,
)
from modules.motion_priors.base import PositionMotionPrior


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


def test_episode_selection_excludes_dataset_episode_ids_before_truncation():
    residuals = {"episode_indices": np.asarray([10, 20, 30, 40])}

    rows = _select_episode_rows(
        residuals,
        episodes=None,
        exclude_episode_ids="20,40",
        max_episodes=1,
    )

    np.testing.assert_array_equal(rows, [0])


def test_episode_selection_applies_exclusions_to_explicit_selection():
    residuals = {"episode_indices": np.asarray([10, 20, 30, 40])}

    rows = _select_episode_rows(
        residuals,
        episodes="40,30,20",
        exclude_episode_ids="20,40",
        max_episodes=None,
    )

    np.testing.assert_array_equal(rows, [2])


def test_display_token_hyphenates_machine_names():
    assert _display_token("posterior_residual") == "posterior-residual"
    assert _display_token("position_velocity") == "position-velocity"


def _simulator_without_renderer():
    simulator = BallsInteractionSimulator.__new__(BallsInteractionSimulator)
    simulator.canvas_size = (64, 64)
    simulator.camera_size = (64, 64)
    simulator.updates_per_second = 10
    simulator.interaction = True
    simulator.round_position = False
    simulator.shape_dir = None
    simulator.shape_images = []
    return simulator


def _simulate_two_states(simulator, positions, velocities, sizes):
    num_objects = len(positions)
    return simulator.simulate_from_state(
        np.asarray(positions, dtype=np.float64),
        np.asarray(velocities, dtype=np.float64),
        np.repeat(np.asarray(sizes, dtype=np.float64)[None], 2, axis=0),
        np.ones((2, num_objects), dtype=np.float64),
        np.zeros((2, num_objects, 3), dtype=np.float64),
        np.zeros((2, num_objects), dtype=np.float64),
        num_steps=2,
        layers=np.zeros((2, num_objects), dtype=np.float64),
        present=np.ones((2, num_objects), dtype=np.float64),
        render=False,
        return_events=True,
    )


def test_simulator_event_log_separates_free_flight_and_wall_bounce():
    simulator = _simulator_without_renderer()
    free = _simulate_two_states(
        simulator,
        positions=[[20.0, 20.0]],
        velocities=[[1.0, 0.0]],
        sizes=[2.0],
    )
    assert not free["event_affected_by_transition"].any()
    np.testing.assert_allclose(free["positions"][1, 0], [21.0, 20.0])

    wall = _simulate_two_states(
        simulator,
        positions=[[62.0, 20.0]],
        velocities=[[3.0, 0.0]],
        sizes=[2.0],
    )
    assert wall["wall_bounce_by_transition"][0, 0]
    assert wall["event_affected_by_transition"][0, 0]
    assert not wall["object_collision_by_transition"].any()


def test_simulator_event_log_marks_both_objects_in_collision():
    simulator = _simulator_without_renderer()
    collision = _simulate_two_states(
        simulator,
        positions=[[20.0, 20.0], [25.0, 20.0]],
        velocities=[[3.0, 0.0], [-3.0, 0.0]],
        sizes=[2.0, 2.0],
    )
    np.testing.assert_array_equal(
        collision["object_collision_by_transition"][0],
        [True, True],
    )
    assert not collision["wall_bounce_by_transition"].any()


def test_momentum_only_changes_velocity_but_not_position():
    residuals = {
        "gt_q_px_xy": np.asarray(
            [[[[1.0, 2.0]], [[3.0, 4.0]]]],
            dtype=np.float64,
        ),
        "gt_v_px_xy": np.asarray(
            [[[[0.5, 0.25]], [[0.75, 0.5]]]],
            dtype=np.float64,
        ),
        "pred_q_px_xy": np.zeros((1, 2, 1, 2), dtype=np.float64),
        "posterior_q_px_xy": np.zeros((1, 2, 1, 2), dtype=np.float64),
        "pred_v_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[1.5, 0.25]]]],
            dtype=np.float64,
        ),
        "posterior_v_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[1.0, -0.25]]]],
            dtype=np.float64,
        ),
        "gt_masses": np.asarray([[[2.0], [2.0]]], dtype=np.float64),
    }
    q0, v0 = _initial_state_for_mode(
        residuals=residuals,
        episode_row=0,
        anchor=1,
        mode="momentum_only",
        perturbation_source="posterior_residual",
        rng=np.random.default_rng(0),
    )
    np.testing.assert_allclose(q0, residuals["gt_q_px_xy"][0, 1])
    np.testing.assert_allclose(
        v0,
        residuals["gt_v_px_xy"][0, 1] + [[0.5, 0.5]],
    )


def test_pre_anchor_momentum_injects_anchor_residual_at_previous_state():
    residuals = {
        "gt_q_px_xy": np.asarray(
            [[[[1.0, 2.0]], [[3.0, 4.0]]]],
            dtype=np.float64,
        ),
        "gt_v_px_xy": np.asarray(
            [[[[0.5, 0.25]], [[0.75, 0.5]]]],
            dtype=np.float64,
        ),
        "pred_q_px_xy": np.zeros((1, 2, 1, 2), dtype=np.float64),
        "posterior_q_px_xy": np.zeros((1, 2, 1, 2), dtype=np.float64),
        "pred_v_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[1.5, 0.25]]]],
            dtype=np.float64,
        ),
        "posterior_v_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[1.0, -0.25]]]],
            dtype=np.float64,
        ),
        "gt_masses": np.asarray([[[2.0], [2.0]]], dtype=np.float64),
    }
    q0, v0 = _initial_state_for_mode(
        residuals=residuals,
        episode_row=0,
        anchor=1,
        mode="pre_anchor_momentum",
        perturbation_source="posterior_residual",
        rng=np.random.default_rng(0),
    )

    np.testing.assert_allclose(q0, residuals["gt_q_px_xy"][0, 0])
    np.testing.assert_allclose(
        v0,
        residuals["gt_v_px_xy"][0, 0] + [[0.5, 0.5]],
    )


def test_pre_anchor_momentum_simulates_one_extra_state_then_discards_it():
    assert _simulation_window(
        mode="momentum_only",
        anchor=10,
        comparison_steps=90,
    ) == (10, 90, 0)
    assert _simulation_window(
        mode="pre_anchor_momentum",
        anchor=10,
        comparison_steps=90,
    ) == (9, 91, 1)


def test_scaled_position_velocity_residual_changes_both_channels():
    residuals = {
        "gt_q_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[10.0, 20.0]]]], dtype=np.float64
        ),
        "gt_v_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[2.0, 4.0]]]], dtype=np.float64
        ),
        "pred_q_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[14.0, 18.0]]]], dtype=np.float64
        ),
        "posterior_q_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[12.0, 16.0]]]], dtype=np.float64
        ),
        "pred_v_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[5.0, 9.0]]]], dtype=np.float64
        ),
        "posterior_v_px_xy": np.asarray(
            [[[[0.0, 0.0]], [[1.0, 3.0]]]], dtype=np.float64
        ),
        "gt_masses": np.ones((1, 2, 1), dtype=np.float64),
    }
    q0, v0 = _initial_state_for_mode(
        residuals=residuals,
        episode_row=0,
        anchor=1,
        mode="position_velocity",
        perturbation_source="posterior_residual",
        rng=np.random.default_rng(0),
        residual_scale=0.25,
    )
    np.testing.assert_allclose(q0, [[10.5, 20.5]])
    np.testing.assert_allclose(v0, [[3.0, 5.5]])


class _UnitStepPrior(PositionMotionPrior):
    def __init__(self):
        super().__init__(block_size=2, image_size=64)

    def forward(self, q_history, **kwargs):
        del kwargs
        return {
            "mu": q_history + 1.0,
            "logvar": torch.zeros_like(q_history),
        }


def test_position_prior_first_step_intervention_enters_future_history():
    prior = _UnitStepPrior()
    initial = torch.zeros(1, 2, 1, 2)
    target = torch.full((1, 1, 2), 0.25)
    sampled = prior.sample(
        initial,
        steps=2,
        deterministic=True,
        intervention={
            "step": 0,
            "posterior_target": target,
            "residual_scale": 0.5,
        },
    )
    np.testing.assert_allclose(
        sampled.detach().numpy()[0, :, 0, 0],
        [0.0, 0.0, 0.625, 1.625],
    )


def test_position_prior_every_step_intervention_uses_corrected_history():
    prior = _UnitStepPrior()
    initial = torch.zeros(1, 2, 1, 2)
    targets = torch.tensor([[[[0.25, 0.25]], [[0.5, 0.5]]]])
    sampled = prior.sample(
        initial,
        steps=2,
        deterministic=True,
        intervention={
            "step": 0,
            "posterior_target": targets,
            "residual_scale": 0.5,
        },
    )
    np.testing.assert_allclose(
        sampled.detach().numpy()[0, :, 0, 0],
        [0.0, 0.0, 0.625, 1.0625],
    )


def test_position_prior_rejects_intervention_schedule_beyond_horizon():
    prior = _UnitStepPrior()
    initial = torch.zeros(1, 2, 1, 2)
    targets = torch.zeros(1, 3, 1, 2)
    with pytest.raises(ValueError, match="extends beyond"):
        prior.sample(
            initial,
            steps=2,
            deterministic=True,
            intervention={
                "step": 0,
                "posterior_target": targets,
                "residual_scale": 0.5,
            },
        )


def test_residual_scale_grid_and_response_helpers():
    parsed = parse_residual_scales(
        "0,0.03125,0.0625,0.125,0.25,0.5,0.75,1"
    )
    np.testing.assert_allclose(parsed, DEFAULT_RESIDUAL_SCALES)
    assert persistent_saturation_time(
        [0.0, 0.5, 0.91, 0.95, 0.97],
        1.0,
        persistence=3,
    ) == 2
    centers, exponent = local_log_scaling_exponent(
        np.asarray([0.0, 0.25, 0.5, 1.0]),
        np.asarray(
            [
                [0.0, 0.0],
                [0.0625, 0.125],
                [0.25, 0.5],
                [1.0, 2.0],
            ]
        ),
    )
    assert centers.shape == (2,)
    np.testing.assert_allclose(exponent, 2.0)


def test_stratified_aggregate_uses_subset_specific_denominators():
    rows = [
        {
            "cell": "G",
            "perturbation_source": "posterior_residual",
            "anchor": "11",
            "mode": "position_velocity",
            "episode_row": str(index),
            "episode_index": str(index),
            "num_steps": "70",
            "state_stratum": stratum,
            "learned_position_mse": str(10.0 + index),
            "sim_position_mse": str(5.0 + index),
        }
        for index, stratum in enumerate(
            ["free_flight", "collision_conditioned", "free_flight"]
        )
    ]
    free, _ = _aggregate(rows, state_subset="free_flight")
    assert free[0]["num_episodes"] == 2
    assert free[0]["learned_position_mse_mean"] == pytest.approx(11.0)
    assert free[0]["sim_position_mse_mean"] == pytest.approx(6.0)
    assert free[0]["aggregate_avoidable_position_error_ratio"] == pytest.approx(
        11.0 / 6.0
    )


def test_position_and_frame_correlations_use_episode_time_curves():
    target_positions = np.zeros((2, 3, 1, 2), dtype=np.float64)
    learned_positions = target_positions.copy()
    simulated_positions = target_positions.copy()
    learned_positions[..., 0, 0] = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]]
    simulated_positions[..., 0, 0] = [[2.0, 4.0, 6.0], [4.0, 6.0, 8.0]]
    position_bundle = error_curve_correlations(
        position_error_curves(learned_positions, target_positions),
        position_error_curves(simulated_positions, target_positions),
    )
    assert position_bundle["episode_score_correlation"] == pytest.approx(1.0)
    assert position_bundle[
        "mean_within_episode_temporal_correlation"
    ] == pytest.approx(1.0)
    assert position_bundle[
        "population_mean_curve_correlation"
    ] == pytest.approx(1.0)
    assert direct_position_rmse(
        learned_positions,
        simulated_positions,
    ) > 0.0

    target_frames = np.zeros((2, 3, 1, 1, 1), dtype=np.uint8)
    learned_frames = np.asarray(
        [[[[[1]]], [[[2]]], [[[3]]]], [[[[2]]], [[[3]]], [[[4]]]]],
        dtype=np.uint8,
    )
    simulated_frames = learned_frames * 2
    frame_bundle = error_curve_correlations(
        frame_error_curves(learned_frames, target_frames),
        frame_error_curves(simulated_frames, target_frames),
    )
    assert frame_bundle["episode_score_correlation"] == pytest.approx(1.0)
    assert direct_frame_rmse(learned_frames, simulated_frames) > 0.0
