import numpy as np

from eval.balls_interaction_simulator import BallsInteractionSimulator
from eval.generate_balls_variable_difficulty_test_sets import (
    COLLISION_FREE_CLEARANCE_MARGIN_PX,
    RADIUS_PX,
    _crossing_collision_free_initial_state,
    _crossing_controlled_initial_state,
    _easy_initial_state,
    _event_summary,
    _medium_initial_state,
    _parallel_staggered_controlled_initial_state,
    _parallel_staggered_initial_state,
    _pairwise_min_distance,
    _simulate_candidate,
    _speed3_tilted_medium_initial_state,
    _static_attributes,
    _trajectory_min_pairwise_distance,
)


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


def test_easy_structured_has_equal_spacing_and_no_object_collision():
    rng = np.random.default_rng(7)
    positions, velocities, _ = _easy_initial_state(rng)
    attributes = _static_attributes(rng, sequence_length=100)
    simulation = _simulate_candidate(
        simulator=_simulator_without_renderer(),
        positions=positions,
        velocities=velocities,
        attributes=attributes,
        sequence_length=100,
        render=False,
    )

    assert _pairwise_min_distance(positions) == 24.0
    np.testing.assert_allclose(np.linalg.norm(velocities, axis=-1), 3.0)
    assert _event_summary(simulation)["first_object_collision_frame"] == -1


def test_controlled_medium_is_maximally_separated_and_hits_target_frame():
    rng = np.random.default_rng(11)
    attributes = _static_attributes(rng, sequence_length=100)
    simulator = _simulator_without_renderer()

    for _ in range(20):
        positions, velocities, design = _medium_initial_state(
            rng,
            first_collision_window=(50, 70),
        )
        simulation = _simulate_candidate(
            simulator=simulator,
            positions=positions,
            velocities=velocities,
            attributes=attributes,
            sequence_length=100,
            render=False,
        )
        events = _event_summary(simulation)
        assert _pairwise_min_distance(positions) == 48.0
        assert events["first_object_collision_frame"] == design[
            "target_first_collision_frame"
        ]
        assert 50 <= events["first_object_collision_frame"] <= 70
        assert np.all(np.linalg.norm(velocities, axis=-1) < 3.0)


def test_speed3_tilted_medium_hits_target_frame_at_full_speed():
    rng = np.random.default_rng(19)
    attributes = _static_attributes(rng, sequence_length=960)
    simulator = _simulator_without_renderer()

    for _ in range(21):
        positions, velocities, design = _speed3_tilted_medium_initial_state(
            rng,
            first_collision_window=(50, 70),
        )
        simulation = _simulate_candidate(
            simulator=simulator,
            positions=positions,
            velocities=velocities,
            attributes=attributes,
            sequence_length=960,
            render=False,
        )
        events = _event_summary(simulation)
        np.testing.assert_allclose(np.linalg.norm(velocities, axis=-1), 3.0)
        assert events["first_object_collision_frame"] == design[
            "target_first_collision_frame"
        ]
        assert 50 <= events["first_object_collision_frame"] <= 70


def test_parallel_staggered_is_collision_free_at_full_speed():
    rng = np.random.default_rng(23)
    attributes = _static_attributes(rng, sequence_length=960)
    simulator = _simulator_without_renderer()

    for _ in range(10):
        positions, velocities, design = _parallel_staggered_initial_state(rng)
        simulation = _simulate_candidate(
            simulator=simulator,
            positions=positions,
            velocities=velocities,
            attributes=attributes,
            sequence_length=960,
            render=False,
        )
        events = _event_summary(simulation)
        np.testing.assert_allclose(np.linalg.norm(velocities, axis=-1), 3.0)
        assert len(set(design["initial_longitudinal_positions_px"])) == 3
        assert events["first_object_collision_frame"] == -1
        assert _trajectory_min_pairwise_distance(simulation["positions"]) >= 24.0


def test_crossing_collision_free_constructor_has_accepted_phases():
    rng = np.random.default_rng(29)
    attributes = _static_attributes(rng, sequence_length=960)
    simulator = _simulator_without_renderer()
    accepted = 0

    for _ in range(300):
        positions, velocities, design = _crossing_collision_free_initial_state(rng)
        simulation = _simulate_candidate(
            simulator=simulator,
            positions=positions,
            velocities=velocities,
            attributes=attributes,
            sequence_length=960,
            render=False,
        )
        events = _event_summary(simulation)
        clearance = _trajectory_min_pairwise_distance(simulation["positions"])
        if (
            events["first_object_collision_frame"] == -1
            and clearance >= 2.0 * RADIUS_PX + COLLISION_FREE_CLEARANCE_MARGIN_PX
        ):
            accepted += 1
        if accepted == 5:
            break

    assert accepted == 5
    assert design["geometric_path_intersections"] == 2
    np.testing.assert_allclose(np.linalg.norm(velocities, axis=-1), 3.0)


def test_parallel_staggered_controlled_has_late_collision_candidates():
    rng = np.random.default_rng(31)
    attributes = _static_attributes(rng, sequence_length=960)
    simulator = _simulator_without_renderer()
    accepted = 0

    for _ in range(100):
        positions, velocities, _ = _parallel_staggered_controlled_initial_state(
            rng,
            first_collision_window=(50, 70),
        )
        simulation = _simulate_candidate(
            simulator=simulator,
            positions=positions,
            velocities=velocities,
            attributes=attributes,
            sequence_length=960,
            render=False,
        )
        first = _event_summary(simulation)["first_object_collision_frame"]
        accepted += int(50 <= first <= 70)

    assert accepted >= 50
    np.testing.assert_allclose(np.linalg.norm(velocities, axis=-1), 3.0)


def test_crossing_controlled_has_late_collision_candidates():
    rng = np.random.default_rng(37)
    attributes = _static_attributes(rng, sequence_length=960)
    simulator = _simulator_without_renderer()
    accepted = 0

    for _ in range(1000):
        positions, velocities, _ = _crossing_controlled_initial_state(
            rng,
            first_collision_window=(50, 70),
        )
        if _pairwise_min_distance(positions) < 2.0 * RADIUS_PX:
            continue
        simulation = _simulate_candidate(
            simulator=simulator,
            positions=positions,
            velocities=velocities,
            attributes=attributes,
            sequence_length=960,
            render=False,
        )
        first = _event_summary(simulation)["first_object_collision_frame"]
        accepted += int(50 <= first <= 70)
        if accepted == 5:
            break

    assert accepted == 5
    np.testing.assert_allclose(np.linalg.norm(velocities, axis=-1), 3.0)


def test_ball_radius_matches_original_generator():
    assert RADIUS_PX == 8.0
