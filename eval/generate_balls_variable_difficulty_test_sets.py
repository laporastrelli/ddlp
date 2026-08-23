#!/usr/bin/env python3
"""Generate controlled BALLS_INTERACTION datasets of varying difficulty."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.balls_interaction_simulator import (  # noqa: E402
    BallsInteractionSimulator,
    DEFAULT_GSWM_ROOT,
)


PRIMARY_SET_NAMES = (
    "easy_structured",
    "generated_not_delayed_le10",
    "generated_delayed_11_20",
    "controlled_medium_speed3_tilted",
)
STRUCTURED_AUGMENTATION_SET_NAMES = (
    "structured_parallel_staggered",
    "structured_crossing_collision_free",
    "controlled_parallel_staggered_50_70",
    "controlled_crossing_50_70",
)
LEGACY_SET_NAMES = (
    "within_support_delayed",
    "controlled_medium",
)
SET_NAMES = (
    PRIMARY_SET_NAMES
    + STRUCTURED_AUGMENTATION_SET_NAMES
    + LEGACY_SET_NAMES
)
DEFAULT_OUTPUT_ROOT = Path(
    "/data2/users/lr4617/ddlp/data/"
    "BALLS_INTERACTION_VARIABLE_DIFFICULTY"
)
DEFAULT_SOURCE_ROOT = Path(
    "/data2/users/lr4617/ddlp/data/BALLS_INTERACTION"
)

NUM_OBJECTS = 3
CANVAS_SIZE = (64, 64)
RADIUS_PX = 8.0
ORIGINAL_SPEED_PX = 3.0
UPDATES_PER_FRAME = 10
COLLISION_FREE_CLEARANCE_MARGIN_PX = 0.5
ORIGINAL_COLORS = np.asarray(
    [
        [0.0, 0.0, 1.0],  # blue
        [1.0, 0.0, 0.0],  # red
        [1.0, 1.0, 0.0],  # yellow
        [1.0, 0.0, 1.0],  # fuchsia
        [0.0, 1.0, 1.0],  # aqua
    ],
    dtype=np.float64,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Original BALLS_INTERACTION root recorded as the hard reference.",
    )
    parser.add_argument(
        "--gswm-root",
        type=Path,
        default=DEFAULT_GSWM_ROOT,
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=(*SET_NAMES, "all"),
        default=["all"],
    )
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--sequence-length", type=int, default=100)
    parser.add_argument(
        "--split-name",
        choices=("train", "val", "test"),
        default="test",
        help="HDF5 split filename to create. Default: test.",
    )
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument(
        "--not-delayed-window",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        default=(1, 10),
    )
    parser.add_argument(
        "--delayed-window",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        default=(11, 20),
    )
    parser.add_argument(
        "--medium-window",
        type=int,
        nargs=2,
        metavar=("FIRST", "LAST"),
        default=(50, 70),
    )
    parser.add_argument("--max-candidates", type=int, default=100_000)
    parser.add_argument(
        "--compression",
        choices=("lzf", "gzip", "none"),
        default="lzf",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if args.sequence_length < 2:
        raise ValueError("--sequence-length must be at least 2")
    if args.max_candidates < args.num_samples:
        raise ValueError("--max-candidates must be at least --num-samples")
    for name, window in (
        ("not-delayed", args.not_delayed_window),
        ("delayed", args.delayed_window),
        ("medium", args.medium_window),
    ):
        first, last = map(int, window)
        if first < 1 or first > last or last >= args.sequence_length:
            raise ValueError(
                f"Invalid {name} collision window {window} for "
                f"sequence length {args.sequence_length}"
            )


def _selected_sets(values: list[str]) -> list[str]:
    return (
        list(PRIMARY_SET_NAMES + STRUCTURED_AUGMENTATION_SET_NAMES)
        if "all" in values
        else list(dict.fromkeys(values))
    )


def _static_attributes(
    rng: np.random.Generator,
    *,
    sequence_length: int,
) -> dict[str, np.ndarray]:
    color_indices = rng.integers(0, len(ORIGINAL_COLORS), size=NUM_OBJECTS)
    colors = ORIGINAL_COLORS[color_indices]
    return {
        "sizes": np.full(
            (sequence_length, NUM_OBJECTS), RADIUS_PX, dtype=np.float64
        ),
        "masses": np.ones(
            (sequence_length, NUM_OBJECTS), dtype=np.float64
        ),
        "colors": np.repeat(colors[None], sequence_length, axis=0),
        "shapes": np.zeros(
            (sequence_length, NUM_OBJECTS), dtype=np.float64
        ),
        "layers": np.zeros(
            (sequence_length, NUM_OBJECTS), dtype=np.float64
        ),
        "present": np.ones(
            (sequence_length, NUM_OBJECTS), dtype=np.float64
        ),
    }


def _random_original_initial_state(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    low = np.asarray([RADIUS_PX, RADIUS_PX], dtype=np.float64)
    high = np.asarray(
        [CANVAS_SIZE[1] - RADIUS_PX, CANVAS_SIZE[0] - RADIUS_PX],
        dtype=np.float64,
    )
    positions = []
    placement_attempts = 0
    while len(positions) < NUM_OBJECTS:
        placement_attempts += 1
        if placement_attempts > 10_000:
            raise RuntimeError("Could not sample a non-overlapping initial state")
        candidate = rng.uniform(low=low, high=high)
        if all(
            np.linalg.norm(candidate - existing) >= 2.0 * RADIUS_PX
            for existing in positions
        ):
            positions.append(candidate)

    directions = rng.normal(size=(NUM_OBJECTS, 2))
    norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    while np.any(norms <= np.finfo(np.float64).eps):
        bad = norms[:, 0] <= np.finfo(np.float64).eps
        directions[bad] = rng.normal(size=(int(bad.sum()), 2))
        norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    velocities = directions / norms * ORIGINAL_SPEED_PX
    return (
        np.asarray(positions, dtype=np.float64),
        velocities.astype(np.float64),
        {"target_first_collision_frame": None},
    )


def _easy_initial_state(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    travel_coordinate = rng.uniform(
        RADIUS_PX,
        CANVAS_SIZE[1] - RADIUS_PX,
    )
    transverse = np.linspace(
        RADIUS_PX,
        CANVAS_SIZE[0] - RADIUS_PX,
        NUM_OBJECTS,
        dtype=np.float64,
    )
    positions = np.stack(
        [np.full(NUM_OBJECTS, travel_coordinate), transverse],
        axis=-1,
    )
    direction = -1.0 if rng.integers(0, 2) == 0 else 1.0
    velocities = np.repeat(
        np.asarray([[direction * ORIGINAL_SPEED_PX, 0.0]]),
        NUM_OBJECTS,
        axis=0,
    )
    axis = "horizontal"
    if rng.integers(0, 2) == 1:
        positions = positions[:, ::-1]
        velocities = velocities[:, ::-1]
        axis = "vertical"
    permutation = rng.permutation(NUM_OBJECTS)
    return (
        positions[permutation],
        velocities[permutation],
        {
            "target_first_collision_frame": None,
            "motion_axis": axis,
        },
    )


def _sample_distinct_longitudinal_positions(
    rng: np.random.Generator,
    *,
    minimum_separation: float = 6.0,
) -> np.ndarray:
    low = RADIUS_PX
    high = CANVAS_SIZE[1] - RADIUS_PX
    for _ in range(10_000):
        values = np.sort(rng.uniform(low, high, size=NUM_OBJECTS))
        if np.min(np.diff(values)) >= minimum_separation:
            return values[rng.permutation(NUM_OBJECTS)]
    raise RuntimeError("Could not sample distinct longitudinal phases")


def _parallel_staggered_initial_state(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    longitudinal = _sample_distinct_longitudinal_positions(rng)
    transverse = np.linspace(
        RADIUS_PX,
        CANVAS_SIZE[0] - RADIUS_PX,
        NUM_OBJECTS,
        dtype=np.float64,
    )
    positions = np.stack([longitudinal, transverse], axis=-1)
    direction = -1.0 if rng.integers(0, 2) == 0 else 1.0
    velocities = np.repeat(
        np.asarray([[direction * ORIGINAL_SPEED_PX, 0.0]]),
        NUM_OBJECTS,
        axis=0,
    )
    axis = "horizontal"
    if rng.integers(0, 2) == 1:
        positions = positions[:, ::-1]
        velocities = velocities[:, ::-1]
        axis = "vertical"
    permutation = rng.permutation(NUM_OBJECTS)
    return (
        positions[permutation],
        velocities[permutation],
        {
            "target_first_collision_frame": None,
            "motion_family": "parallel_staggered",
            "motion_axis": axis,
            "axis_assignment": [axis] * NUM_OBJECTS,
            "initial_longitudinal_positions_px": longitudinal.tolist(),
        },
    )


def _crossing_collision_free_initial_state(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    base_phase = float(rng.uniform(0.0, 96.0))
    use_lower_lanes = bool(rng.integers(0, 2) == 0)
    horizontal_lanes = np.asarray(
        [8.0, 32.0] if use_lower_lanes else [32.0, 56.0],
        dtype=np.float64,
    )
    phase_offsets = np.asarray(
        [0.0, 24.0] if use_lower_lanes else [24.0, 0.0],
        dtype=np.float64,
    )
    h0_x, h0_vx = _folded_state_from_phase(base_phase + phase_offsets[0])
    h1_x, h1_vx = _folded_state_from_phase(base_phase + phase_offsets[1])
    v_y, v_vy = _folded_state_from_phase(base_phase)
    positions = np.asarray(
        [
            [h0_x, horizontal_lanes[0]],
            [h1_x, horizontal_lanes[1]],
            [32.0, v_y],
        ],
        dtype=np.float64,
    )
    velocities = np.asarray(
        [
            [h0_vx, 0.0],
            [h1_vx, 0.0],
            [0.0, v_vy],
        ],
        dtype=np.float64,
    )
    transform = _square_symmetry(rng)
    center = np.asarray(
        [CANVAS_SIZE[1] / 2.0, CANVAS_SIZE[0] / 2.0],
        dtype=np.float64,
    )
    positions = (positions - center) @ transform.T + center
    velocities = velocities @ transform.T
    permutation = rng.permutation(NUM_OBJECTS)
    return (
        positions[permutation],
        velocities[permutation],
        {
            "target_first_collision_frame": None,
            "motion_family": "crossing_collision_free",
            "axis_assignment": ["horizontal", "horizontal", "vertical"],
            "initial_longitudinal_positions_px": [h0_x, h1_x, v_y],
            "designed_phase_offsets_px": phase_offsets.tolist(),
            "geometric_path_intersections": 2,
        },
    )


def _folded_reflection_initial_state(
    *,
    target_position: float,
    target_timestep: float,
    speed: float,
    target_direction: float,
) -> tuple[float, float]:
    low = RADIUS_PX
    high = CANVAS_SIZE[1] - RADIUS_PX
    length = high - low
    target_phase = target_position - low
    if target_direction < 0:
        target_phase = 2.0 * length - target_phase
    initial_unfolded = target_phase - speed * target_timestep
    phase = initial_unfolded % (2.0 * length)
    if phase <= length:
        return low + phase, speed
    return low + (2.0 * length - phase), -speed


def _folded_state_from_phase(
    phase: float,
    speed: float = ORIGINAL_SPEED_PX,
) -> tuple[float, float]:
    low = RADIUS_PX
    length = CANVAS_SIZE[1] - 2.0 * RADIUS_PX
    folded_phase = phase % (2.0 * length)
    if folded_phase <= length:
        return low + folded_phase, speed
    return low + (2.0 * length - folded_phase), -speed


def _parallel_staggered_controlled_initial_state(
    rng: np.random.Generator,
    *,
    first_collision_window: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    first, last = first_collision_window
    target = int(rng.integers(first, last + 1))
    transverse_speed = 8.0 / (target - 0.5)
    longitudinal_speed = float(
        np.sqrt(ORIGINAL_SPEED_PX**2 - transverse_speed**2)
    )
    target_x = float(rng.uniform(24.0, 40.0))
    x0, vx0 = _folded_reflection_initial_state(
        target_position=target_x,
        target_timestep=target,
        speed=longitudinal_speed,
        target_direction=1.0,
    )
    x1, vx1 = _folded_reflection_initial_state(
        target_position=target_x,
        target_timestep=target,
        speed=ORIGINAL_SPEED_PX,
        target_direction=-1.0,
    )
    third_target_x = 8.0 + ((target_x - 8.0 + 24.0) % 48.0)
    x2, vx2 = _folded_reflection_initial_state(
        target_position=third_target_x,
        target_timestep=target,
        speed=ORIGINAL_SPEED_PX,
        target_direction=1.0,
    )
    positions = np.asarray(
        [[x0, RADIUS_PX], [x1, 32.0], [x2, 56.0]],
        dtype=np.float64,
    )
    velocities = np.asarray(
        [[vx0, transverse_speed], [vx1, 0.0], [vx2, 0.0]],
        dtype=np.float64,
    )
    transform = _square_symmetry(rng)
    center = np.asarray([32.0, 32.0], dtype=np.float64)
    positions = (positions - center) @ transform.T + center
    velocities = velocities @ transform.T
    permutation = rng.permutation(NUM_OBJECTS)
    return (
        positions[permutation],
        velocities[permutation],
        {
            "target_first_collision_frame": None,
            "designed_target_collision_frame": target,
            "motion_family": "parallel_staggered_controlled",
            "axis_assignment": ["near_horizontal"] * NUM_OBJECTS,
            "designed_tilt_degrees": float(
                np.rad2deg(np.arcsin(transverse_speed / ORIGINAL_SPEED_PX))
            ),
            "initial_longitudinal_positions_px": [x0, x1, x2],
        },
    )


def _crossing_controlled_initial_state(
    rng: np.random.Generator,
    *,
    first_collision_window: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    first, last = first_collision_window
    target = int(rng.integers(first, last + 1))
    base_phase = float(rng.uniform(0.0, 96.0))
    use_lower_lanes = bool(rng.integers(0, 2) == 0)
    horizontal_lanes = np.asarray(
        [8.0, 32.0] if use_lower_lanes else [32.0, 56.0],
        dtype=np.float64,
    )
    phase_offsets = np.asarray(
        [0.0, 24.0] if use_lower_lanes else [24.0, 0.0],
        dtype=np.float64,
    )
    h0_x, h0_vx = _folded_state_from_phase(base_phase + phase_offsets[0])
    h1_x, h1_vx = _folded_state_from_phase(base_phase + phase_offsets[1])
    v_y, v_vy = _folded_state_from_phase(base_phase)
    tilt_radians = float(rng.uniform(0.003, 0.025))
    tilted_index = 0 if horizontal_lanes[0] != 32.0 else 1
    inward_sign = 1.0 if horizontal_lanes[tilted_index] == 8.0 else -1.0
    positions = np.asarray(
        [
            [h0_x, horizontal_lanes[0]],
            [h1_x, horizontal_lanes[1]],
            [32.0, v_y],
        ],
        dtype=np.float64,
    )
    velocities = np.asarray(
        [[h0_vx, 0.0], [h1_vx, 0.0], [0.0, v_vy]],
        dtype=np.float64,
    )
    longitudinal_sign = np.sign(velocities[tilted_index, 0])
    velocities[tilted_index] = np.asarray(
        [
            longitudinal_sign * ORIGINAL_SPEED_PX * np.cos(tilt_radians),
            inward_sign * ORIGINAL_SPEED_PX * np.sin(tilt_radians),
        ]
    )
    transform = _square_symmetry(rng)
    center = np.asarray([32.0, 32.0], dtype=np.float64)
    positions = (positions - center) @ transform.T + center
    velocities = velocities @ transform.T
    permutation = rng.permutation(NUM_OBJECTS)
    return (
        positions[permutation],
        velocities[permutation],
        {
            "target_first_collision_frame": None,
            "designed_target_collision_frame": target,
            "motion_family": "crossing_controlled",
            "axis_assignment": [
                "near_horizontal",
                "vertical",
                "horizontal",
            ],
            "designed_tilt_degrees": float(
                np.rad2deg(tilt_radians)
            ),
            "designed_phase_offsets_px": phase_offsets.tolist(),
            "geometric_path_intersections": 2,
        },
    )


def _square_symmetry(rng: np.random.Generator) -> np.ndarray:
    rotations = (
        np.asarray([[1.0, 0.0], [0.0, 1.0]]),
        np.asarray([[0.0, -1.0], [1.0, 0.0]]),
        np.asarray([[-1.0, 0.0], [0.0, -1.0]]),
        np.asarray([[0.0, 1.0], [-1.0, 0.0]]),
    )
    rotation = rotations[int(rng.integers(0, len(rotations)))]
    if rng.integers(0, 2) == 0:
        return rotation
    reflection = np.asarray([[-1.0, 0.0], [0.0, 1.0]])
    return rotation @ reflection


def _medium_initial_state(
    rng: np.random.Generator,
    *,
    first_collision_window: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    first, last = first_collision_window
    target = int(rng.integers(first, last + 1))

    # Three occupied corners maximize the minimum pairwise distance (48 px)
    # in the allowed [8,56]^2 center region.  The same-edge corner pair
    # approaches head-on, while the third ball moves along the opposite edge.
    # The 0.5 frame offset accounts for the strict overlap predicate/substeps.
    speed = (CANVAS_SIZE[1] - 4.0 * RADIUS_PX) / (
        2.0 * (target - 0.5)
    )
    positions = np.asarray(
        [
            [RADIUS_PX, RADIUS_PX],
            [CANVAS_SIZE[1] - RADIUS_PX, RADIUS_PX],
            [RADIUS_PX, CANVAS_SIZE[0] - RADIUS_PX],
        ],
        dtype=np.float64,
    )
    velocities = np.asarray(
        [[speed, 0.0], [-speed, 0.0], [speed, 0.0]],
        dtype=np.float64,
    )
    transform = _square_symmetry(rng)
    center = np.asarray(
        [CANVAS_SIZE[1] / 2.0, CANVAS_SIZE[0] / 2.0],
        dtype=np.float64,
    )
    positions = (positions - center) @ transform.T + center
    velocities = velocities @ transform.T
    permutation = rng.permutation(NUM_OBJECTS)
    return (
        positions[permutation],
        velocities[permutation],
        {
            "target_first_collision_frame": target,
            "designed_speed_px_per_frame": float(speed),
        },
    )


def _speed3_tilted_medium_initial_state(
    rng: np.random.Generator,
    *,
    first_collision_window: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    first, last = first_collision_window
    target = int(rng.integers(first, last + 1))

    # Adjacent lane centers start 24 px apart and circle contact occurs at
    # 16 px, leaving 8 px of transverse closure.  Tilting one speed-3
    # trajectory gives relative transverse speed 3*sin(theta).  The half-frame
    # offset calibrates the strict overlap predicate used by the substep loop.
    transverse_speed = 8.0 / (target - 0.5)
    tilt_radians = float(np.arcsin(transverse_speed / ORIGINAL_SPEED_PX))
    positions = np.asarray(
        [
            [CANVAS_SIZE[1] / 2.0, RADIUS_PX],
            [CANVAS_SIZE[1] / 2.0, CANVAS_SIZE[0] / 2.0],
            [CANVAS_SIZE[1] / 2.0, CANVAS_SIZE[0] - RADIUS_PX],
        ],
        dtype=np.float64,
    )
    velocities = np.asarray(
        [
            [
                ORIGINAL_SPEED_PX * np.cos(tilt_radians),
                ORIGINAL_SPEED_PX * np.sin(tilt_radians),
            ],
            [ORIGINAL_SPEED_PX, 0.0],
            [ORIGINAL_SPEED_PX, 0.0],
        ],
        dtype=np.float64,
    )
    transform = _square_symmetry(rng)
    center = np.asarray(
        [CANVAS_SIZE[1] / 2.0, CANVAS_SIZE[0] / 2.0],
        dtype=np.float64,
    )
    positions = (positions - center) @ transform.T + center
    velocities = velocities @ transform.T
    permutation = rng.permutation(NUM_OBJECTS)
    return (
        positions[permutation],
        velocities[permutation],
        {
            "target_first_collision_frame": target,
            "designed_speed_px_per_frame": ORIGINAL_SPEED_PX,
            "designed_tilt_degrees": float(np.rad2deg(tilt_radians)),
        },
    )


def _pairwise_min_distance(positions: np.ndarray) -> float:
    distances = []
    for i in range(len(positions)):
        for j in range(i):
            distances.append(float(np.linalg.norm(positions[i] - positions[j])))
    return min(distances)


def _trajectory_min_pairwise_distance(positions: np.ndarray) -> float:
    positions = np.asarray(positions, dtype=np.float64)
    distances = []
    for i in range(positions.shape[1]):
        for j in range(i):
            distances.append(
                np.linalg.norm(positions[:, i] - positions[:, j], axis=-1)
            )
    return float(np.min(np.stack(distances, axis=0)))


def _event_summary(simulation: dict[str, np.ndarray]) -> dict[str, object]:
    pair_by_transition = simulation["object_collision_substeps"].any(axis=1)
    collision_transition = pair_by_transition.any(axis=(1, 2))
    collision_indices = np.flatnonzero(collision_transition)
    wall_by_transition = simulation["wall_bounce_by_transition"]
    first_pair = None
    if collision_indices.size:
        pair_indices = np.argwhere(pair_by_transition[collision_indices[0]])
        pair_indices = pair_indices[pair_indices[:, 0] < pair_indices[:, 1]]
        if pair_indices.size:
            first_pair = pair_indices[0].tolist()
    return {
        "first_object_collision_frame": (
            int(collision_indices[0] + 1) if collision_indices.size else -1
        ),
        "object_collision_transition_count": int(collision_transition.sum()),
        "object_collision_pair_by_transition": pair_by_transition,
        "object_collision_by_transition": simulation[
            "object_collision_by_transition"
        ],
        "wall_bounce_by_transition": wall_by_transition,
        "wall_bounce_transition_count": int(wall_by_transition.any(axis=1).sum()),
        "first_object_collision_pair": first_pair,
    }


def _simulate_candidate(
    *,
    simulator: BallsInteractionSimulator,
    positions: np.ndarray,
    velocities: np.ndarray,
    attributes: dict[str, np.ndarray],
    sequence_length: int,
    render: bool,
) -> dict[str, np.ndarray]:
    return simulator.simulate_from_state(
        positions,
        velocities,
        attributes["sizes"],
        attributes["masses"],
        attributes["colors"],
        attributes["shapes"],
        num_steps=sequence_length,
        layers=attributes["layers"],
        present=attributes["present"],
        render=render,
        return_events=True,
    )


def _accept_candidate(
    set_name: str,
    *,
    first_collision_frame: int,
    minimum_pairwise_distance_px: float,
    not_delayed_window: tuple[int, int],
    delayed_window: tuple[int, int],
    medium_window: tuple[int, int],
) -> bool:
    if set_name in {
        "easy_structured",
        "structured_parallel_staggered",
        "structured_crossing_collision_free",
    }:
        if set_name == "easy_structured":
            return first_collision_frame == -1
        required_clearance = 2.0 * RADIUS_PX + COLLISION_FREE_CLEARANCE_MARGIN_PX
        return (
            first_collision_frame == -1
            and minimum_pairwise_distance_px >= required_clearance
        )
    if set_name == "generated_not_delayed_le10":
        return (
            not_delayed_window[0]
            <= first_collision_frame
            <= not_delayed_window[1]
        )
    if set_name in {"generated_delayed_11_20", "within_support_delayed"}:
        return delayed_window[0] <= first_collision_frame <= delayed_window[1]
    if set_name in {
        "controlled_medium_speed3_tilted",
        "controlled_parallel_staggered_50_70",
        "controlled_crossing_50_70",
    }:
        return medium_window[0] <= first_collision_frame <= medium_window[1]
    if set_name == "controlled_medium":
        return medium_window[0] <= first_collision_frame <= medium_window[1]
    raise ValueError(f"Unknown set {set_name!r}")


STANDARD_FIELDS = {
    "imgs": (np.uint8, (100, 64, 64, 3)),
    "layers": (np.float64, (100, NUM_OBJECTS)),
    "positions": (np.float64, (100, NUM_OBJECTS, 2)),
    "velocities": (np.float64, (100, NUM_OBJECTS, 2)),
    "sizes": (np.float64, (100, NUM_OBJECTS)),
    "masses": (np.float64, (100, NUM_OBJECTS)),
    "present": (np.float64, (100, NUM_OBJECTS)),
    "ids": (np.float64, (100, NUM_OBJECTS)),
    "in_camera": (np.float64, (100, NUM_OBJECTS)),
    "colors": (np.float64, (100, NUM_OBJECTS, 3)),
    "shapes": (np.float64, (100, NUM_OBJECTS)),
}


def _create_hdf5_datasets(
    handle: h5py.File,
    *,
    num_samples: int,
    sequence_length: int,
    compression: str | None,
) -> dict[str, h5py.Dataset]:
    datasets = {}
    for name, (dtype, template_shape) in STANDARD_FIELDS.items():
        trailing = template_shape[1:]
        shape = (num_samples, sequence_length) + trailing
        if name == "imgs":
            chunks = (1, min(sequence_length, 10)) + trailing
        else:
            chunks = (1, sequence_length) + trailing
        datasets[name] = handle.create_dataset(
            name,
            shape=shape,
            dtype=dtype,
            chunks=chunks,
            compression=compression,
            shuffle=bool(compression),
        )

    num_transitions = sequence_length - 1
    datasets["object_collision_by_transition"] = handle.create_dataset(
        "object_collision_by_transition",
        shape=(num_samples, num_transitions, NUM_OBJECTS),
        dtype=np.bool_,
        compression=compression,
        shuffle=bool(compression),
    )
    datasets["object_collision_pair_by_transition"] = handle.create_dataset(
        "object_collision_pair_by_transition",
        shape=(num_samples, num_transitions, NUM_OBJECTS, NUM_OBJECTS),
        dtype=np.bool_,
        compression=compression,
        shuffle=bool(compression),
    )
    datasets["wall_bounce_by_transition"] = handle.create_dataset(
        "wall_bounce_by_transition",
        shape=(num_samples, num_transitions, NUM_OBJECTS),
        dtype=np.bool_,
        compression=compression,
        shuffle=bool(compression),
    )
    datasets["first_object_collision_frame"] = handle.create_dataset(
        "first_object_collision_frame",
        shape=(num_samples,),
        dtype=np.int16,
    )
    return datasets


def _write_sample(
    datasets: dict[str, h5py.Dataset],
    index: int,
    simulation: dict[str, np.ndarray],
    events: dict[str, object],
) -> None:
    if not np.all(simulation["in_camera"]):
        raise RuntimeError(
            f"Generated sample {index} contains a non-visible object state"
        )
    values = {
        "imgs": simulation["frames"],
        "layers": simulation["layers"],
        "positions": simulation["positions"],
        "velocities": simulation["velocities"],
        "sizes": simulation["sizes"],
        "masses": simulation["masses"],
        "present": simulation["present"],
        "ids": simulation["ids"],
        "in_camera": simulation["in_camera"],
        "colors": simulation["colors"],
        "shapes": simulation["shapes"],
    }
    for name, value in values.items():
        datasets[name][index] = value
    for name in (
        "object_collision_by_transition",
        "object_collision_pair_by_transition",
        "wall_bounce_by_transition",
    ):
        datasets[name][index] = events[name]
    datasets["first_object_collision_frame"][index] = events[
        "first_object_collision_frame"
    ]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _summary_from_rows(
    *,
    set_name: str,
    rows: list[dict[str, object]],
    seed: int,
    candidates: int,
    sequence_length: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    first = np.asarray(
        [int(row["first_object_collision_frame"]) for row in rows]
    )
    speeds = np.asarray([float(row["initial_speed_px_per_frame"]) for row in rows])
    separations = np.asarray(
        [float(row["initial_min_pairwise_distance_px"]) for row in rows]
    )
    trajectory_separations = np.asarray(
        [float(row["trajectory_min_pairwise_distance_px"]) for row in rows]
    )
    valid_first = first[first >= 0]
    return {
        "set_name": set_name,
        "num_samples": len(rows),
        "sequence_length": sequence_length,
        "seed": seed,
        "candidate_attempts": candidates,
        "acceptance_rate": len(rows) / candidates,
        "collision_free_samples": int((first < 0).sum()),
        "collision_incidence": float((first >= 0).mean()),
        "first_collision_frame_min": (
            int(valid_first.min()) if valid_first.size else None
        ),
        "first_collision_frame_median": (
            float(np.median(valid_first)) if valid_first.size else None
        ),
        "first_collision_frame_max": (
            int(valid_first.max()) if valid_first.size else None
        ),
        "initial_speed_px_per_frame": {
            "min": float(speeds.min()),
            "mean": float(speeds.mean()),
            "max": float(speeds.max()),
        },
        "initial_min_pairwise_distance_px": {
            "min": float(separations.min()),
            "mean": float(separations.mean()),
            "max": float(separations.max()),
        },
        "trajectory_min_pairwise_distance_px": {
            "min": float(trajectory_separations.min()),
            "mean": float(trajectory_separations.mean()),
            "max": float(trajectory_separations.max()),
        },
        "selection": {
            "easy_structured": (
                "parallel horizontal/vertical motion with equal lane spacing; "
                "no ball-ball collision"
            ),
            "generated_not_delayed_le10": (
                "original generator and speed 3; first collision in "
                f"[{args.not_delayed_window[0]},"
                f"{args.not_delayed_window[1]}]"
            ),
            "generated_delayed_11_20": (
                f"original generator and speed 3; first collision in "
                f"[{args.delayed_window[0]},{args.delayed_window[1]}]"
            ),
            "within_support_delayed": (
                f"legacy name for generated delayed set; first collision in "
                f"[{args.delayed_window[0]},{args.delayed_window[1]}]"
            ),
            "controlled_medium_speed3_tilted": (
                "speed-3 near-parallel trajectories; first collision in "
                f"[{args.medium_window[0]},{args.medium_window[1]}]"
            ),
            "structured_parallel_staggered": (
                "speed-3 parallel lanes with distinct longitudinal phases; "
                "no ball-ball collision"
            ),
            "structured_crossing_collision_free": (
                "speed-3 horizontal/vertical paths with geometric crossings; "
                "temporally separated passages and no ball-ball collision"
            ),
            "controlled_parallel_staggered_50_70": (
                "speed-3 staggered near-parallel trajectories; first "
                f"collision in [{args.medium_window[0]},"
                f"{args.medium_window[1]}]"
            ),
            "controlled_crossing_50_70": (
                "speed-3 crossing-path trajectories with controlled angular "
                f"drift; first collision in [{args.medium_window[0]},"
                f"{args.medium_window[1]}]"
            ),
            "controlled_medium": (
                "maximal initial minimum separation; reduced equal speeds; "
                f"first collision in "
                f"[{args.medium_window[0]},{args.medium_window[1]}]"
            ),
        }[set_name],
    }


def _generate_set(
    *,
    set_name: str,
    simulator: BallsInteractionSimulator,
    output_root: Path,
    num_samples: int,
    sequence_length: int,
    seed: int,
    compression: str | None,
    args: argparse.Namespace,
) -> dict[str, object]:
    output_dir = output_root / set_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.split_name}.hdf5"
    temp_path = output_dir / f"{args.split_name}.hdf5.tmp"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_path} already exists; pass --overwrite to replace it"
        )
    if temp_path.exists():
        temp_path.unlink()

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    candidates = 0
    with h5py.File(temp_path, "w") as handle:
        datasets = _create_hdf5_datasets(
            handle,
            num_samples=num_samples,
            sequence_length=sequence_length,
            compression=compression,
        )
        handle.attrs["difficulty_set"] = set_name
        handle.attrs["split_name"] = args.split_name
        handle.attrs["generator_seed"] = seed
        handle.attrs["sequence_length"] = sequence_length
        handle.attrs["physics_source"] = "G-SWM BALLS_INTERACTION"
        handle.attrs["collision_free_clearance_margin_px"] = (
            COLLISION_FREE_CLEARANCE_MARGIN_PX
        )

        while len(rows) < num_samples:
            candidates += 1
            if candidates > args.max_candidates:
                raise RuntimeError(
                    f"Accepted only {len(rows)} {set_name} samples after "
                    f"{args.max_candidates} candidates"
                )
            attributes = _static_attributes(rng, sequence_length=sequence_length)
            if set_name == "easy_structured":
                positions, velocities, design = _easy_initial_state(rng)
            elif set_name == "structured_parallel_staggered":
                positions, velocities, design = (
                    _parallel_staggered_initial_state(rng)
                )
            elif set_name == "structured_crossing_collision_free":
                positions, velocities, design = (
                    _crossing_collision_free_initial_state(rng)
                )
            elif set_name in {
                "generated_not_delayed_le10",
                "generated_delayed_11_20",
                "within_support_delayed",
            }:
                positions, velocities, design = _random_original_initial_state(rng)
            elif set_name == "controlled_medium_speed3_tilted":
                positions, velocities, design = (
                    _speed3_tilted_medium_initial_state(
                        rng,
                        first_collision_window=tuple(args.medium_window),
                    )
                )
            elif set_name == "controlled_parallel_staggered_50_70":
                positions, velocities, design = (
                    _parallel_staggered_controlled_initial_state(
                        rng,
                        first_collision_window=tuple(args.medium_window),
                    )
                )
            elif set_name == "controlled_crossing_50_70":
                positions, velocities, design = (
                    _crossing_controlled_initial_state(
                        rng,
                        first_collision_window=tuple(args.medium_window),
                    )
                )
            elif set_name == "controlled_medium":
                positions, velocities, design = _medium_initial_state(
                    rng,
                    first_collision_window=tuple(args.medium_window),
                )
            else:
                raise ValueError(f"Unknown set {set_name!r}")

            if set_name in STRUCTURED_AUGMENTATION_SET_NAMES:
                np.testing.assert_allclose(
                    np.linalg.norm(velocities, axis=-1),
                    ORIGINAL_SPEED_PX,
                    rtol=0.0,
                    atol=1e-10,
                )

            screening = _simulate_candidate(
                simulator=simulator,
                positions=positions,
                velocities=velocities,
                attributes=attributes,
                sequence_length=sequence_length,
                render=False,
            )
            events = _event_summary(screening)
            first_collision = int(events["first_object_collision_frame"])
            trajectory_min_distance = _trajectory_min_pairwise_distance(
                screening["positions"]
            )
            if not _accept_candidate(
                set_name,
                first_collision_frame=first_collision,
                minimum_pairwise_distance_px=trajectory_min_distance,
                not_delayed_window=tuple(args.not_delayed_window),
                delayed_window=tuple(args.delayed_window),
                medium_window=tuple(args.medium_window),
            ):
                continue

            if (
                design.get("target_first_collision_frame") is not None
                and first_collision != design["target_first_collision_frame"]
            ):
                raise RuntimeError(
                    "Controlled-medium collision calibration failed: "
                    f"target={design['target_first_collision_frame']}, "
                    f"actual={first_collision}"
                )

            simulation = _simulate_candidate(
                simulator=simulator,
                positions=positions,
                velocities=velocities,
                attributes=attributes,
                sequence_length=sequence_length,
                render=True,
            )
            rendered_events = _event_summary(simulation)
            if rendered_events["first_object_collision_frame"] != first_collision:
                raise RuntimeError("Rendering changed simulator event timing")

            sample_index = len(rows)
            _write_sample(datasets, sample_index, simulation, rendered_events)
            row = {
                "sample_index": sample_index,
                "candidate_index": candidates - 1,
                "first_object_collision_frame": first_collision,
                "object_collision_transition_count": rendered_events[
                    "object_collision_transition_count"
                ],
                "wall_bounce_transition_count": rendered_events[
                    "wall_bounce_transition_count"
                ],
                "initial_speed_px_per_frame": float(
                    np.mean(np.linalg.norm(velocities, axis=-1))
                ),
                "initial_min_pairwise_distance_px": _pairwise_min_distance(
                    positions
                ),
                "trajectory_min_pairwise_distance_px": trajectory_min_distance,
                "first_object_collision_pair": json.dumps(
                    rendered_events["first_object_collision_pair"]
                ),
                "target_first_collision_frame": design.get(
                    "target_first_collision_frame"
                ),
                "designed_target_collision_frame": design.get(
                    "designed_target_collision_frame"
                ),
                "motion_axis": design.get("motion_axis"),
                "motion_family": design.get("motion_family"),
                "axis_assignment": json.dumps(
                    design.get("axis_assignment")
                ),
                "initial_longitudinal_positions_px": json.dumps(
                    design.get("initial_longitudinal_positions_px")
                ),
                "designed_phase_offsets_px": json.dumps(
                    design.get("designed_phase_offsets_px")
                ),
                "designed_tilt_degrees": design.get(
                    "designed_tilt_degrees"
                ),
                "geometric_path_intersections": design.get(
                    "geometric_path_intersections"
                ),
            }
            rows.append(row)
            if len(rows) == 1 or len(rows) % 10 == 0:
                print(
                    f"{set_name}: accepted {len(rows)}/{num_samples} "
                    f"after {candidates} candidates",
                    flush=True,
                )

    temp_path.replace(output_path)
    summary = _summary_from_rows(
        set_name=set_name,
        rows=rows,
        seed=seed,
        candidates=candidates,
        sequence_length=sequence_length,
        args=args,
    )
    summary["split_name"] = args.split_name
    summary["hdf5_path"] = str(output_path)
    metadata_suffix = "" if args.split_name == "test" else f"_{args.split_name}"
    _write_csv(output_dir / f"sample_metadata{metadata_suffix}.csv", rows)
    (output_dir / f"generation_metadata{metadata_suffix}.json").write_text(
        json.dumps(_json_ready(summary), indent=2) + "\n"
    )
    (output_dir / f"version{metadata_suffix}.txt").write_text(
        "G-SWM BALLS_INTERACTION variable-difficulty "
        f"{args.split_name} set\n"
    )
    print(f"Wrote {output_path}")
    return summary


def main() -> None:
    args = parse_args()
    _validate_args(args)
    sets = _selected_sets(args.sets)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    compression = None if args.compression == "none" else args.compression
    shape_dir = args.gswm_root.resolve() / "scripts" / "dataset_balls" / "shapes"
    simulator = BallsInteractionSimulator(
        canvas_size=CANVAS_SIZE,
        camera_size=CANVAS_SIZE,
        updates_per_second=UPDATES_PER_FRAME,
        interaction=True,
        round_position=False,
        shape_dir=shape_dir,
    )

    seed_offsets = {
        "easy_structured": 101,
        "generated_not_delayed_le10": 151,
        "generated_delayed_11_20": 202,
        "controlled_medium_speed3_tilted": 252,
        "structured_parallel_staggered": 353,
        "structured_crossing_collision_free": 404,
        "controlled_parallel_staggered_50_70": 454,
        "controlled_crossing_50_70": 505,
        "within_support_delayed": 202,
        "controlled_medium": 303,
    }
    summaries = {}
    for set_name in sets:
        summaries[set_name] = _generate_set(
            set_name=set_name,
            simulator=simulator,
            output_root=output_root,
            num_samples=args.num_samples,
            sequence_length=args.sequence_length,
            seed=int(args.seed) + seed_offsets[set_name],
            compression=compression,
            args=args,
        )

    source_test = args.source_root.resolve() / "test.hdf5"
    original_samples = None
    if source_test.is_file():
        with h5py.File(source_test, "r") as handle:
            original_samples = int(handle["imgs"].shape[0])
    manifest_path = output_root / "variable_difficulty_manifest.json"
    manifest = {}
    if manifest_path.is_file():
        with manifest_path.open() as handle:
            manifest = json.load(handle)
    manifest.update(
        {
            "output_root": str(output_root),
            "original_hard": {
                "dataset_root": str(args.source_root.resolve()),
                "test_hdf5": str(source_test),
                "num_samples": original_samples,
                "generated": False,
            },
        }
    )
    if args.split_name == "test":
        manifest.setdefault("generated_sets", {}).update(summaries)
    else:
        existing = manifest.get("generated_sets", {})
        if existing and all(
            summary.get("split_name") == "train"
            for summary in existing.values()
        ):
            manifest.setdefault("generated_splits", {}).setdefault(
                "train", {}
            ).update(existing)
        manifest.setdefault("generated_splits", {}).setdefault(
            args.split_name, {}
        ).update(summaries)
    manifest_path.write_text(json.dumps(_json_ready(manifest), indent=2) + "\n")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
