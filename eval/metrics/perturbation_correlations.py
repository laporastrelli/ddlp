"""Correlation diagnostics for perturbation-amplification rollouts."""

from __future__ import annotations

import math

import numpy as np


def position_error_curves(
    predicted: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Return squared-Euclidean position error shaped [episodes, timesteps]."""
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if predicted.shape != target.shape:
        raise ValueError(
            f"Position array shape mismatch: {predicted.shape} != {target.shape}"
        )
    if predicted.ndim != 4 or predicted.shape[-1] != 2:
        raise ValueError(
            "Expected positions [episodes,timesteps,objects,2], "
            f"got {predicted.shape}"
        )
    squared_distance = np.sum(np.square(predicted - target), axis=-1)
    return np.mean(squared_distance, axis=-1)


def frame_error_curves(
    predicted: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Return normalized pixel MSE shaped [episodes, timesteps]."""
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if predicted.shape != target.shape:
        raise ValueError(
            f"Frame array shape mismatch: {predicted.shape} != {target.shape}"
        )
    if predicted.ndim != 5:
        raise ValueError(
            "Expected frames [episodes,timesteps,height,width,channels], "
            f"got {predicted.shape}"
        )
    diff = (predicted - target) / 255.0
    return np.mean(np.square(diff), axis=(2, 3, 4))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Correlation shapes differ: {a.shape} != {b.shape}")
    finite = np.isfinite(a) & np.isfinite(b)
    a = a[finite]
    b = b[finite]
    if a.size < 2 or np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def error_curve_correlations(
    learned_error: np.ndarray,
    simulator_error: np.ndarray,
) -> dict[str, float | int]:
    """Compute episode, within-episode, and population-curve correlations."""
    learned = np.asarray(learned_error, dtype=np.float64)
    simulator = np.asarray(simulator_error, dtype=np.float64)
    if learned.shape != simulator.shape:
        raise ValueError(
            f"Error curve shapes differ: {learned.shape} != {simulator.shape}"
        )
    if learned.ndim != 2:
        raise ValueError(
            f"Expected error curves [episodes,timesteps], got {learned.shape}"
        )

    learned_episode_scores = np.mean(learned, axis=1)
    simulator_episode_scores = np.mean(simulator, axis=1)
    episode_correlation = _pearson(
        learned_episode_scores,
        simulator_episode_scores,
    )
    episode_finite = np.isfinite(learned_episode_scores) & np.isfinite(
        simulator_episode_scores
    )
    within = np.asarray(
        [
            _pearson(learned[index], simulator[index])
            for index in range(learned.shape[0])
        ],
        dtype=np.float64,
    )
    finite_within = within[np.isfinite(within)]
    population_correlation = _pearson(
        np.mean(learned, axis=0),
        np.mean(simulator, axis=0),
    )
    return {
        "episode_score_correlation": episode_correlation,
        "episode_score_valid_count": int(episode_finite.sum()),
        "mean_within_episode_temporal_correlation": (
            float(finite_within.mean()) if finite_within.size else math.nan
        ),
        "within_episode_valid_count": int(finite_within.size),
        "population_mean_curve_correlation": population_correlation,
        "num_episodes": int(learned.shape[0]),
        "num_steps": int(learned.shape[1]),
    }


def direct_position_rmse(
    learned_positions: np.ndarray,
    simulator_positions: np.ndarray,
) -> float:
    learned = np.asarray(learned_positions, dtype=np.float64)
    simulator = np.asarray(simulator_positions, dtype=np.float64)
    if learned.shape != simulator.shape or learned.shape[-1] != 2:
        raise ValueError(
            "Direct position arrays must match and end in 2; "
            f"got {learned.shape} and {simulator.shape}"
        )
    squared_distance = np.sum(np.square(learned - simulator), axis=-1)
    return float(np.sqrt(np.mean(squared_distance)))


def direct_frame_rmse(
    learned_frames: np.ndarray,
    simulator_frames: np.ndarray,
) -> float:
    learned = np.asarray(learned_frames, dtype=np.float64)
    simulator = np.asarray(simulator_frames, dtype=np.float64)
    if learned.shape != simulator.shape:
        raise ValueError(
            f"Direct frame arrays differ: {learned.shape} != {simulator.shape}"
        )
    return float(np.sqrt(np.mean(np.square((learned - simulator) / 255.0))))
