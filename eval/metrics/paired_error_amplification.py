"""Shared utilities for paired error-amplification checkpoint comparisons."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


MODEL_ORDER = ("free_collision", "native_delta")
MODEL_LABELS = {
    "free_collision": "Free-collision prior",
    "native_delta": "Native-delta prior",
}
MODEL_COLORS = {
    "free_collision": "#2166ac",
    "native_delta": "#d94801",
}
STATE_SUBSETS = ("all", "free_flight", "collision_conditioned")
STATE_SUBSET_LABELS = {
    "all": "All episodes",
    "free_flight": "Free flight",
    "collision_conditioned": "Collision conditioned",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def load_npz(path: Path, keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as handle:
        selected = handle.files if keys is None else keys
        missing = [key for key in selected if key not in handle.files]
        if missing:
            raise KeyError(f"{path} is missing arrays {missing}")
        return {key: handle[key] for key in selected}


def episode_lookup(episode_ids: np.ndarray) -> dict[int, int]:
    ids = np.asarray(episode_ids, dtype=np.int64).reshape(-1)
    if len(set(ids.tolist())) != ids.size:
        raise ValueError("Episode IDs must be unique")
    return {int(episode): index for index, episode in enumerate(ids)}


def align_episode_axis(
    values: np.ndarray,
    source_episode_ids: np.ndarray,
    target_episode_ids: np.ndarray,
) -> np.ndarray:
    lookup = episode_lookup(source_episode_ids)
    missing = [
        int(episode)
        for episode in target_episode_ids
        if int(episode) not in lookup
    ]
    if missing:
        raise ValueError(f"Episode alignment failed; missing {missing[:10]}")
    indices = np.asarray(
        [lookup[int(episode)] for episode in target_episode_ids],
        dtype=np.int64,
    )
    return np.asarray(values)[indices]


def paired_episode_ids(
    episode_sets: list[np.ndarray],
    *,
    excluded: set[int],
) -> np.ndarray:
    if not episode_sets:
        raise ValueError("At least one episode-ID collection is required")
    shared = set(np.asarray(episode_sets[0], dtype=np.int64).tolist())
    for values in episode_sets[1:]:
        shared &= set(np.asarray(values, dtype=np.int64).tolist())
    shared -= {int(value) for value in excluded}
    if not shared:
        raise ValueError("No paired episodes remain")
    return np.asarray(sorted(shared), dtype=np.int64)


def seed_for(base: int, *parts: object) -> int:
    text = ":".join(str(part) for part in (base, *parts))
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def bootstrap_weights(
    num_episodes: int,
    *,
    samples: int,
    seed: int,
) -> np.ndarray:
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive")
    if samples <= 0:
        return np.ones((1, num_episodes), dtype=np.float64) / num_episodes
    rng = np.random.default_rng(int(seed))
    probabilities = np.full(num_episodes, 1.0 / num_episodes)
    counts = rng.multinomial(num_episodes, probabilities, size=int(samples))
    return counts.astype(np.float64) / num_episodes


def interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan, math.nan
    tail = (1.0 - float(confidence)) / 2.0
    lower, upper = np.quantile(finite, [tail, 1.0 - tail])
    return float(lower), float(upper)


def bootstrap_scalar_mean(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Bootstrap values must be finite")
    weights = bootstrap_weights(values.size, samples=samples, seed=seed)
    draws = weights @ values
    lower, upper = interval(draws)
    return {
        "mean": float(values.mean()),
        "ci95_lower": lower,
        "ci95_upper": upper,
    }


def paired_scalar_contrast(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    samples: int,
    seed: int,
    eps: float = 1.0e-12,
) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    candidate = np.asarray(candidate, dtype=np.float64).reshape(-1)
    if reference.shape != candidate.shape or reference.size == 0:
        raise ValueError(
            f"Paired contrast shapes differ: {reference.shape}, {candidate.shape}"
        )
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("Paired contrast values must be finite")
    weights = bootstrap_weights(reference.size, samples=samples, seed=seed)
    reference_draws = weights @ reference
    candidate_draws = weights @ candidate
    difference_draws = candidate_draws - reference_draws
    ratio_draws = candidate_draws / np.maximum(reference_draws, eps)
    log_ratio_draws = np.log2(np.maximum(ratio_draws, eps))
    difference_lower, difference_upper = interval(difference_draws)
    ratio_lower, ratio_upper = interval(ratio_draws)
    log_lower, log_upper = interval(log_ratio_draws)
    reference_mean = float(reference.mean())
    candidate_mean = float(candidate.mean())
    ratio = candidate_mean / max(reference_mean, eps)
    return {
        "reference_mean": reference_mean,
        "candidate_mean": candidate_mean,
        "difference": candidate_mean - reference_mean,
        "difference_ci95_lower": difference_lower,
        "difference_ci95_upper": difference_upper,
        "ratio": ratio,
        "ratio_ci95_lower": ratio_lower,
        "ratio_ci95_upper": ratio_upper,
        "log2_ratio": float(np.log2(max(ratio, eps))),
        "log2_ratio_ci95_lower": log_lower,
        "log2_ratio_ci95_upper": log_upper,
    }


def bootstrap_curve_mean(
    curves: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    curves = np.asarray(curves, dtype=np.float64)
    if curves.ndim != 2 or curves.shape[0] == 0:
        raise ValueError(f"Expected [episodes,time] curves, got {curves.shape}")
    if not np.isfinite(curves).all():
        raise ValueError("Bootstrap curves must be finite")
    weights = bootstrap_weights(curves.shape[0], samples=samples, seed=seed)
    draws = weights @ curves
    lower = np.quantile(draws, 0.025, axis=0)
    upper = np.quantile(draws, 0.975, axis=0)
    return curves.mean(axis=0), lower, upper, draws


def paired_curve_contrast(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    samples: int,
    seed: int,
    eps: float = 1.0e-12,
) -> dict[str, np.ndarray]:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError(
            f"Paired curve shapes differ: {reference.shape}, {candidate.shape}"
        )
    weights = bootstrap_weights(reference.shape[0], samples=samples, seed=seed)
    reference_draws = weights @ reference
    candidate_draws = weights @ candidate
    difference_draws = candidate_draws - reference_draws
    ratio_draws = candidate_draws / np.maximum(reference_draws, eps)
    log_ratio_draws = np.log2(np.maximum(ratio_draws, eps))
    return {
        "reference_mean": reference.mean(axis=0),
        "candidate_mean": candidate.mean(axis=0),
        "difference": candidate.mean(axis=0) - reference.mean(axis=0),
        "difference_ci95_lower": np.quantile(difference_draws, 0.025, axis=0),
        "difference_ci95_upper": np.quantile(difference_draws, 0.975, axis=0),
        "ratio": candidate.mean(axis=0) / np.maximum(reference.mean(axis=0), eps),
        "ratio_ci95_lower": np.quantile(ratio_draws, 0.025, axis=0),
        "ratio_ci95_upper": np.quantile(ratio_draws, 0.975, axis=0),
        "log2_ratio": np.log2(
            np.maximum(
                candidate.mean(axis=0) / np.maximum(reference.mean(axis=0), eps),
                eps,
            )
        ),
        "log2_ratio_ci95_lower": np.quantile(log_ratio_draws, 0.025, axis=0),
        "log2_ratio_ci95_upper": np.quantile(log_ratio_draws, 0.975, axis=0),
    }


def state_subset_masks(
    strata_rows: list[dict[str, str]],
    episode_ids: np.ndarray,
    *,
    cell: str,
    anchor: int,
) -> dict[str, np.ndarray]:
    lookup = {
        int(row["episode_index"]): row
        for row in strata_rows
        if row["cell"] == cell and int(row["anchor"]) == int(anchor)
    }
    missing = [int(episode) for episode in episode_ids if int(episode) not in lookup]
    if missing:
        raise ValueError(f"Missing state strata for episodes {missing[:10]}")
    selected = [lookup[int(episode)] for episode in episode_ids]
    return {
        "all": np.ones(len(selected), dtype=bool),
        "free_flight": np.asarray(
            [row["state_stratum"] == "free_flight" for row in selected],
            dtype=bool,
        ),
        "collision_conditioned": np.asarray(
            [row["state_stratum"] == "collision_conditioned" for row in selected],
            dtype=bool,
        ),
    }


def validate_matching_strata(
    reference_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
    episode_ids: np.ndarray,
    *,
    reference_cell: str,
    candidate_cell: str,
    anchors: list[int],
) -> None:
    for anchor in anchors:
        reference = state_subset_masks(
            reference_rows,
            episode_ids,
            cell=reference_cell,
            anchor=anchor,
        )
        candidate = state_subset_masks(
            candidate_rows,
            episode_ids,
            cell=candidate_cell,
            anchor=anchor,
        )
        for subset in STATE_SUBSETS:
            if not np.array_equal(reference[subset], candidate[subset]):
                raise ValueError(
                    f"GT state stratum mismatch for anchor={anchor}, subset={subset}"
                )
