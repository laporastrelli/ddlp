"""Pure geometry and pairing helpers for cross-cohort residual transfer."""

from __future__ import annotations

import hashlib

import numpy as np


def stable_seed(base: int, *parts: object) -> int:
    text = ":".join(str(value) for value in (base, *parts))
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _unit_basis(
    velocity: np.ndarray,
    *,
    fallback: np.ndarray | None = None,
    eps: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray]:
    velocity = np.asarray(velocity, dtype=np.float64)
    if velocity.shape[-1] != 2:
        raise ValueError(f"Expected [...,2] velocity vectors, got {velocity.shape}")
    speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
    if fallback is not None:
        fallback = np.asarray(fallback, dtype=np.float64)
        if fallback.shape != velocity.shape:
            raise ValueError("Fallback velocity shape does not match velocity")
        velocity = np.where(speed <= eps, fallback, velocity)
        speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
    if np.any(speed <= eps):
        raise ValueError("Cannot define a local frame for a near-zero velocity")
    tangent = velocity / speed
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    return tangent, normal


def local_frame_transfer(
    residual: np.ndarray,
    donor_velocity: np.ndarray,
    recipient_velocity: np.ndarray,
    *,
    donor_fallback: np.ndarray | None = None,
    recipient_fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Rotate a residual from the donor tangent-normal frame to the recipient."""
    residual = np.asarray(residual, dtype=np.float64)
    donor_tangent, donor_normal = _unit_basis(
        donor_velocity,
        fallback=donor_fallback,
    )
    recipient_tangent, recipient_normal = _unit_basis(
        recipient_velocity,
        fallback=recipient_fallback,
    )
    if residual.shape != donor_tangent.shape or residual.shape != recipient_tangent.shape:
        raise ValueError(
            "Residual, donor velocity and recipient velocity must have matching shapes"
        )
    along = np.sum(residual * donor_tangent, axis=-1, keepdims=True)
    across = np.sum(residual * donor_normal, axis=-1, keepdims=True)
    return along * recipient_tangent + across * recipient_normal


def paired_donor_rows(
    donor_episode_ids: np.ndarray,
    recipient_episode_ids: np.ndarray,
    *,
    donor_cohort: str,
    recipient_cohort: str,
    seed: int,
) -> np.ndarray:
    donor_episode_ids = np.asarray(donor_episode_ids, dtype=np.int64)
    recipient_episode_ids = np.asarray(recipient_episode_ids, dtype=np.int64)
    if donor_episode_ids.size == 0 or recipient_episode_ids.size == 0:
        raise ValueError("Donor and recipient populations must be nonempty")
    if donor_cohort == recipient_cohort:
        lookup = {int(value): index for index, value in enumerate(donor_episode_ids)}
        missing = [int(value) for value in recipient_episode_ids if int(value) not in lookup]
        if missing:
            raise ValueError(f"Diagonal donor pairing is missing episode IDs {missing[:10]}")
        return np.asarray(
            [lookup[int(value)] for value in recipient_episode_ids],
            dtype=np.int64,
        )
    rng = np.random.default_rng(
        stable_seed(seed, donor_cohort, recipient_cohort)
    )
    blocks = []
    remaining = int(recipient_episode_ids.size)
    while remaining > 0:
        permutation = rng.permutation(donor_episode_ids.size)
        take = min(remaining, donor_episode_ids.size)
        blocks.append(permutation[:take])
        remaining -= take
    return np.concatenate(blocks).astype(np.int64, copy=False)
