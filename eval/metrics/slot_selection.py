"""Unsupervised active-slot selection utilities.

The A/B balls experiments use ``n_kp_enc=6`` while the scene contains three
physical balls.  These helpers select a fixed set of active physical slots from
the conditioning window using only model activations: rendered alpha mass and a
spatial diversity/NMS rule.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SlotSelectionResult:
    active_slot_ids: np.ndarray
    scores: np.ndarray
    reference_positions_px: np.ndarray
    min_selected_distance_px: np.ndarray


def latent_yx_to_pixel_xy(z_yx, *, image_size=64, kp_range=(-1.0, 1.0)):
    """Convert DDLP latent [y, x] coordinates to pixel [x, y]."""
    z = np.asarray(z_yx, dtype=np.float32)
    lo, hi = float(kp_range[0]), float(kp_range[1])
    span = hi - lo
    y = (z[..., 0] - lo) / span * float(image_size - 1)
    x = (z[..., 1] - lo) / span * float(image_size - 1)
    return np.stack([x, y], axis=-1).astype(np.float32, copy=False)


def pixel_xy_to_latent_yx(xy, *, image_size=64, kp_range=(-1.0, 1.0)):
    """Convert pixel [x, y] coordinates to DDLP latent [y, x]."""
    xy = np.asarray(xy, dtype=np.float32)
    lo, hi = float(kp_range[0]), float(kp_range[1])
    span = hi - lo
    x_lat = xy[..., 0] / float(image_size - 1) * span + lo
    y_lat = xy[..., 1] / float(image_size - 1) * span + lo
    return np.stack([y_lat, x_lat], axis=-1).astype(np.float32, copy=False)


def _min_pairwise_distance(points):
    points = np.asarray(points, dtype=np.float32)
    if points.shape[0] < 2:
        return np.inf
    diffs = points[:, None, :] - points[None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    dist += np.eye(points.shape[0], dtype=np.float32) * 1.0e9
    return float(dist.min())


def greedy_diverse_topk(scores, positions_px, *, k=3, min_distance_px=8.0):
    """Select high-score slots while discouraging duplicate nearby slots.

    Args:
        scores: ``[E, K]`` slot scores.
        positions_px: ``[E, K, 2]`` reference slot positions in pixel [x, y].
        k: Number of active slots to select.
        min_distance_px: Greedy NMS/diversity threshold.

    Returns:
        ``[E, k]`` integer slot indices.
    """
    scores = np.asarray(scores, dtype=np.float32)
    positions = np.asarray(positions_px, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError(f"scores must have shape [E,K], got {scores.shape}")
    if positions.shape[:2] != scores.shape or positions.shape[-1] != 2:
        raise ValueError(
            "positions_px must have shape [E,K,2] matching scores; "
            f"got scores={scores.shape}, positions={positions.shape}"
        )
    episodes, num_slots = scores.shape
    if not 0 < int(k) <= num_slots:
        raise ValueError(f"k must be in [1,{num_slots}], got {k}")

    selected = np.zeros((episodes, int(k)), dtype=np.int64)
    for episode in range(episodes):
        order = np.argsort(-scores[episode], kind="stable")
        chosen = []
        for idx in order:
            if not chosen:
                chosen.append(int(idx))
            else:
                dist = np.linalg.norm(
                    positions[episode, idx][None] - positions[episode, chosen],
                    axis=-1,
                )
                if np.all(dist >= float(min_distance_px)):
                    chosen.append(int(idx))
            if len(chosen) == int(k):
                break
        if len(chosen) < int(k):
            for idx in order:
                idx = int(idx)
                if idx not in chosen:
                    chosen.append(idx)
                if len(chosen) == int(k):
                    break
        selected[episode] = np.asarray(chosen[: int(k)], dtype=np.int64)
    return selected


def select_active_slots_from_burnin(
    alpha_mass,
    positions_px,
    *,
    cond_steps=10,
    n_active=3,
    min_distance_px=8.0,
):
    """Select fixed active slots from a conditioning/burn-in window.

    Args:
        alpha_mass: ``[E, T_cond, K]`` alpha mass per slot.
        positions_px: ``[E, T_cond, K, 2]`` slot positions in pixel [x, y].
        cond_steps: Number of initial frames to use for selection.
        n_active: Number of active physical objects.
        min_distance_px: Diversity/NMS threshold.
    """
    alpha_mass = np.asarray(alpha_mass, dtype=np.float32)
    positions_px = np.asarray(positions_px, dtype=np.float32)
    if alpha_mass.ndim != 3:
        raise ValueError(f"alpha_mass must have shape [E,T,K], got {alpha_mass.shape}")
    if positions_px.shape[:3] != alpha_mass.shape or positions_px.shape[-1] != 2:
        raise ValueError(
            "positions_px must have shape [E,T,K,2] matching alpha_mass; "
            f"got alpha={alpha_mass.shape}, positions={positions_px.shape}"
        )
    window = max(1, min(int(cond_steps), alpha_mass.shape[1]))
    scores = alpha_mass[:, :window].mean(axis=1)
    reference_positions = positions_px[:, :window].mean(axis=1)
    active = greedy_diverse_topk(
        scores,
        reference_positions,
        k=int(n_active),
        min_distance_px=float(min_distance_px),
    )
    min_dist = np.asarray(
        [
            _min_pairwise_distance(reference_positions[e, active[e]])
            for e in range(active.shape[0])
        ],
        dtype=np.float32,
    )
    return SlotSelectionResult(
        active_slot_ids=active,
        scores=scores,
        reference_positions_px=reference_positions,
        min_selected_distance_px=min_dist,
    )


def gather_active_slots(values, active_slot_ids):
    """Gather per-episode active slots from ``values``.

    ``values`` should have shape ``[E, T, K, ...]`` and ``active_slot_ids``
    shape ``[E, A]``.
    """
    values = np.asarray(values)
    ids = np.asarray(active_slot_ids, dtype=np.int64)
    if values.ndim < 3:
        raise ValueError(f"values must have shape [E,T,K,...], got {values.shape}")
    if ids.ndim != 2 or ids.shape[0] != values.shape[0]:
        raise ValueError(
            f"active_slot_ids must have shape [E,A], got {ids.shape} for values {values.shape}"
        )
    gathered = []
    for episode in range(values.shape[0]):
        gathered.append(values[episode][:, ids[episode]])
    return np.stack(gathered, axis=0)


def best3_oracle_upper_bound(pred_positions_px, gt_positions_px):
    """GT-only diagnostic: best three predicted slots out of K.

    This should never be used as the main evaluation rule; it is only an upper
    bound for checking whether a model has enough good slots somewhere among
    its fixed-width K slots.
    """
    from .supervised_state import hungarian_errors

    pred = np.asarray(pred_positions_px, dtype=np.float32)
    gt = np.asarray(gt_positions_px, dtype=np.float32)
    if pred.ndim != 4 or gt.ndim != 4:
        raise ValueError("pred and gt must have shape [E,T,K/N,2]")
    num_slots = pred.shape[2]
    if gt.shape[2] != 3:
        raise ValueError("best3_oracle_upper_bound currently expects N=3")
    best_mean = None
    best_max = None
    for combo in itertools.combinations(range(num_slots), 3):
        selected = pred[:, :, combo, :]
        errors, _ = hungarian_errors(selected, gt)
        mean = errors.mean(axis=-1)
        max_err = errors.max(axis=-1)
        if best_mean is None:
            best_mean = mean
            best_max = max_err
        else:
            update = mean < best_mean
            best_mean = np.where(update, mean, best_mean)
            best_max = np.where(update, max_err, best_max)
    return {
        "oracle_best3_mean_error_px": float(best_mean.mean()),
        "oracle_best3_frame_max_error_px": float(best_max.mean()),
        "oracle_best3_all3_6px": float((best_max <= 6.0).mean()),
    }
