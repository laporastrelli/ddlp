"""Supervised object-state metrics for rollout evaluation."""

from __future__ import annotations

import itertools

import numpy as np


def _permutations(n):
    return np.asarray(list(itertools.permutations(range(n))), dtype=np.int64)


def hungarian_errors(pred_positions_px, gt_positions_px):
    """Hungarian matching by exhaustive permutations for small N.

    Args:
        pred_positions_px: ``[..., N, 2]`` predicted positions.
        gt_positions_px: ``[..., N, 2]`` GT positions.

    Returns:
        errors: ``[..., N]`` matched Euclidean errors.
        assignment: ``[..., N]`` predicted index assigned to each GT object.
    """
    pred = np.asarray(pred_positions_px, dtype=np.float32)
    gt = np.asarray(gt_positions_px, dtype=np.float32)
    if pred.shape != gt.shape or pred.shape[-1] != 2:
        raise ValueError(f"pred and gt must both have shape [...,N,2], got {pred.shape}, {gt.shape}")
    n_obj = pred.shape[-2]
    flat_pred = pred.reshape(-1, n_obj, 2)
    flat_gt = gt.reshape(-1, n_obj, 2)
    perms = _permutations(n_obj)
    all_pred = flat_pred[:, perms, :]
    dist = np.linalg.norm(all_pred - flat_gt[:, None, :, :], axis=-1)
    cost = dist.sum(axis=-1)
    best = cost.argmin(axis=-1)
    errors = dist[np.arange(dist.shape[0]), best]
    assignment = perms[best]
    return (
        errors.reshape(*pred.shape[:-2], n_obj),
        assignment.reshape(*pred.shape[:-2], n_obj),
    )


def fixed_assignment_from_frame(pred_positions_px, gt_positions_px, frame_index):
    """Match active predicted slots to GT objects at one reference frame."""
    pred = np.asarray(pred_positions_px, dtype=np.float32)
    gt = np.asarray(gt_positions_px, dtype=np.float32)
    errors, assignment = hungarian_errors(pred[:, frame_index], gt[:, frame_index])
    return assignment, errors


def apply_assignment(pred_positions_px, assignment):
    """Reorder predicted active slots according to per-episode assignment.

    ``assignment[e, i]`` gives the predicted slot index assigned to GT object
    ``i`` in episode ``e``.
    """
    pred = np.asarray(pred_positions_px, dtype=np.float32)
    assignment = np.asarray(assignment, dtype=np.int64)
    if pred.ndim != 4:
        raise ValueError(f"pred_positions_px must have shape [E,T,N,2], got {pred.shape}")
    if assignment.shape != (pred.shape[0], pred.shape[2]):
        raise ValueError(
            f"assignment must have shape [E,N], got {assignment.shape} for pred {pred.shape}"
        )
    out = np.empty_like(pred)
    for episode in range(pred.shape[0]):
        out[episode] = pred[episode][:, assignment[episode]]
    return out


def duplicate_rate(pred_positions_px, thresholds=(4.0, 6.0, 8.0)):
    pred = np.asarray(pred_positions_px, dtype=np.float32)
    diffs = pred[:, :, :, None, :] - pred[:, :, None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    eye = np.eye(pred.shape[2], dtype=bool)[None, None]
    dist = np.where(eye, np.inf, dist)
    min_dist = dist.min(axis=(-2, -1))
    return {
        f"duplicate_rate_lt_{int(threshold)}px": float((min_dist < threshold).mean())
        for threshold in thresholds
    }


def compute_supervised_state_metrics(
    pred_active_px,
    gt_positions_px,
    *,
    cond_steps=10,
    coverage_thresholds=(4.0, 6.0, 8.0, 10.0),
):
    """Compute supervised object-state metrics.

    Position coverage uses per-frame Hungarian matching.  Velocity metrics use
    a fixed identity assignment determined at the final conditioning frame.
    """
    pred = np.asarray(pred_active_px, dtype=np.float32)
    gt = np.asarray(gt_positions_px, dtype=np.float32)
    if pred.shape != gt.shape:
        raise ValueError(f"pred_active_px and gt_positions_px must match, got {pred.shape}, {gt.shape}")
    if pred.ndim != 4 or pred.shape[-1] != 2:
        raise ValueError(f"expected [E,T,N,2], got {pred.shape}")

    errors, _ = hungarian_errors(pred, gt)
    sq_errors, _ = hungarian_errors(pred, gt)
    sq_errors = sq_errors ** 2
    frame_max = errors.max(axis=-1)
    position_de_t = errors.mean(axis=(0, 2))
    position_mse_t = sq_errors.mean(axis=-1).mean(axis=0)
    running_ade_t = np.cumsum(position_de_t) / np.arange(1, len(position_de_t) + 1)

    ref = max(0, min(int(cond_steps) - 1, pred.shape[1] - 1))
    assignment, assignment_errors = fixed_assignment_from_frame(pred, gt, ref)
    pred_id = apply_assignment(pred, assignment)
    identity_errors = np.linalg.norm(pred_id - gt, axis=-1)
    pred_vel = np.diff(pred_id, axis=1)
    gt_vel = np.diff(gt, axis=1)
    velocity_sq = ((pred_vel - gt_vel) ** 2).sum(axis=-1)

    per_timestep = []
    for t in range(pred.shape[1]):
        row = {
            "timestep": int(t),
            "position_de": float(position_de_t[t]),
            "position_mse": float(position_mse_t[t]),
            "running_ade": float(running_ade_t[t]),
            "identity_position_de": float(identity_errors[:, t].mean()),
            "frame_max_error": float(frame_max[:, t].mean()),
        }
        for threshold in coverage_thresholds:
            row[f"all_object_coverage_{int(threshold)}px"] = float(
                (frame_max[:, t] <= float(threshold)).mean()
            )
            row[f"missing_object_rate_{int(threshold)}px"] = float(
                (frame_max[:, t] > float(threshold)).mean()
            )
        if t < pred.shape[1] - 1:
            row["velocity_mse"] = float(velocity_sq[:, t].mean())
        else:
            row["velocity_mse"] = np.nan
        per_timestep.append(row)

    summary = {
        "position_de_mean": float(errors.mean()),
        "position_mse_mean": float(sq_errors.mean(axis=-1).mean()),
        "running_ade_final": float(running_ade_t[-1]),
        "fde": float(errors[:, -1].mean()),
        "identity_position_de_mean": float(identity_errors.mean()),
        "velocity_mse_mean": float(velocity_sq.mean()),
        "assignment_ref_frame": int(ref),
        "assignment_ref_error_px": float(assignment_errors.mean()),
    }
    for threshold in coverage_thresholds:
        summary[f"all_object_coverage_{int(threshold)}px"] = float(
            (frame_max <= float(threshold)).mean()
        )
        summary[f"missing_object_rate_{int(threshold)}px"] = float(
            (frame_max > float(threshold)).mean()
        )
    summary.update(duplicate_rate(pred))
    return per_timestep, summary


def compute_supervised_state_episode_metrics(
    pred_active_px,
    gt_positions_px,
    *,
    cond_steps=10,
):
    """Return compact per-episode/per-timestep supervised state metrics."""
    pred = np.asarray(pred_active_px, dtype=np.float32)
    gt = np.asarray(gt_positions_px, dtype=np.float32)
    if pred.shape != gt.shape or pred.ndim != 4 or pred.shape[-1] != 2:
        raise ValueError(
            "pred_active_px and gt_positions_px must match with shape "
            f"[E,T,N,2], got {pred.shape} and {gt.shape}"
        )

    errors, _ = hungarian_errors(pred, gt)
    ref = max(0, min(int(cond_steps) - 1, pred.shape[1] - 1))
    assignment, assignment_errors = fixed_assignment_from_frame(pred, gt, ref)
    pred_id = apply_assignment(pred, assignment)
    identity_errors = np.linalg.norm(pred_id - gt, axis=-1)
    velocity_sq = ((np.diff(pred_id, axis=1) - np.diff(gt, axis=1)) ** 2).sum(
        axis=-1
    )
    velocity_mse = np.full(pred.shape[:2], np.nan, dtype=np.float32)
    velocity_mse[:, :-1] = velocity_sq.mean(axis=-1)

    return {
        "position_de": errors.mean(axis=-1).astype(np.float32, copy=False),
        "position_mse": (errors ** 2).mean(axis=-1).astype(np.float32, copy=False),
        "identity_position_de": identity_errors.mean(axis=-1).astype(
            np.float32, copy=False
        ),
        "frame_max_error": errors.max(axis=-1).astype(np.float32, copy=False),
        "velocity_mse": velocity_mse,
        "assignment_ref_error_px": assignment_errors.mean(axis=-1).astype(
            np.float32, copy=False
        ),
        "assignment_active_col_by_gt": assignment.astype(np.int64, copy=False),
    }
