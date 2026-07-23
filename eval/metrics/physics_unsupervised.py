"""Unsupervised physics-plausibility metrics for predicted latent rollouts."""

from __future__ import annotations

import numpy as np


def _pairwise_distances(q):
    diffs = q[:, :, :, None, :] - q[:, :, None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    eye = np.eye(q.shape[2], dtype=bool)[None, None]
    return np.where(eye, np.inf, dist)


def _safe_mean(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(values)) if values.size and np.isfinite(values).any() else float("nan")


def _safe_ratio(num, denom, eps=1.0e-8):
    return float(float(num) / (float(denom) + eps))


def compute_unsupervised_physics_episode_diagnostics(
    pred_active_px,
    *,
    radius_px=4.0,
    image_size=64,
    contact_margin_px=1.0,
    penetration_margin_px=0.5,
    episode_indices=None,
    late_start=None,
    late_end=None,
    eps=1.0e-8,
):
    """Compute target-free physics diagnostics separately for each episode."""
    q = np.asarray(pred_active_px, dtype=np.float32)
    if q.ndim != 4 or q.shape[-1] != 2:
        raise ValueError(f"expected pred_active_px [E,T,N,2], got {q.shape}")
    episodes, horizon = int(q.shape[0]), int(q.shape[1])
    if episode_indices is None:
        episode_indices = np.arange(episodes, dtype=np.int64)
    episode_indices = np.asarray(episode_indices, dtype=np.int64)
    if episode_indices.shape[0] != episodes:
        raise ValueError(
            f"episode_indices must have length {episodes}, got {episode_indices.shape}"
        )
    late_start = horizon // 2 if late_start is None else int(late_start)
    late_start = max(0, min(late_start, horizon - 1))
    late_end = horizon if late_end is None else int(late_end)
    late_end = max(late_start + 1, min(late_end, horizon))

    v = np.diff(q, axis=1)
    a = np.diff(v, axis=1)
    speed = np.linalg.norm(v, axis=-1)
    accel_norm = np.linalg.norm(a, axis=-1)
    accel_total = accel_norm.sum(axis=-1)
    momentum = v.sum(axis=2)
    kinetic = 0.5 * (speed ** 2).sum(axis=2)

    pair_dist = _pairwise_distances(q)
    ball_contact = pair_dist <= (2.0 * radius_px + contact_margin_px)
    any_ball_contact = ball_contact.any(axis=(-2, -1))
    overlap = pair_dist < (2.0 * radius_px - penetration_margin_px)
    any_overlap = overlap.any(axis=(-2, -1))

    lo = float(radius_px)
    hi = float(image_size - 1 - radius_px)
    wall_contact_obj = (
        (q[..., 0] <= lo + contact_margin_px)
        | (q[..., 0] >= hi - contact_margin_px)
        | (q[..., 1] <= lo + contact_margin_px)
        | (q[..., 1] >= hi - contact_margin_px)
    )
    any_wall_contact = wall_contact_obj.any(axis=-1)
    out_of_bounds_obj = (
        (q[..., 0] < lo - penetration_margin_px)
        | (q[..., 0] > hi + penetration_margin_px)
        | (q[..., 1] < lo - penetration_margin_px)
        | (q[..., 1] > hi + penetration_margin_px)
    )

    contact_acc = any_ball_contact[:, 1:-1] | any_wall_contact[:, 1:-1]
    free_acc = ~contact_acc
    delta_p = np.linalg.norm(np.diff(momentum, axis=1), axis=-1)
    speed_denom = speed[:, :-1].sum(axis=-1) + eps
    momentum_step_drift = delta_p / speed_denom
    delta_e = np.abs(np.diff(kinetic, axis=1))
    kinetic_step_drift = delta_e / (np.abs(kinetic[:, :-1]) + eps)

    rows = []
    for e in range(episodes):
        late_q = slice(late_start, late_end)
        late_v = slice(min(late_start, speed.shape[1] - 1), min(late_end, speed.shape[1]))
        late_a_start = min(max(late_start - 1, 0), max(accel_total.shape[1] - 1, 0))
        late_a_end = min(max(late_end - 1, late_a_start + 1), accel_total.shape[1])
        acc_slice = slice(late_a_start, late_a_end)
        free_all = free_acc[e]
        free_late = free_acc[e, acc_slice]

        row = {
            "episode_index": int(episode_indices[e]),
            "physics_late_start": int(late_start),
            "physics_late_end": int(late_end),
            "physics_mean_speed": _safe_mean(speed[e]),
            "physics_mean_speed_late": _safe_mean(speed[e, late_v]),
            "physics_speed_initial": _safe_mean(speed[e, :1]),
            "physics_speed_final": _safe_mean(speed[e, -1:]),
            "physics_speed_final_over_initial": _safe_ratio(_safe_mean(speed[e, -1:]), _safe_mean(speed[e, :1])),
            "physics_kinetic_energy_initial": _safe_mean(kinetic[e, :1]),
            "physics_kinetic_energy_final": _safe_mean(kinetic[e, -1:]),
            "physics_kinetic_energy_final_over_initial": _safe_ratio(_safe_mean(kinetic[e, -1:]), _safe_mean(kinetic[e, :1])),
            "physics_kinetic_energy_late": _safe_mean(kinetic[e, late_v]),
            "physics_overlap_rate": float(any_overlap[e].mean()),
            "physics_overlap_rate_late": float(any_overlap[e, late_q].mean()),
            "physics_out_of_bounds_rate": float(out_of_bounds_obj[e].any(axis=-1).mean()),
            "physics_out_of_bounds_rate_late": float(out_of_bounds_obj[e, late_q].any(axis=-1).mean()),
            "physics_ball_contact_rate": float(any_ball_contact[e].mean()),
            "physics_wall_contact_rate": float(any_wall_contact[e].mean()),
            "physics_min_pairwise_distance_late": _safe_mean(np.nanmin(pair_dist[e, late_q], axis=(-2, -1))),
            "physics_finite_position_rate": float(np.isfinite(q[e]).all(axis=-1).mean()),
            "physics_nonfinite_timestep_rate": float((~np.isfinite(q[e]).all(axis=(-1, -2))).mean()),
        }
        row["physics_free_flight_acceleration_norm"] = (
            _safe_mean(accel_total[e][free_all])
            if free_all.any()
            else float("nan")
        )
        row["physics_free_flight_momentum_step_drift"] = (
            _safe_mean(momentum_step_drift[e][free_all])
            if free_all.any()
            else float("nan")
        )
        row["physics_free_flight_kinetic_step_drift"] = (
            _safe_mean(kinetic_step_drift[e][free_all])
            if free_all.any()
            else float("nan")
        )
        row["physics_free_flight_acceleration_norm_late"] = (
            _safe_mean(accel_total[e, acc_slice][free_late])
            if free_late.any()
            else float("nan")
        )
        row["physics_free_flight_momentum_step_drift_late"] = (
            _safe_mean(momentum_step_drift[e, acc_slice][free_late])
            if free_late.any()
            else float("nan")
        )
        row["physics_free_flight_kinetic_step_drift_late"] = (
            _safe_mean(kinetic_step_drift[e, acc_slice][free_late])
            if free_late.any()
            else float("nan")
        )
        rows.append(row)
    return rows


def compute_unsupervised_physics_metrics(
    pred_active_px,
    *,
    radius_px=4.0,
    image_size=64,
    contact_margin_px=1.0,
    penetration_margin_px=0.5,
    eps=1.0e-8,
):
    """Compute physics metrics using only the predicted active trajectory."""
    q = np.asarray(pred_active_px, dtype=np.float32)
    if q.ndim != 4 or q.shape[-1] != 2:
        raise ValueError(f"expected pred_active_px [E,T,N,2], got {q.shape}")
    v = np.diff(q, axis=1)
    a = np.diff(v, axis=1)
    speed = np.linalg.norm(v, axis=-1)
    accel_norm = np.linalg.norm(a, axis=-1)
    momentum = v.sum(axis=2)
    kinetic = 0.5 * (speed ** 2).sum(axis=2)

    pair_dist = _pairwise_distances(q)
    ball_contact = pair_dist <= (2.0 * radius_px + contact_margin_px)
    any_ball_contact = ball_contact.any(axis=(-2, -1))
    overlap = pair_dist < (2.0 * radius_px - penetration_margin_px)
    any_overlap = overlap.any(axis=(-2, -1))

    lo = float(radius_px)
    hi = float(image_size - 1 - radius_px)
    wall_contact_obj = (
        (q[..., 0] <= lo + contact_margin_px)
        | (q[..., 0] >= hi - contact_margin_px)
        | (q[..., 1] <= lo + contact_margin_px)
        | (q[..., 1] >= hi - contact_margin_px)
    )
    any_wall_contact = wall_contact_obj.any(axis=-1)
    out_of_bounds_obj = (
        (q[..., 0] < lo - penetration_margin_px)
        | (q[..., 0] > hi + penetration_margin_px)
        | (q[..., 1] < lo - penetration_margin_px)
        | (q[..., 1] > hi + penetration_margin_px)
    )

    # Acceleration timestep t corresponds to q at t+1 and velocity change v[t]->v[t+1].
    contact_acc = (
        any_ball_contact[:, 1:-1]
        | any_wall_contact[:, 1:-1]
    )
    free_acc = ~contact_acc
    accel_total = accel_norm.sum(axis=-1)
    accel_sum = accel_norm.sum()
    off_contact_impulse = accel_norm[free_acc].sum() if free_acc.any() else 0.0
    off_contact_ratio = float(off_contact_impulse / (accel_sum + eps))

    # Consecutive velocity-step momentum/energy changes, aligned with acceleration.
    delta_p = np.linalg.norm(np.diff(momentum, axis=1), axis=-1)
    speed_denom = speed[:, :-1].sum(axis=-1) + eps
    momentum_step_drift = delta_p / speed_denom
    delta_e = np.abs(np.diff(kinetic, axis=1))
    kinetic_step_drift = delta_e / (np.abs(kinetic[:, :-1]) + eps)

    # Ball-ball impulse anti-symmetry for predicted ball contacts away from walls.
    anti = []
    n_obj = q.shape[2]
    for i in range(n_obj):
        for j in range(i + 1, n_obj):
            mask = (
                ball_contact[:, 1:-1, i, j]
                & (~any_wall_contact[:, 1:-1])
            )
            if mask.any():
                anti.append(np.linalg.norm(a[:, :, i] + a[:, :, j], axis=-1)[mask])
    impulse_antisymmetry = (
        float(np.concatenate(anti).mean()) if anti else float("nan")
    )

    # Wall violation: at boundary/contact, velocity should not keep pushing outward.
    # Positive values below represent outward velocity components.
    v_q = v
    q_v = q[:, :-1]
    outward_components = []
    outward_components.append(np.where(q_v[..., 0] <= lo + contact_margin_px, -v_q[..., 0], 0.0))
    outward_components.append(np.where(q_v[..., 0] >= hi - contact_margin_px, v_q[..., 0], 0.0))
    outward_components.append(np.where(q_v[..., 1] <= lo + contact_margin_px, -v_q[..., 1], 0.0))
    outward_components.append(np.where(q_v[..., 1] >= hi - contact_margin_px, v_q[..., 1], 0.0))
    outward = np.maximum.reduce(outward_components)
    wall_velocity_violation_rate = float((outward > 0.1).mean())

    per_timestep = []
    for t in range(q.shape[1]):
        row = {
            "timestep": int(t),
            "ball_contact_rate": float(any_ball_contact[:, t].mean()),
            "wall_contact_rate": float(any_wall_contact[:, t].mean()),
            "overlap_rate": float(any_overlap[:, t].mean()),
            "out_of_bounds_rate": float(out_of_bounds_obj[:, t].any(axis=-1).mean()),
        }
        if t < v.shape[1]:
            row["mean_speed"] = float(speed[:, t].mean())
            row["kinetic_energy"] = float(kinetic[:, t].mean())
            row["momentum_norm"] = float(np.linalg.norm(momentum[:, t], axis=-1).mean())
        else:
            row["mean_speed"] = np.nan
            row["kinetic_energy"] = np.nan
            row["momentum_norm"] = np.nan
        if 0 < t < q.shape[1] - 1:
            idx = t - 1
            row["acceleration_norm"] = float(accel_total[:, idx].mean())
            row["free_flight_rate"] = float(free_acc[:, idx].mean())
            row["free_flight_acceleration_norm"] = (
                float(accel_total[:, idx][free_acc[:, idx]].mean())
                if free_acc[:, idx].any()
                else np.nan
            )
            row["free_flight_momentum_step_drift"] = (
                float(momentum_step_drift[:, idx][free_acc[:, idx]].mean())
                if free_acc[:, idx].any()
                else np.nan
            )
            row["free_flight_kinetic_step_drift"] = (
                float(kinetic_step_drift[:, idx][free_acc[:, idx]].mean())
                if free_acc[:, idx].any()
                else np.nan
            )
        else:
            row["acceleration_norm"] = np.nan
            row["free_flight_rate"] = np.nan
            row["free_flight_acceleration_norm"] = np.nan
            row["free_flight_momentum_step_drift"] = np.nan
            row["free_flight_kinetic_step_drift"] = np.nan
        per_timestep.append(row)

    summary = {
        "radius_px": float(radius_px),
        "contact_margin_px": float(contact_margin_px),
        "mean_speed": float(speed.mean()),
        "speed_initial_mean": float(speed[:, 0].mean()),
        "speed_final_mean": float(speed[:, -1].mean()),
        "speed_final_over_initial": float(speed[:, -1].mean() / (speed[:, 0].mean() + eps)),
        "mean_acceleration_norm": float(accel_norm.sum(axis=-1).mean()),
        "free_flight_acceleration_norm": (
            float(accel_total[free_acc].mean()) if free_acc.any() else float("nan")
        ),
        "free_flight_momentum_step_drift": (
            float(momentum_step_drift[free_acc].mean()) if free_acc.any() else float("nan")
        ),
        "free_flight_kinetic_step_drift": (
            float(kinetic_step_drift[free_acc].mean()) if free_acc.any() else float("nan")
        ),
        "kinetic_energy_initial": float(kinetic[:, 0].mean()),
        "kinetic_energy_final": float(kinetic[:, -1].mean()),
        "kinetic_energy_final_over_initial": float(kinetic[:, -1].mean() / (kinetic[:, 0].mean() + eps)),
        "ball_ball_impulse_antisymmetry": impulse_antisymmetry,
        "off_contact_impulse_ratio": off_contact_ratio,
        "overlap_rate": float(any_overlap.mean()),
        "out_of_bounds_rate": float(out_of_bounds_obj.any(axis=-1).mean()),
        "wall_velocity_violation_rate": wall_velocity_violation_rate,
        "ball_contact_rate": float(any_ball_contact.mean()),
        "wall_contact_rate": float(any_wall_contact.mean()),
        "free_flight_fraction": float(free_acc.mean()),
    }
    return per_timestep, summary
