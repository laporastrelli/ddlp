"""Unsupervised physics-plausibility metrics for predicted latent rollouts."""

from __future__ import annotations

import numpy as np


def _pairwise_distances(q):
    diffs = q[:, :, :, None, :] - q[:, :, None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    eye = np.eye(q.shape[2], dtype=bool)[None, None]
    return np.where(eye, np.inf, dist)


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
