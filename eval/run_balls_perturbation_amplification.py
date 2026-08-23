#!/usr/bin/env python3
"""Run empirical perturbation-amplification baselines for BALLS_INTERACTION.

This script consumes the residual bundles produced by ``eval_ab_prior_rollout``
with ``--save-perturbation-inputs``.  For every selected model, episode, anchor,
and perturbation mode, it restarts the exact-replay-validated BALLS_INTERACTION
physics simulator from a perturbed GT state and compares the simulated rollout
against the original HDF5 ground truth and the learned-prior rollout.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.balls_interaction_simulator import (  # noqa: E402
    BallsInteractionSimulator,
    DEFAULT_GSWM_ROOT,
    overlap_signature,
)


DEFAULT_INPUT_DIR = Path(
    "outputs/matrix_a_g/balls/rollout_eval_g_v4_warmstart/"
    "perturbation_baseline_inputs"
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/matrix_a_g/balls/perturbation_amplification"
)
DEFAULT_CELLS = ["A", "B", "G_v4_warmstart"]
DEFAULT_ANCHORS = "11,15,20,25,30"
DEFAULT_RESIDUAL_SCALES = "1"
DEFAULT_MODES = [
    "oracle_replay",
    "position_only",
    "momentum_only",
    "position_velocity",
    "norm_matched_random",
]
SUPPORTED_MODES = [*DEFAULT_MODES, "pre_anchor_momentum"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    parser.add_argument("--anchors", default=DEFAULT_ANCHORS)
    parser.add_argument(
        "--residual-scales",
        default=DEFAULT_RESIDUAL_SCALES,
        help=(
            "Comma-separated multipliers applied to the selected residual. "
            "Multiple values activate the scale-aware output layout."
        ),
    )
    parser.add_argument("--modes", nargs="+", default=DEFAULT_MODES)
    parser.add_argument(
        "--comparison-steps",
        type=int,
        default=None,
        help=(
            "Number of states compared per anchor, including the anchor state. "
            "Defaults to the largest common window, horizon - max(anchor)."
        ),
    )
    parser.add_argument(
        "--perturbation-source",
        choices=["gt_residual", "posterior_residual"],
        default="gt_residual",
        help=(
            "Residual source for non-oracle perturbations. gt_residual injects "
            "prior - GT simulator state. posterior_residual injects "
            "prior - posterior inferred state."
        ),
    )
    parser.add_argument("--episodes", default=None)
    parser.add_argument(
        "--exclude-episode-ids",
        default="",
        help=(
            "Comma-separated dataset episode IDs excluded after --episodes "
            "selection and before --max-episodes truncation."
        ),
    )
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--gswm-root", type=Path, default=DEFAULT_GSWM_ROOT)
    parser.add_argument(
        "--fd-endpoint-tolerance",
        type=float,
        default=1.0e-6,
        help=(
            "Pixel/frame tolerance used to compare the finite-difference "
            "event proxy against exact simulator event labels."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-save-frames",
        action="store_true",
        help="Compute frame metrics but do not persist simulated frame arrays.",
    )
    parser.add_argument(
        "--no-render-frames",
        action="store_true",
        help="Skip simulated frame rendering and frame-space metrics.",
    )
    return parser.parse_args()


def _parse_int_list(value: str | None) -> list[int] | None:
    if value is None or not str(value).strip():
        return None
    out = []
    for piece in str(value).split(","):
        piece = piece.strip()
        if piece:
            out.append(int(piece))
    if not out:
        raise ValueError(f"Expected comma-separated integers, got {value!r}")
    return out


def _parse_float_list(value: str | None) -> list[float]:
    if value is None:
        raise ValueError("Expected comma-separated residual scales")
    out = []
    for piece in str(value).split(","):
        piece = piece.strip()
        if piece:
            scale = float(piece)
            if not np.isfinite(scale) or scale < 0.0:
                raise ValueError(
                    "Residual scales must be finite and nonnegative; "
                    f"got {piece!r}"
                )
            out.append(scale)
    if not out:
        raise ValueError(f"Expected comma-separated floats, got {value!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"Residual scales contain duplicates: {out}")
    return out


def _scale_token(scale: float) -> str:
    return f"{float(scale):.8f}".rstrip("0").rstrip(".").replace(".", "p")


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


def _select_episode_rows(
    residuals: dict[str, np.ndarray],
    *,
    episodes: str | None,
    exclude_episode_ids: str | None = None,
    max_episodes: int | None = None,
) -> np.ndarray:
    episode_indices = np.asarray(residuals["episode_indices"], dtype=np.int64)
    if episodes is None:
        rows = np.arange(episode_indices.shape[0], dtype=np.int64)
    else:
        requested = np.asarray(_parse_int_list(episodes), dtype=np.int64)
        lookup = {int(ep): row for row, ep in enumerate(episode_indices)}
        missing = [int(ep) for ep in requested if int(ep) not in lookup]
        if missing:
            raise ValueError(f"Requested episodes not present in residual bundle: {missing}")
        rows = np.asarray([lookup[int(ep)] for ep in requested], dtype=np.int64)
    excluded = set(_parse_int_list(exclude_episode_ids) or [])
    if excluded:
        rows = rows[
            np.asarray(
                [int(episode_indices[row]) not in excluded for row in rows],
                dtype=bool,
            )
        ]
    if max_episodes is not None:
        rows = rows[: int(max_episodes)]
    if rows.size == 0:
        raise ValueError("No episodes selected")
    return rows


def _classify_anchor_states(
    *,
    simulator: BallsInteractionSimulator,
    residuals: dict[str, np.ndarray],
    cell: str,
    anchor: int,
    episode_rows: np.ndarray,
    fd_endpoint_tolerance: float,
) -> list[dict[str, object]]:
    """Classify incoming and future transitions using exact simulator events."""
    tolerance = float(fd_endpoint_tolerance)
    if tolerance < 0.0:
        raise ValueError(
            f"fd_endpoint_tolerance must be nonnegative, got {tolerance}"
        )
    episode_indices = residuals["episode_indices"]
    strata = []
    for episode_row_value in episode_rows:
        episode_row = int(episode_row_value)
        episode_index = int(episode_indices[episode_row])
        sl = slice(anchor - 1, None)
        num_replay_steps = int(
            residuals["gt_q_px_xy"][episode_row, sl].shape[0]
        )
        replay = simulator.simulate_from_state(
            residuals["gt_q_px_xy"][episode_row, anchor - 1],
            residuals["gt_v_px_xy"][episode_row, anchor - 1],
            residuals["gt_sizes"][episode_row, sl],
            residuals["gt_masses"][episode_row, sl],
            residuals["gt_colors"][episode_row, sl],
            residuals["gt_shapes"][episode_row, sl],
            num_steps=num_replay_steps,
            layers=residuals["gt_layers"][episode_row, sl],
            present=residuals["gt_present"][episode_row, sl],
            render=False,
            return_events=True,
        )
        gt_positions = residuals["gt_q_px_xy"][episode_row, sl]
        gt_velocities = residuals["gt_v_px_xy"][episode_row, sl]
        if not np.array_equal(replay["positions"], gt_positions):
            raise RuntimeError(
                "Incoming-transition position replay was not bit exact for "
                f"cell={cell}, episode={episode_index}, anchor={anchor}"
            )
        if not np.array_equal(replay["velocities"], gt_velocities):
            raise RuntimeError(
                "Incoming-transition velocity replay was not bit exact for "
                f"cell={cell}, episode={episode_index}, anchor={anchor}"
            )

        wall_by_transition = replay["wall_bounce_by_transition"].astype(bool)
        collision_by_transition = replay[
            "object_collision_by_transition"
        ].astype(bool)
        event_by_transition = (
            wall_by_transition | collision_by_transition
        )
        wall_affected = wall_by_transition[0]
        collision_affected = replay[
            "object_collision_by_transition"
        ][0].astype(bool)
        event_affected = wall_affected | collision_affected
        future_event_any = event_by_transition[1:].any(axis=1)
        future_indices = np.flatnonzero(future_event_any)
        first_future_event_transition = (
            int(future_indices[0] + 1) if future_indices.size else -1
        )
        if first_future_event_transition < 0:
            future_contact_stratum = "no_future_contact"
        elif first_future_event_transition <= 5:
            future_contact_stratum = "future_contact_1_5"
        elif first_future_event_transition <= 20:
            future_contact_stratum = "future_contact_6_20"
        else:
            future_contact_stratum = "future_contact_after_20"
        fd_velocity = (
            residuals["gt_q_px_xy"][episode_row, anchor]
            - residuals["gt_q_px_xy"][episode_row, anchor - 1]
        )
        endpoint_velocity = residuals["gt_v_px_xy"][episode_row, anchor]
        fd_endpoint_error = np.linalg.norm(
            fd_velocity - endpoint_velocity,
            axis=-1,
        )
        fd_affected = fd_endpoint_error > tolerance
        event_any = bool(event_affected.any())
        fd_any = bool(fd_affected.any())
        row = {
            "cell": cell,
            "episode_row": episode_row,
            "episode_index": episode_index,
            "anchor": int(anchor),
            "incoming_object_collision": int(collision_affected.any()),
            "incoming_wall_bounce": int(wall_affected.any()),
            "incoming_velocity_change": int(event_any),
            "first_future_event_transition": first_future_event_transition,
            "future_contact_stratum": future_contact_stratum,
            "future_object_collision": int(collision_by_transition[1:].any()),
            "future_wall_bounce": int(wall_by_transition[1:].any()),
            "affected_object_count": int(event_affected.sum()),
            "affected_object_ids": ",".join(
                str(index) for index in np.flatnonzero(event_affected)
            ),
            "fd_affected_object_count": int(fd_affected.sum()),
            "fd_affected_object_ids": ",".join(
                str(index) for index in np.flatnonzero(fd_affected)
            ),
            "fd_endpoint_tolerance_px_per_frame": tolerance,
            "fd_endpoint_rmse_px_per_frame": float(
                np.sqrt(np.mean(fd_endpoint_error**2))
            ),
            "fd_endpoint_max_px_per_frame": float(fd_endpoint_error.max()),
            "fd_proxy_affected": int(fd_any),
            "event_proxy_agree": int(event_any == fd_any),
            "state_stratum": (
                "collision_conditioned" if event_any else "free_flight"
            ),
        }
        for object_index, value in enumerate(fd_endpoint_error):
            row[
                f"fd_endpoint_error_object_{object_index}_px_per_frame"
            ] = float(value)
            row[f"event_affected_object_{object_index}"] = int(
                event_affected[object_index]
            )
        strata.append(row)
    return strata


def _normalized_frame_mse(a: np.ndarray, b: np.ndarray) -> float:
    diff = (a.astype(np.float64) - b.astype(np.float64)) / 255.0
    return float(np.mean(diff * diff))


def _vector_mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared Euclidean error, averaged over all non-vector axes."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    if diff.shape[-1] != 2:
        raise ValueError(f"Expected 2D vectors, got shape {diff.shape}")
    return float(np.mean(np.sum(diff * diff, axis=-1)))


def _vector_rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.sqrt(max(0.0, _vector_mse(a, b))))


def _per_timestep_rmse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a.astype(np.float64) - b.astype(np.float64)
    if diff.ndim < 2 or diff.shape[-1] != 2:
        raise ValueError(f"Expected [T,...,2] vectors, got shape {diff.shape}")
    squared_distance = np.sum(diff * diff, axis=-1)
    reduce_axes = tuple(range(1, squared_distance.ndim))
    return np.sqrt(np.mean(squared_distance, axis=reduce_axes))


def _first_crossing(values: np.ndarray, threshold: float) -> int:
    idx = np.flatnonzero(np.asarray(values) > float(threshold))
    return int(idx[0]) if idx.size else -1


def _overlap_mismatch_metrics(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    sizes: np.ndarray,
    shapes: np.ndarray,
    layers: np.ndarray,
    present: np.ndarray,
) -> tuple[int, float]:
    pred_sig = overlap_signature(pred_positions, sizes, shapes, layers, present)
    gt_sig = overlap_signature(gt_positions, sizes, shapes, layers, present)
    mismatch = np.not_equal(pred_sig, gt_sig)
    count = int(mismatch.sum())
    rate = float(count / max(1, mismatch.size))
    return count, rate


def _metric_bundle(
    *,
    prefix: str,
    positions: np.ndarray,
    velocities: np.ndarray,
    frames: np.ndarray | None,
    gt_positions: np.ndarray,
    gt_velocities: np.ndarray,
    gt_frames: np.ndarray | None,
    sizes: np.ndarray,
    shapes: np.ndarray,
    layers: np.ndarray,
    present: np.ndarray,
) -> dict[str, object]:
    position_rmse_t = _per_timestep_rmse(positions, gt_positions)
    velocity_rmse_t = _per_timestep_rmse(velocities, gt_velocities)
    overlap_count, overlap_rate = _overlap_mismatch_metrics(
        positions,
        gt_positions,
        sizes,
        shapes,
        layers,
        present,
    )
    metrics = {
        f"{prefix}_position_mse": _vector_mse(positions, gt_positions),
        f"{prefix}_position_rmse_px": _vector_rmse(positions, gt_positions),
        f"{prefix}_velocity_mse": _vector_mse(velocities, gt_velocities),
        f"{prefix}_velocity_rmse_px": _vector_rmse(velocities, gt_velocities),
        f"{prefix}_position_rmse_initial_px": float(position_rmse_t[0]),
        f"{prefix}_position_rmse_final_px": float(position_rmse_t[-1]),
        f"{prefix}_velocity_rmse_initial_px": float(velocity_rmse_t[0]),
        f"{prefix}_velocity_rmse_final_px": float(velocity_rmse_t[-1]),
        f"{prefix}_time_to_position_rmse_gt_2px": _first_crossing(
            position_rmse_t,
            2.0,
        ),
        f"{prefix}_time_to_position_rmse_gt_5px": _first_crossing(
            position_rmse_t,
            5.0,
        ),
        f"{prefix}_time_to_position_rmse_gt_10px": _first_crossing(
            position_rmse_t,
            10.0,
        ),
        f"{prefix}_overlap_mismatch_count": overlap_count,
        f"{prefix}_overlap_mismatch_rate": overlap_rate,
    }
    if frames is not None and gt_frames is not None:
        metrics[f"{prefix}_frame_mse"] = _normalized_frame_mse(frames, gt_frames)
    else:
        metrics[f"{prefix}_frame_mse"] = math.nan
    return metrics


def _seed_for(base_seed: int, *parts: object) -> int:
    text = ":".join([str(base_seed), *[str(part) for part in parts]])
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _norm_matched_noise(delta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    delta = np.asarray(delta, dtype=np.float64)
    direction = rng.normal(size=delta.shape)
    delta_norm = np.linalg.norm(delta, axis=-1, keepdims=True)
    direction_norm = np.linalg.norm(direction, axis=-1, keepdims=True)
    direction_norm = np.where(direction_norm <= 0.0, 1.0, direction_norm)
    return direction / direction_norm * delta_norm


def _initial_state_for_mode(
    *,
    residuals: dict[str, np.ndarray],
    episode_row: int,
    anchor: int,
    mode: str,
    perturbation_source: str,
    rng: np.random.Generator,
    residual_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    q_gt = residuals["gt_q_px_xy"][episode_row, anchor].astype(np.float64)
    v_gt = residuals["gt_v_px_xy"][episode_row, anchor].astype(np.float64)
    if mode == "oracle_replay":
        return q_gt, v_gt
    if perturbation_source == "gt_residual":
        delta_q = (
            residuals["pred_q_px_xy"][episode_row, anchor].astype(np.float64) - q_gt
        )
        delta_v = (
            residuals["pred_v_px_xy"][episode_row, anchor].astype(np.float64) - v_gt
        )
    elif perturbation_source == "posterior_residual":
        missing = [
            key
            for key in ("posterior_q_px_xy", "posterior_v_px_xy")
            if key not in residuals
        ]
        if missing:
            raise KeyError(
                "posterior_residual requires residual bundles regenerated with "
                f"posterior arrays; missing {missing}"
            )
        q_post = residuals["posterior_q_px_xy"][episode_row, anchor].astype(np.float64)
        v_post = residuals["posterior_v_px_xy"][episode_row, anchor].astype(np.float64)
        delta_q = (
            residuals["pred_q_px_xy"][episode_row, anchor].astype(np.float64) - q_post
        )
        delta_v = (
            residuals["pred_v_px_xy"][episode_row, anchor].astype(np.float64) - v_post
        )
    else:
        raise ValueError(f"Unknown perturbation source: {perturbation_source}")
    residual_scale = float(residual_scale)
    if not np.isfinite(residual_scale) or residual_scale < 0.0:
        raise ValueError(
            "residual_scale must be finite and nonnegative; "
            f"got {residual_scale}"
        )
    delta_q = residual_scale * delta_q
    delta_v = residual_scale * delta_v
    if mode == "position_only":
        return q_gt + delta_q, v_gt
    if mode == "momentum_only":
        mass = residuals["gt_masses"][episode_row, anchor].astype(
            np.float64
        )[:, None]
        if np.any(mass <= 0.0):
            raise ValueError(
                "momentum_only requires strictly positive object masses"
            )
        momentum_gt = mass * v_gt
        delta_momentum = mass * delta_v
        return q_gt, (momentum_gt + delta_momentum) / mass
    if mode == "pre_anchor_momentum":
        if anchor <= 0:
            raise ValueError("pre_anchor_momentum requires anchor >= 1")
        q_previous = residuals["gt_q_px_xy"][episode_row, anchor - 1].astype(
            np.float64
        )
        v_previous = residuals["gt_v_px_xy"][episode_row, anchor - 1].astype(
            np.float64
        )
        mass = residuals["gt_masses"][episode_row, anchor - 1].astype(
            np.float64
        )[:, None]
        if np.any(mass <= 0.0):
            raise ValueError(
                "pre_anchor_momentum requires strictly positive object masses"
            )
        momentum_previous = mass * v_previous
        delta_momentum = mass * delta_v
        return q_previous, (momentum_previous + delta_momentum) / mass
    if mode == "position_velocity":
        return q_gt + delta_q, v_gt + delta_v
    if mode == "norm_matched_random":
        return (
            q_gt + _norm_matched_noise(delta_q, rng),
            v_gt + _norm_matched_noise(delta_v, rng),
        )
    raise ValueError(f"Unknown perturbation mode: {mode}")


def _simulation_window(
    *,
    mode: str,
    anchor: int,
    comparison_steps: int,
) -> tuple[int, int, int]:
    """Return simulator start, simulator states, and leading states to discard."""
    if mode == "pre_anchor_momentum":
        return anchor - 1, comparison_steps + 1, 1
    return anchor, comparison_steps, 0


def _ratio(numerator: float, denominator: float, eps: float = 1.0e-12) -> float:
    if not np.isfinite(numerator):
        return math.nan
    if not np.isfinite(denominator):
        return math.nan
    return float(numerator / max(float(denominator), eps))


def _assert_exact_oracle_rows(
    rows: list[dict[str, object]],
    *,
    cell: str,
    anchor: int,
    require_frames: bool,
) -> None:
    """Hard-gate perturbation runs on bit-exact simulator replay."""
    required_zero = [
        "sim_position_mse",
        "sim_velocity_mse",
        "sim_overlap_mismatch_count",
        "sim_overlap_mismatch_rate",
    ]
    if require_frames:
        required_zero.append("sim_frame_mse")
    failures = []
    for row in rows:
        nonzero = {
            key: row.get(key)
            for key in required_zero
            if not np.isfinite(float(row.get(key, math.nan)))
            or float(row[key]) != 0.0
        }
        if nonzero:
            failures.append(
                {
                    "episode_index": row.get("episode_index"),
                    "metrics": nonzero,
                }
            )
    if failures:
        raise RuntimeError(
            "Exact oracle replay gate failed for "
            f"cell={cell}, anchor={anchor}: {len(failures)}/{len(rows)} "
            f"episodes were nonzero; first failures={failures[:3]}"
        )


def _simulate_mode_anchor(
    *,
    simulator: BallsInteractionSimulator,
    residuals: dict[str, np.ndarray],
    cell: str,
    anchor: int,
    mode: str,
    episode_rows: np.ndarray,
    output_dir: Path,
    random_seed: int,
    perturbation_source: str,
    render_frames: bool,
    save_frames: bool,
    overwrite: bool,
    comparison_steps: int,
    strata_by_episode_row: dict[int, dict[str, object]],
    residual_scale: float = 1.0,
    scale_aware_layout: bool = False,
) -> list[dict[str, object]]:
    horizon = int(residuals["gt_q_px_xy"].shape[1])
    if anchor <= 0 or anchor >= horizon:
        raise ValueError(f"anchor must be in [1,{horizon - 1}], got {anchor}")
    num_steps = int(comparison_steps)
    if num_steps <= 0 or int(anchor) + num_steps > horizon:
        raise ValueError(
            f"comparison_steps={num_steps} does not fit anchor={anchor} "
            f"within horizon={horizon}"
        )
    mode_dir = (
        output_dir
        / f"model={cell}"
        / f"source={perturbation_source}"
        / f"anchor_{anchor:03d}"
        / mode
    )
    if scale_aware_layout:
        mode_dir = mode_dir / f"scale={_scale_token(residual_scale)}"
    states_path = mode_dir / "simulated_states.npz"
    frames_path = mode_dir / "simulated_frames.npz"
    if states_path.exists() and not overwrite:
        raise FileExistsError(f"{states_path} exists; use --overwrite to replace")
    if frames_path.exists() and save_frames and not overwrite:
        raise FileExistsError(f"{frames_path} exists; use --overwrite to replace")
    mode_dir.mkdir(parents=True, exist_ok=True)

    positions = []
    velocities = []
    frames = []
    initial_positions = []
    initial_velocities = []
    initial_masses = []
    initial_momenta = []
    rows = []
    episode_indices = residuals["episode_indices"]
    simulation_start, simulation_num_steps, leading_states_to_discard = (
        _simulation_window(
            mode=mode,
            anchor=anchor,
            comparison_steps=num_steps,
        )
    )

    for episode_row in episode_rows:
        episode_row = int(episode_row)
        episode_index = int(episode_indices[episode_row])
        rng = np.random.default_rng(
            _seed_for(random_seed, cell, episode_index, anchor, mode, perturbation_source)
        )
        q0, v0 = _initial_state_for_mode(
            residuals=residuals,
            episode_row=episode_row,
            anchor=anchor,
            mode=mode,
            perturbation_source=perturbation_source,
            rng=rng,
            residual_scale=residual_scale,
        )
        sl = slice(anchor, anchor + num_steps)
        simulation_sl = slice(
            simulation_start,
            simulation_start + simulation_num_steps,
        )
        sim = simulator.simulate_from_state(
            q0,
            v0,
            residuals["gt_sizes"][episode_row, simulation_sl],
            residuals["gt_masses"][episode_row, simulation_sl],
            residuals["gt_colors"][episode_row, simulation_sl],
            residuals["gt_shapes"][episode_row, simulation_sl],
            num_steps=simulation_num_steps,
            layers=residuals["gt_layers"][episode_row, simulation_sl],
            present=residuals["gt_present"][episode_row, simulation_sl],
            render=render_frames,
        )

        sim_positions = sim["positions"][leading_states_to_discard:].astype(
            np.float64,
            copy=False,
        )
        sim_velocities = sim["velocities"][leading_states_to_discard:].astype(
            np.float64,
            copy=False,
        )
        sim_frames = sim.get("frames")
        if sim_frames is not None:
            sim_frames = sim_frames[leading_states_to_discard:]
        gt_positions = residuals["gt_q_px_xy"][episode_row, sl]
        gt_velocities = residuals["gt_v_px_xy"][episode_row, sl]
        gt_frames = residuals["gt_frames_hwc_uint8"][episode_row, sl]
        learned_positions = residuals["pred_q_px_xy"][episode_row, sl]
        learned_velocities = residuals["pred_v_px_xy"][episode_row, sl]
        learned_frames = residuals["pred_frames_hwc_uint8"][episode_row, sl]
        sizes = residuals["gt_sizes"][episode_row, sl]
        shapes = residuals["gt_shapes"][episode_row, sl]
        layers = residuals["gt_layers"][episode_row, sl]
        present = residuals["gt_present"][episode_row, sl]

        row = {
            "cell": cell,
            "perturbation_source": perturbation_source,
            "anchor": int(anchor),
            "mode": mode,
            "residual_scale": float(residual_scale),
            "error_reduction_factor": (
                math.inf
                if float(residual_scale) == 0.0
                else 1.0 / float(residual_scale)
            ),
            "episode_row": episode_row,
            "episode_index": episode_index,
            "num_steps": int(num_steps),
            "injection_state_index": int(simulation_start),
            "evaluation_start_index": int(anchor),
        }
        if episode_row not in strata_by_episode_row:
            raise KeyError(
                f"Missing state stratum for episode_row={episode_row}, "
                f"anchor={anchor}"
            )
        stratum = strata_by_episode_row[episode_row]
        row.update(
            {
                key: value
                for key, value in stratum.items()
                if key not in {"cell", "episode_row", "episode_index", "anchor"}
            }
        )
        row.update(
            _metric_bundle(
                prefix="learned",
                positions=learned_positions,
                velocities=learned_velocities,
                frames=learned_frames,
                gt_positions=gt_positions,
                gt_velocities=gt_velocities,
                gt_frames=gt_frames,
                sizes=sizes,
                shapes=shapes,
                layers=layers,
                present=present,
            )
        )
        row.update(
            _metric_bundle(
                prefix="sim",
                positions=sim_positions,
                velocities=sim_velocities,
                frames=sim_frames,
                gt_positions=gt_positions,
                gt_velocities=gt_velocities,
                gt_frames=gt_frames if sim_frames is not None else None,
                sizes=sizes,
                shapes=shapes,
                layers=layers,
                present=present,
            )
        )
        if mode == "oracle_replay":
            row["avoidable_position_error_ratio"] = math.nan
            row["avoidable_velocity_error_ratio"] = math.nan
            row["avoidable_frame_error_ratio"] = math.nan
        else:
            row["avoidable_position_error_ratio"] = _ratio(
                row["learned_position_mse"],
                row["sim_position_mse"],
            )
            row["avoidable_velocity_error_ratio"] = _ratio(
                row["learned_velocity_mse"],
                row["sim_velocity_mse"],
            )
            row["avoidable_frame_error_ratio"] = _ratio(
                row["learned_frame_mse"],
                row["sim_frame_mse"],
            )
        rows.append(row)

        positions.append(sim_positions)
        velocities.append(sim_velocities)
        initial_positions.append(q0.astype(np.float64, copy=False))
        initial_velocities.append(v0.astype(np.float64, copy=False))
        mass0 = residuals["gt_masses"][episode_row, simulation_start].astype(
            np.float64,
            copy=False,
        )
        initial_masses.append(mass0)
        initial_momenta.append(mass0[:, None] * v0)
        if save_frames and sim_frames is not None:
            frames.append(sim_frames.astype(np.uint8, copy=False))

    np.savez_compressed(
        states_path,
        cell=np.asarray(cell),
        perturbation_source=np.asarray(perturbation_source),
        mode=np.asarray(mode),
        residual_scale=np.asarray(residual_scale, dtype=np.float64),
        anchor=np.asarray(anchor, dtype=np.int64),
        injection_state_index=np.asarray(simulation_start, dtype=np.int64),
        evaluation_start_index=np.asarray(anchor, dtype=np.int64),
        episode_rows=episode_rows.astype(np.int64, copy=False),
        episode_indices=episode_indices[episode_rows].astype(np.int64, copy=False),
        initial_positions=np.stack(initial_positions, axis=0),
        initial_velocities=np.stack(initial_velocities, axis=0),
        initial_masses=np.stack(initial_masses, axis=0),
        initial_momenta=np.stack(initial_momenta, axis=0),
        positions=np.stack(positions, axis=0),
        velocities=np.stack(velocities, axis=0),
    )
    if save_frames and frames:
        np.savez_compressed(
            frames_path,
            cell=np.asarray(cell),
            perturbation_source=np.asarray(perturbation_source),
            mode=np.asarray(mode),
            residual_scale=np.asarray(residual_scale, dtype=np.float64),
            anchor=np.asarray(anchor, dtype=np.int64),
            injection_state_index=np.asarray(simulation_start, dtype=np.int64),
            evaluation_start_index=np.asarray(anchor, dtype=np.int64),
            episode_rows=episode_rows.astype(np.int64, copy=False),
            episode_indices=episode_indices[episode_rows].astype(np.int64, copy=False),
            frames=np.stack(frames, axis=0),
        )
    _write_csv(mode_dir / "metrics.csv", rows)
    return rows


def _run_cell(
    *,
    args: argparse.Namespace,
    cell: str,
    anchors: list[int],
    modes: list[str],
    residual_scales: list[float],
    simulator: BallsInteractionSimulator,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    residual_path = args.inputs_dir / f"{cell}_residuals.npz"
    residuals = _load_npz(residual_path)
    horizon = int(residuals["gt_q_px_xy"].shape[1])
    max_common_steps = horizon - max(anchors)
    comparison_steps = (
        max_common_steps
        if args.comparison_steps is None
        else int(args.comparison_steps)
    )
    if comparison_steps <= 0 or comparison_steps > max_common_steps:
        raise ValueError(
            f"comparison_steps must be in [1,{max_common_steps}] for "
            f"horizon={horizon}, anchors={anchors}; got {comparison_steps}"
        )
    episode_rows = _select_episode_rows(
        residuals,
        episodes=args.episodes,
        exclude_episode_ids=args.exclude_episode_ids,
        max_episodes=args.max_episodes,
    )
    cell_rows = []
    cell_strata = []
    for anchor in anchors:
        anchor_strata = _classify_anchor_states(
            simulator=simulator,
            residuals=residuals,
            cell=cell,
            anchor=int(anchor),
            episode_rows=episode_rows,
            fd_endpoint_tolerance=float(args.fd_endpoint_tolerance),
        )
        strata_by_episode_row = {
            int(row["episode_row"]): row for row in anchor_strata
        }
        cell_strata.extend(anchor_strata)
        anchor_rows = []
        scale_aware_layout = (
            len(residual_scales) != 1
            or float(residual_scales[0]) != 1.0
        )
        num_variants = 1 + sum(
            len(residual_scales) for mode in modes if mode != "oracle_replay"
        )
        print(
            f"cell={cell} anchor={anchor:03d}: "
            f"{len(episode_rows)} episodes x {num_variants} variants; "
            f"free_flight="
            f"{sum(row['state_stratum'] == 'free_flight' for row in anchor_strata)}, "
            f"collision_conditioned="
            f"{sum(row['state_stratum'] == 'collision_conditioned' for row in anchor_strata)}",
            flush=True,
        )
        for mode in modes:
            mode_scales = [0.0] if mode == "oracle_replay" else residual_scales
            for residual_scale in mode_scales:
                mode_rows = _simulate_mode_anchor(
                    simulator=simulator,
                    residuals=residuals,
                    cell=cell,
                    anchor=int(anchor),
                    mode=mode,
                    episode_rows=episode_rows,
                    output_dir=args.output_dir,
                    random_seed=int(args.random_seed),
                    perturbation_source=str(args.perturbation_source),
                    render_frames=not bool(args.no_render_frames),
                    save_frames=not bool(args.no_save_frames)
                    and not bool(args.no_render_frames),
                    overwrite=bool(args.overwrite),
                    comparison_steps=comparison_steps,
                    strata_by_episode_row=strata_by_episode_row,
                    residual_scale=float(residual_scale),
                    scale_aware_layout=scale_aware_layout,
                )
                if mode == "oracle_replay" or float(residual_scale) == 0.0:
                    _assert_exact_oracle_rows(
                        mode_rows,
                        cell=cell,
                        anchor=int(anchor),
                        require_frames=not bool(args.no_render_frames),
                    )
                    print(
                        "  exact zero-residual replay gate: passed",
                        flush=True,
                    )
                anchor_rows.extend(mode_rows)
                print(
                    f"  mode={mode}, scale={residual_scale:g}: "
                    f"wrote {len(mode_rows)} episode rows",
                    flush=True,
                )
        anchor_dir = (
            args.output_dir
            / f"model={cell}"
            / f"source={args.perturbation_source}"
            / f"anchor_{anchor:03d}"
        )
        _write_csv(anchor_dir / "metrics.csv", anchor_rows)
        cell_rows.extend(anchor_rows)
    cell_dir = args.output_dir / f"model={cell}" / f"source={args.perturbation_source}"
    _write_csv(cell_dir / "metrics.csv", cell_rows)
    _write_csv(cell_dir / "anchor_state_strata.csv", cell_strata)
    return cell_rows, cell_strata


def main() -> None:
    args = parse_args()
    args.inputs_dir = args.inputs_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    anchors = _parse_int_list(args.anchors)
    residual_scales = _parse_float_list(args.residual_scales)
    modes = list(args.modes)
    unknown_modes = sorted(set(modes) - set(SUPPORTED_MODES))
    if unknown_modes:
        raise ValueError(f"Unknown modes: {unknown_modes}")
    if "oracle_replay" not in modes:
        raise ValueError(
            "oracle_replay must be included in --modes so exact replay can be "
            "validated before interpreting perturbation results"
        )
    modes = ["oracle_replay", *[mode for mode in modes if mode != "oracle_replay"]]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "inputs_dir": str(args.inputs_dir),
        "output_dir": str(args.output_dir),
        "cells": list(args.cells),
        "anchors": anchors,
        "modes": modes,
        "mode_semantics": {
            "pre_anchor_momentum": (
                "Compute delta_v at anchor h, inject the corresponding momentum "
                "at h-1, simulate h-1 onward, and evaluate only states h onward."
            ),
        },
        "residual_scales": residual_scales,
        "scale_aware_layout": (
            len(residual_scales) != 1
            or float(residual_scales[0]) != 1.0
        ),
        "comparison_steps": args.comparison_steps,
        "comparison_steps_policy": (
            "explicit" if args.comparison_steps is not None else "largest_common_window"
        ),
        "num_transitions_per_anchor": (
            int(args.comparison_steps) - 1
            if args.comparison_steps is not None
            else None
        ),
        "vector_mse_definition": "mean squared Euclidean L2 distance",
        "exact_oracle_replay_required": True,
        "perturbation_source": str(args.perturbation_source),
        "episodes": args.episodes,
        "excluded_episode_ids": (
            _parse_int_list(args.exclude_episode_ids) or []
        ),
        "max_episodes": args.max_episodes,
        "random_seed": int(args.random_seed),
        "fd_endpoint_tolerance_px_per_frame": float(
            args.fd_endpoint_tolerance
        ),
        "state_strata": [
            "all",
            "free_flight",
            "collision_conditioned",
        ],
        "state_stratum_source": "exact_simulator_incoming_transition_events",
        "gswm_root": str(args.gswm_root),
        "render_frames": not bool(args.no_render_frames),
        "save_frames": not bool(args.no_save_frames)
        and not bool(args.no_render_frames),
    }
    _write_json(args.output_dir / "perturbation_amplification_run_metadata.json", metadata)

    simulator = BallsInteractionSimulator(
        shape_dir=args.gswm_root / "scripts" / "dataset_balls" / "shapes",
    )
    all_rows = []
    all_strata = []
    for cell in args.cells:
        rows, strata = _run_cell(
            args=args,
            cell=cell,
            anchors=anchors,
            modes=modes,
            residual_scales=residual_scales,
            simulator=simulator,
        )
        all_rows.extend(rows)
        all_strata.extend(strata)
    _write_csv(args.output_dir / "anchor_state_strata.csv", all_strata)
    _write_csv(args.output_dir / "perturbation_amplification_metrics_raw.csv", all_rows)
    print(f"Wrote {args.output_dir / 'anchor_state_strata.csv'}")
    print(f"Wrote {args.output_dir / 'perturbation_amplification_metrics_raw.csv'}")


if __name__ == "__main__":
    main()
