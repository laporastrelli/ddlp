#!/usr/bin/env python3
"""Evaluate matrix cells on full prior-rollout video prediction.

This script separates:

1. supervised frame-space metrics,
2. supervised object-state metrics using a fixed active-slot rule, and
3. unsupervised physics-plausibility metrics computed only from generated
   latent trajectories.

By default, active slots are chosen without GT from the conditioning window
using alpha-mass plus spatial diversity/NMS. Models with a one-to-one
particle/object formulation can instead use direct all-slot evaluation.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path("/data2/users/lr4617/ddlp_minimal_equivariant"),
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls"
        ),
    )
    parser.add_argument("--cells", nargs="+", default=["A", "B"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", default="stage1")
    parser.add_argument(
        "--checkpoint",
        default="last",
        help="'last', 'best_lpips', 'best', or a direct checkpoint filename/path.",
    )
    parser.add_argument(
        "--expected-loaded-checkpoint-epoch",
        type=int,
        default=None,
        help="Fail unless the loaded checkpoint's epoch field has this value.",
    )
    parser.add_argument(
        "--checkpoint-reference-epoch",
        type=int,
        default=None,
        help=(
            "Scientific reference epoch recorded in metadata. This may differ "
            "from the loaded epoch for a frozen Stage-2 entry checkpoint."
        ),
    )
    parser.add_argument(
        "--checkpoint-provenance",
        default=None,
        help="Optional provenance note recorded verbatim in evaluation metadata.",
    )
    parser.add_argument("--split", default="valid", choices=["valid", "val", "test", "train"])
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "Evaluation-only dataset root. This overrides hparams['root'] for "
            "split loading without changing the checkpoint/model configuration."
        ),
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=None,
        help="Optional generation manifest recorded in evaluation metadata.",
    )
    parser.add_argument(
        "--expected-episodes",
        type=int,
        default=None,
        help="Fail unless the selected HDF5 split has this many episodes.",
    )
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument(
        "--unsupervised-only",
        action="store_true",
        help=(
            "Allow horizons longer than the dataset clip and compute only "
            "target-free rollout metrics. Future input frames are padded after "
            "the real conditioning clip and are not used as targets."
        ),
    )
    parser.add_argument(
        "--compute-unsupervised-frame-metrics",
        action="store_true",
        help=(
            "Compute target-free rendered-frame degradation metrics alongside "
            "supervised frame/state metrics. This does not permit horizons "
            "longer than the available ground-truth clip."
        ),
    )
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument(
        "--episode-ids-file",
        type=Path,
        default=None,
        help=(
            "Optional JSON/text cohort of dataset episode IDs. JSON may "
            "contain episode_ids, retained_episode_ids, or removed_episode_ids "
            "plus total_samples, as in an OOB-filter manifest."
        ),
    )
    parser.add_argument("--n-active", type=int, default=3)
    parser.add_argument(
        "--slot-selection-mode",
        choices=["nms", "direct"],
        default="nms",
        help=(
            "nms: choose active slots from conditioning alpha mass and spatial "
            "diversity. direct: use all encoder slots in index order; requires "
            "n_kp_enc == n_active."
        ),
    )
    parser.add_argument("--slot-nms-distance-px", type=float, default=8.0)
    parser.add_argument("--radius-px", type=float, default=4.0)
    parser.add_argument("--contact-margin-px", type=float, default=1.0)
    parser.add_argument("--metric-batch-size", type=int, default=32)
    parser.add_argument("--skip-perceptual", action="store_true")
    parser.add_argument(
        "--stream-supervised-frame-metrics",
        action="store_true",
        help=(
            "Compute supervised frame metrics batch-by-batch and retain only "
            "compact [episode,timestep] metric arrays instead of decoded videos."
        ),
    )
    parser.add_argument(
        "--save-supervised-episode-metrics",
        action="store_true",
        help=(
            "Save compact per-episode frame and state metric traces for cohort "
            "and collision-aligned analysis."
        ),
    )
    parser.add_argument(
        "--no-rendered-frame-metrics",
        action="store_true",
        help=(
            "In --unsupervised-only mode, skip decoding/diagnosing generated "
            "frames and compute latent-trajectory physics only."
        ),
    )
    parser.add_argument("--frame-unsup-bg-threshold", type=float, default=0.12)
    parser.add_argument(
        "--frame-unsup-background-mode",
        choices=["border_median", "conditioning_median"],
        default="border_median",
        help=(
            "Background reference for target-free rendered-frame diagnostics. "
            "conditioning_median is appropriate when a dark arena border makes "
            "the border median unlike the interior background."
        ),
    )
    parser.add_argument("--frame-unsup-min-component-area", type=float, default=12.0)
    parser.add_argument(
        "--frame-unsup-expected-components",
        type=int,
        default=None,
        help=(
            "Expected number of visible rendered components. Defaults to "
            "--n-active; set this separately when static obstacles are visible "
            "but are not dynamic latent targets."
        ),
    )
    parser.add_argument(
        "--frame-unsup-no-components",
        action="store_true",
        help="Skip connected-component visual diagnostics for faster long runs.",
    )
    parser.add_argument(
        "--save-lite-arrays",
        action="store_true",
        help=(
            "Save compact generated latent positions and slot selections. "
            "This is intended for long-horizon runs where full frames are too large."
        ),
    )
    parser.add_argument(
        "--save-episode-diagnostics",
        action="store_true",
        help=(
            "Write per-episode target-free physics and visual diagnostics for "
            "diagnostic sample selection."
        ),
    )
    parser.add_argument(
        "--save-perturbation-inputs",
        action="store_true",
        help=(
            "Save residual-ready rollout tensors for the empirical "
            "perturbation-amplification baseline."
        ),
    )
    parser.add_argument(
        "--perturbation-input-dir",
        type=Path,
        default=None,
        help=(
            "Directory for *_residuals.npz files. Defaults to "
            "<output-dir>/perturbation_baseline_inputs."
        ),
    )
    parser.add_argument("--no-save-arrays", action="store_true")
    parser.add_argument(
        "--merge-root-summary",
        action="store_true",
        help=(
            "Merge evaluated cells into an existing all_rollout_eval_summaries.json "
            "instead of replacing that root-level index."
        ),
    )
    parser.add_argument(
        "--skip-root-summary",
        action="store_true",
        help=(
            "Do not write all_rollout_eval_summaries.json. Useful when separate "
            "cell processes share one output directory concurrently."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls/rollout_eval"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _load_episode_ids(path, total_episodes):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Episode-ID file not found: {path}")
    if path.suffix.lower() == ".json":
        with path.open() as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            values = payload
        elif isinstance(payload, dict):
            values = payload.get("episode_ids")
            if values is None:
                values = payload.get("retained_episode_ids")
            if values is None and "removed_episode_ids" in payload:
                manifest_total = int(
                    payload.get("total_samples", total_episodes)
                )
                if manifest_total != int(total_episodes):
                    raise ValueError(
                        "Episode manifest total does not match the dataset: "
                        f"{manifest_total} != {total_episodes}"
                    )
                removed = {
                    int(value) for value in payload["removed_episode_ids"]
                }
                values = [
                    index
                    for index in range(manifest_total)
                    if index not in removed
                ]
            if values is None:
                raise ValueError(
                    "Episode JSON must contain episode_ids, "
                    "retained_episode_ids, or removed_episode_ids"
                )
        else:
            raise ValueError(
                f"Unsupported episode-ID JSON payload in {path}"
            )
    else:
        values = [
            token
            for token in re.split(r"[\s,]+", path.read_text().strip())
            if token
        ]
    episode_ids = np.asarray([int(value) for value in values], dtype=np.int64)
    if episode_ids.ndim != 1 or episode_ids.size == 0:
        raise ValueError("Episode-ID cohort must be a non-empty 1D list")
    if np.unique(episode_ids).size != episode_ids.size:
        raise ValueError("Episode-ID cohort contains duplicates")
    bad = episode_ids[
        (episode_ids < 0) | (episode_ids >= int(total_episodes))
    ]
    if bad.size:
        raise ValueError(
            f"Episode-ID cohort contains out-of-range IDs: {bad.tolist()}"
        )
    return episode_ids


def _batch_episode_ids(selected_episode_ids, offset, batch_size):
    batch_ids = selected_episode_ids[offset : offset + batch_size]
    if batch_ids.size != batch_size:
        raise RuntimeError(
            "Episode-ID cohort became misaligned with the evaluation loader: "
            f"offset={offset}, batch_size={batch_size}, "
            f"available={batch_ids.size}"
        )
    return batch_ids


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_config(run_dir):
    path = run_dir / "hparams.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing hparams.json: {path}")
    with path.open() as handle:
        return json.load(handle)


def _resolve_checkpoint(run_dir, checkpoint):
    checkpoint = str(checkpoint)
    saves = run_dir / "saves"
    aliases = {
        "last": [
            "stage1_native_last.pth",
            "stage1_sparse_ms_last.pth",
            "stage2_rollout_last.pth",
        ],
        "best": [
            "stage1_native_best.pth",
            "stage1_sparse_ms_best.pth",
            "stage2_rollout_best.pth",
        ],
        "best_lpips": [
            "stage1_native_best_lpips.pth",
            "stage1_sparse_ms_best_lpips.pth",
        ],
        "stage2_last": ["stage2_rollout_last.pth"],
        "stage2_best": ["stage2_rollout_best.pth"],
    }
    if checkpoint in aliases:
        candidates = [saves / name for name in aliases[checkpoint]]
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    else:
        candidate = Path(checkpoint)
        path = candidate if candidate.is_absolute() else saves / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _validation_horizon(
    config,
    split,
    requested_horizon,
    *,
    allow_long=False,
    dataset_root=None,
):
    split_name = "val" if split == "valid" else split
    root = Path(config["root"]) if dataset_root is None else Path(dataset_root)
    split_path = root.expanduser().resolve() / f"{split_name}.hdf5"
    if not split_path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {split_path}")
    with h5py.File(str(split_path), "r") as handle:
        available = int(handle["imgs"].shape[1])
        episodes = int(handle["imgs"].shape[0])
    horizon = available if requested_horizon is None else int(requested_horizon)
    if horizon <= 0:
        raise ValueError(f"Invalid horizon {horizon}; available={available}")
    if horizon > available and not allow_long:
        raise ValueError(
            f"Invalid horizon {horizon}; available={available}. Use "
            "--unsupervised-only for target-free extrapolation beyond the dataset clip."
        )
    return horizon, available, episodes, split_path


def _pad_video_to_horizon(video, horizon):
    if int(video.shape[1]) >= int(horizon):
        return video[:, : int(horizon)]
    pad = int(horizon) - int(video.shape[1])
    last = video[:, -1:].expand(-1, pad, -1, -1, -1)
    return torch.cat([video, last], dim=1)


def _nonfinite_summary(active_q):
    finite = np.isfinite(active_q).all(axis=-1)
    timestep_ok = finite.all(axis=-1)
    episode_ok = timestep_ok.all(axis=-1)
    return {
        "finite_position_rate": float(finite.mean()),
        "nonfinite_position_rate": float((~finite).mean()),
        "nonfinite_timestep_rate": float((~timestep_ok).mean()),
        "nonfinite_episode_rate": float((~episode_ok).mean()),
    }


def _safe_device(requested):
    requested = str(requested)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA requested ({requested}) but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _checkpoint_epoch(checkpoint):
    if isinstance(checkpoint, dict):
        return checkpoint.get("epoch")
    return None


def _min_pairwise_distance(points):
    points = np.asarray(points, dtype=np.float32)
    if points.shape[0] < 2:
        return np.inf
    diffs = points[:, None, :] - points[None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    dist += np.eye(points.shape[0], dtype=np.float32) * 1.0e9
    return float(dist.min())


def _direct_slot_selection(alpha_mass, positions_px, *, n_active):
    alpha_mass = np.asarray(alpha_mass, dtype=np.float32)
    positions_px = np.asarray(positions_px, dtype=np.float32)
    if alpha_mass.ndim != 3:
        raise ValueError(f"alpha_mass must have shape [E,T,K], got {alpha_mass.shape}")
    if positions_px.shape[:3] != alpha_mass.shape or positions_px.shape[-1] != 2:
        raise ValueError(
            "positions_px must have shape [E,T,K,2] matching alpha_mass; "
            f"got alpha={alpha_mass.shape}, positions={positions_px.shape}"
        )
    num_slots = int(alpha_mass.shape[2])
    if int(n_active) != num_slots:
        raise ValueError(
            "direct slot evaluation expects n_active == n_kp_enc so every "
            f"predicted particle is evaluated once; got n_active={n_active}, "
            f"n_kp_enc={num_slots}"
        )
    active = np.tile(np.arange(num_slots, dtype=np.int64)[None], (alpha_mass.shape[0], 1))
    reference_positions = positions_px.mean(axis=1)
    min_dist = np.asarray(
        [_min_pairwise_distance(reference_positions[e, active[e]]) for e in range(active.shape[0])],
        dtype=np.float32,
    )
    return {
        "active_slot_ids": active,
        "scores": alpha_mass.mean(axis=1),
        "reference_positions_px": reference_positions,
        "min_selected_distance_px": min_dist,
    }


def _as_hwc_uint8(frames_chw):
    """Convert normalized [E,T,C,H,W] frames to [E,T,H,W,C] uint8."""
    frames = np.asarray(frames_chw, dtype=np.float32)
    if frames.ndim != 5:
        raise ValueError(f"frames must have shape [E,T,C,H,W], got {frames.shape}")
    frames = np.transpose(frames, (0, 1, 3, 4, 2))
    return np.clip(np.rint(frames * 255.0), 0, 255).astype(np.uint8)


def _backward_difference_velocity(positions_px):
    """Estimate per-frame velocity from predicted positions in px/frame."""
    pos = np.asarray(positions_px, dtype=np.float32)
    if pos.ndim != 4 or pos.shape[-1] != 2:
        raise ValueError(f"positions must have shape [E,T,N,2], got {pos.shape}")
    velocity = np.zeros_like(pos, dtype=np.float32)
    if pos.shape[1] > 1:
        velocity[:, 0] = pos[:, 1] - pos[:, 0]
        velocity[:, 1:] = pos[:, 1:] - pos[:, :-1]
    return velocity


def _assignment_from_conditioning_window(pred_active_px, gt_positions_px, cond_steps):
    """Assign selected predicted slots to GT object order using burn-in frames.

    The returned array has shape [E,N], where assignment[e, j] is the active
    predicted slot-column assigned to GT object j for episode e.
    """
    pred = np.asarray(pred_active_px, dtype=np.float32)
    gt = np.asarray(gt_positions_px, dtype=np.float32)
    if pred.shape != gt.shape:
        raise ValueError(f"pred and gt must match, got {pred.shape}, {gt.shape}")
    if pred.ndim != 4 or pred.shape[-1] != 2:
        raise ValueError(f"expected [E,T,N,2], got {pred.shape}")
    window = max(1, min(int(cond_steps), pred.shape[1]))
    num_objects = int(pred.shape[2])
    perms = np.asarray(
        list(itertools.permutations(range(num_objects))),
        dtype=np.int64,
    )
    pred_perm = pred[:, :window, perms, :]
    dist = np.linalg.norm(
        pred_perm - gt[:, :window, None, :, :],
        axis=-1,
    )
    cost = dist.mean(axis=(1, 3))
    best = cost.argmin(axis=1)
    assignment = perms[best]
    best_errors = dist[np.arange(dist.shape[0]), :, best, :]
    return assignment, best_errors


def _apply_slot_assignment(values, assignment):
    values = np.asarray(values)
    assignment = np.asarray(assignment, dtype=np.int64)
    if values.ndim < 3:
        raise ValueError(f"values must have shape [E,T,N,...], got {values.shape}")
    if assignment.shape != (values.shape[0], values.shape[2]):
        raise ValueError(
            f"assignment must have shape [E,N], got {assignment.shape} "
            f"for values {values.shape}"
        )
    out = np.empty_like(values)
    for episode in range(values.shape[0]):
        out[episode] = values[episode][:, assignment[episode]]
    return out


def _read_hdf5_rollout_fields(split_path, episode_indices, *, horizon, n_active):
    required = [
        "imgs",
        "positions",
        "velocities",
        "sizes",
        "masses",
        "colors",
        "shapes",
        "layers",
        "present",
        "ids",
        "in_camera",
    ]
    episode_indices = np.asarray(episode_indices, dtype=np.int64)
    out = {}
    with h5py.File(str(split_path), "r") as handle:
        missing = [key for key in required if key not in handle]
        if missing:
            raise KeyError(f"Missing required HDF5 fields in {split_path}: {missing}")
        num_episodes = int(handle["imgs"].shape[0])
        available_horizon = int(handle["imgs"].shape[1])
        if episode_indices.size == 0:
            raise ValueError("No episode indices available for perturbation export")
        bad = episode_indices[
            (episode_indices < 0) | (episode_indices >= num_episodes)
        ]
        if bad.size:
            raise ValueError(
                f"Episode indices out of range for {split_path}: {bad.tolist()}"
            )
        if int(horizon) > available_horizon:
            raise ValueError(
                "Perturbation inputs require GT frames/states for the whole "
                f"horizon; got horizon={horizon}, available={available_horizon}"
            )

        def read_field(key, *, objects=True):
            values = []
            for episode in episode_indices:
                arr = handle[key][int(episode), : int(horizon)]
                if objects:
                    arr = arr[:, : int(n_active)]
                values.append(np.asarray(arr))
            return np.stack(values, axis=0)

        out["gt_frames_hwc_uint8"] = read_field("imgs", objects=False).astype(
            np.uint8,
            copy=False,
        )
        for key in required[1:]:
            # Preserve the source HDF5 dtype. BALLS_INTERACTION positions and
            # velocities are float64, and even float32 rounding can alter a
            # later collision decision during exact simulator replay.
            out[f"gt_{key}"] = read_field(key, objects=True)
    return out


def _save_perturbation_baseline_inputs(export_dir, arrays, metadata, args):
    if bool(metadata.get("unsupervised_only", False)):
        raise ValueError(
            "--save-perturbation-inputs requires supervised evaluation with "
            "ground-truth frames and states."
        )
    if str(metadata.get("split", "")).lower() == "train":
        raise ValueError(
            "--save-perturbation-inputs is only supported for direct HDF5 "
            "episode splits (valid/val/test), not train windows."
        )
    required_arrays = [
        "pred_frames",
        "gt_frames",
        "pred_q_all_px_xy",
        "posterior_q_all_px_xy",
        "gt_pos_px_xy",
        "active_slot_ids",
        "episode_indices",
    ]
    missing_arrays = [key for key in required_arrays if key not in arrays]
    if missing_arrays:
        raise KeyError(f"Missing arrays for perturbation export: {missing_arrays}")

    from eval.metrics.slot_selection import gather_active_slots

    cell = str(metadata["cell"])
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    active_q = gather_active_slots(
        arrays["pred_q_all_px_xy"],
        arrays["active_slot_ids"],
    ).astype(np.float32, copy=False)
    episode_indices = np.asarray(arrays["episode_indices"], dtype=np.int64)
    hdf5_fields = _read_hdf5_rollout_fields(
        metadata["split_path"],
        episode_indices,
        horizon=int(metadata["horizon"]),
        n_active=int(metadata["n_active"]),
    )
    gt_q = hdf5_fields["gt_positions"]
    gt_v = hdf5_fields["gt_velocities"]

    slot_mode = metadata.get("slot_selection", {}).get("mode", "nms")
    # Direct selection means that all exact-count slots are retained. It does
    # not imply that latent slot indices equal the arbitrary HDF5 object order.
    # Establish one permutation during conditioning and keep it fixed for both
    # prior and posterior trajectories.
    assignment, assignment_errors = _assignment_from_conditioning_window(
        active_q,
        gt_q,
        metadata["cond_steps"],
    )
    assignment_strategy = f"conditioning_window_permutation_{slot_mode}_slots"

    pred_q = _apply_slot_assignment(active_q, assignment).astype(
        np.float32,
        copy=False,
    )
    pred_v = _backward_difference_velocity(pred_q)
    posterior_active_q = gather_active_slots(
        arrays["posterior_q_all_px_xy"],
        arrays["active_slot_ids"],
    ).astype(np.float32, copy=False)
    posterior_q = _apply_slot_assignment(posterior_active_q, assignment).astype(
        np.float32,
        copy=False,
    )
    posterior_v = _backward_difference_velocity(posterior_q)
    active_slot_ids = np.asarray(arrays["active_slot_ids"], dtype=np.int64)
    active_slot_ids_ordered = np.take_along_axis(
        active_slot_ids,
        assignment,
        axis=1,
    )

    payload = {
        "episode_indices": episode_indices,
        "pred_q_px_xy": pred_q,
        "posterior_q_px_xy": posterior_q,
        "gt_q_px_xy": gt_q,
        "pred_v_px_xy": pred_v,
        "posterior_v_px_xy": posterior_v,
        "gt_v_px_xy": gt_v,
        "delta_q_px_xy": pred_q - gt_q,
        "delta_v_px_xy": pred_v - gt_v,
        "delta_q_prior_minus_posterior_px_xy": pred_q - posterior_q,
        "delta_v_prior_minus_posterior_px_xy": pred_v - posterior_v,
        "pred_q_active_px_xy": active_q,
        "posterior_q_active_px_xy": posterior_active_q,
        "pred_q_all_px_xy": arrays["pred_q_all_px_xy"].astype(np.float32, copy=False),
        "posterior_q_all_px_xy": arrays["posterior_q_all_px_xy"].astype(np.float32, copy=False),
        "active_slot_ids": active_slot_ids,
        "object_assignment_active_col_by_gt": assignment,
        "active_slot_ids_ordered_by_gt_object": active_slot_ids_ordered,
        "assignment_error_px": assignment_errors.astype(np.float32, copy=False),
        "pred_frames_hwc_uint8": _as_hwc_uint8(arrays["pred_frames"]),
        "gt_frames_hwc_uint8": hdf5_fields.pop("gt_frames_hwc_uint8"),
        "gt_frames_from_loader_hwc_uint8": _as_hwc_uint8(arrays["gt_frames"]),
    }
    payload.update(hdf5_fields)

    out_path = export_dir / f"{cell}_residuals.npz"
    np.savez_compressed(out_path, **payload)

    export_metadata = {
        "cell": cell,
        "npz_path": str(out_path),
        "run_dir": metadata["run_dir"],
        "checkpoint": metadata["checkpoint"],
        "checkpoint_epoch": metadata["checkpoint_epoch"],
        "checkpoint_reference_epoch": metadata.get(
            "checkpoint_reference_epoch"
        ),
        "checkpoint_provenance": metadata.get("checkpoint_provenance"),
        "split": metadata["split"],
        "split_path": metadata["split_path"],
        "training_dataset_root": metadata.get("training_dataset_root"),
        "evaluation_dataset_root": metadata.get("evaluation_dataset_root"),
        "dataset_manifest": metadata.get("dataset_manifest"),
        "horizon": int(metadata["horizon"]),
        "cond_steps": int(metadata["cond_steps"]),
        "n_active": int(metadata["n_active"]),
        "slot_selection_mode": slot_mode,
        "assignment_strategy": assignment_strategy,
        "assignment_reference_window": int(metadata["cond_steps"]),
        "simulator_state_dtype": str(gt_q.dtype),
        "pred_velocity_estimator": "backward_finite_difference_px_per_frame",
        "posterior_position_estimator": "deterministic_full_video_mu_q",
        "posterior_velocity_estimator": "backward_finite_difference_px_per_frame",
        "array_shapes": {
            key: list(value.shape)
            for key, value in payload.items()
            if isinstance(value, np.ndarray)
        },
        "array_dtypes": {
            key: str(value.dtype)
            for key, value in payload.items()
            if isinstance(value, np.ndarray)
        },
    }
    _write_json(export_dir / f"{cell}_residuals_metadata.json", export_metadata)
    print(f"cell {cell}: wrote perturbation inputs to {out_path}")
    return out_path


def _collect_cell_rollout(
    *,
    cell,
    args,
    build_model,
    load_checkpoint,
    get_video_dataset,
    slot_selection,
):
    run_dir = args.run_root / cell / f"seed_{args.seed}" / args.stage
    config = _load_config(run_dir)
    checkpoint_path = _resolve_checkpoint(run_dir, args.checkpoint)
    evaluation_dataset_root = (
        Path(config["root"]).expanduser().resolve()
        if args.dataset_root is None
        else args.dataset_root.expanduser().resolve()
    )
    horizon, available_horizon, split_episodes, split_path = _validation_horizon(
        config,
        args.split,
        args.horizon,
        allow_long=bool(args.unsupervised_only),
        dataset_root=evaluation_dataset_root,
    )
    if args.expected_episodes is not None and int(split_episodes) != int(
        args.expected_episodes
    ):
        raise ValueError(
            f"Expected {args.expected_episodes} episodes in {split_path}, "
            f"found {split_episodes}"
        )
    dataset_horizon = min(int(horizon), int(available_horizon))
    cond_steps = int(args.cond_steps)
    if not 0 < cond_steps < horizon:
        raise ValueError(
            f"cond_steps must be between 1 and horizon-1; got {cond_steps}, horizon={horizon}"
        )
    if cond_steps > dataset_horizon:
        raise ValueError(
            "cond_steps exceeds the number of real frames available for "
            f"conditioning; got cond_steps={cond_steps}, available={dataset_horizon}"
        )

    dataset = get_video_dataset(
        config["ds"],
        str(evaluation_dataset_root),
        seq_len=dataset_horizon,
        mode=args.split,
        image_size=config["image_size"],
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    selected_episode_ids = np.arange(len(dataset), dtype=np.int64)
    if args.episode_ids_file is not None:
        selected_episode_ids = _load_episode_ids(
            args.episode_ids_file,
            len(dataset),
        )
    if args.max_episodes is not None:
        selected_episode_ids = selected_episode_ids[
            : min(int(args.max_episodes), selected_episode_ids.size)
        ]
    if (
        selected_episode_ids.size != len(dataset)
        or not np.array_equal(
            selected_episode_ids,
            np.arange(len(dataset), dtype=np.int64),
        )
    ):
        dataset = Subset(dataset, selected_episode_ids.tolist())
    dataloader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    device = _safe_device(args.device)
    model = build_model(config, device)
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    loaded_checkpoint_epoch = _checkpoint_epoch(checkpoint)
    if (
        args.expected_loaded_checkpoint_epoch is not None
        and loaded_checkpoint_epoch != int(args.expected_loaded_checkpoint_epoch)
    ):
        raise RuntimeError(
            f"Expected checkpoint epoch {args.expected_loaded_checkpoint_epoch}, "
            f"loaded {loaded_checkpoint_epoch} from {checkpoint_path}"
        )
    model.eval()
    model.requires_grad_(False)
    if args.slot_selection_mode == "direct" and int(args.n_active) != int(model.n_kp_enc):
        raise ValueError(
            "direct slot evaluation expects n_active == n_kp_enc so every "
            f"predicted particle is evaluated once; got n_active={args.n_active}, "
            f"n_kp_enc={model.n_kp_enc}"
        )

    print(f"\n=== cell {cell} ===")
    print(f"run:        {run_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"epoch:      {loaded_checkpoint_epoch}")
    if args.checkpoint_reference_epoch is not None:
        print(f"ref epoch:  {args.checkpoint_reference_epoch}")
    print(f"split:      {split_path}")
    print(f"episodes:   {len(dataset)} / {split_episodes}")
    print(f"horizon:    {horizon} / {available_horizon}")
    if horizon > available_horizon:
        print(f"dataset seq: {dataset_horizon}; padded future frames after real clip")
    print(f"cond_steps: {cond_steps}")
    print(f"slot mode:  {args.slot_selection_mode}")
    print(f"device:     {device}")

    if args.dry_run:
        return {
            "cell": cell,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": loaded_checkpoint_epoch,
            "dry_run": True,
        }

    pred_frames = []
    gt_frames = []
    pred_q_all_latent = []
    pred_q_all_px = []
    posterior_q_all_latent = []
    posterior_q_all_px = []
    gt_pos = []
    active_ids = []
    alpha_scores = []
    alpha_reference_positions = []
    min_selected_distance = []
    cond_alpha_mass = []
    episode_indices = []

    image_size = int(config["image_size"])
    kp_range = tuple(config.get("kp_range", [-1, 1]))
    num_static_frames = int(config.get("num_static_frames", min(4, cond_steps)))
    render_frames = not (args.unsupervised_only and args.no_rendered_frame_metrics)
    frame_unsupervised_accumulator = None
    supervised_frame_accumulator = None
    frame_episode_rows = []
    frame_episode_metric_arrays = {}
    compute_frame_unsupervised = bool(
        render_frames
        and (
            args.unsupervised_only
            or args.compute_unsupervised_frame_metrics
        )
    )
    frame_unsup_expected_components = (
        int(args.n_active)
        if args.frame_unsup_expected_components is None
        else int(args.frame_unsup_expected_components)
    )
    if frame_unsup_expected_components <= 0:
        raise ValueError(
            "--frame-unsup-expected-components must be positive; got "
            f"{frame_unsup_expected_components}"
        )
    if compute_frame_unsupervised:
        from eval.metrics.frame_unsupervised import UnsupervisedFrameMetricsAccumulator

        frame_unsupervised_accumulator = UnsupervisedFrameMetricsAccumulator(
            horizon=int(horizon),
            cond_steps=int(cond_steps),
            n_expected_objects=frame_unsup_expected_components,
            background_threshold=float(args.frame_unsup_bg_threshold),
            min_component_area=float(args.frame_unsup_min_component_area),
            compute_components=not bool(args.frame_unsup_no_components),
            background_mode=str(args.frame_unsup_background_mode),
        )
    if args.stream_supervised_frame_metrics:
        if args.unsupervised_only:
            raise ValueError(
                "--stream-supervised-frame-metrics requires supervised evaluation"
            )
        from eval.metrics.frame_space import StreamingFrameMetricsAccumulator

        supervised_frame_accumulator = StreamingFrameMetricsAccumulator(
            horizon=int(horizon),
            cond_steps=int(cond_steps),
            device=device if torch.cuda.is_available() else "cpu",
            metric_batch_size=int(args.metric_batch_size),
            compute_perceptual=not bool(args.skip_perceptual),
        )

    episode_offset = 0
    with torch.inference_mode():
        for batch in tqdm(dataloader, desc=f"cell {cell}", unit="batch"):
            real_video = batch[0][:, :dataset_horizon].to(device, non_blocking=True)
            video = _pad_video_to_horizon(real_video, horizon)
            if not args.unsupervised_only:
                gt_xy = np.asarray(batch[1][:, :horizon, : args.n_active], dtype=np.float32)
            else:
                gt_xy = None

            # Conditioning-window pass for unsupervised active-slot selection.
            cond = video[:, :cond_steps]
            cond_out = model(
                cond,
                x_prior=cond,
                deterministic=True,
                forward_dyn=False,
                num_static_frames=min(num_static_frames, cond_steps),
                use_tracking_encoder=True,
                run_dynamics=False,
                offset_scale=1.0,
            )
            batch_size = int(video.shape[0])
            alpha = cond_out["alpha_masks"].view(
                batch_size,
                cond_steps,
                model.n_kp_enc,
                *cond_out["alpha_masks"].shape[-2:],
            )
            alpha_mass = alpha.sum(dim=(-2, -1)).detach().cpu().numpy()
            cond_q_latent = cond_out["mu_q"].view(
                batch_size,
                cond_steps,
                model.n_kp_enc,
                2,
            ).detach().cpu().numpy()
            cond_q_px = slot_selection.latent_yx_to_pixel_xy(
                cond_q_latent,
                image_size=image_size,
                kp_range=kp_range,
            )
            if args.slot_selection_mode == "direct":
                selection = _direct_slot_selection(
                    alpha_mass,
                    cond_q_px,
                    n_active=int(args.n_active),
                )
            else:
                selection = slot_selection.select_active_slots_from_burnin(
                    alpha_mass,
                    cond_q_px,
                    cond_steps=cond_steps,
                    n_active=int(args.n_active),
                    min_distance_px=float(args.slot_nms_distance_px),
                )

            rollout, z_out = model.sample(
                video,
                cond_steps=cond_steps,
                num_steps=horizon - cond_steps,
                deterministic=True,
                bg_masks_from_fg=False,
                return_z=True,
                decode=render_frames,
            )
            if rollout is not None:
                rollout = rollout.clamp(0.0, 1.0)
            batch_episode_indices = _batch_episode_ids(
                selected_episode_ids,
                episode_offset,
                int(video.shape[0]),
            )
            episode_offset += int(video.shape[0])
            if supervised_frame_accumulator is not None:
                supervised_frame_accumulator.update(
                    rollout,
                    video,
                    episode_indices=batch_episode_indices,
                )
            q_latent = z_out["z_pos"].detach().cpu().numpy().astype(np.float32)
            q_px = slot_selection.latent_yx_to_pixel_xy(
                q_latent,
                image_size=image_size,
                kp_range=kp_range,
            )
            if args.save_perturbation_inputs and not args.unsupervised_only:
                posterior_out = model(
                    video,
                    x_prior=video,
                    deterministic=True,
                    forward_dyn=False,
                    num_static_frames=min(num_static_frames, cond_steps),
                    use_tracking_encoder=True,
                    run_dynamics=False,
                    offset_scale=1.0,
                )
                posterior_q_latent = posterior_out["mu_q"].view(
                    batch_size,
                    horizon,
                    model.n_kp_enc,
                    2,
                ).detach().cpu().numpy().astype(np.float32)
                posterior_q_px = slot_selection.latent_yx_to_pixel_xy(
                    posterior_q_latent,
                    image_size=image_size,
                    kp_range=kp_range,
                )
                posterior_q_all_latent.append(posterior_q_latent)
                posterior_q_all_px.append(posterior_q_px)
                del posterior_out

            if frame_unsupervised_accumulator is not None:
                rollout_np = rollout.detach().cpu().numpy().astype(
                    np.float32,
                    copy=False,
                )
                batch_frame_metrics = frame_unsupervised_accumulator.update(
                    rollout_np
                )
                if args.save_episode_diagnostics:
                    from eval.metrics.frame_unsupervised import (
                        summarize_frame_metric_arrays_by_episode,
                    )

                    for metric, values in batch_frame_metrics.items():
                        frame_episode_metric_arrays.setdefault(metric, []).append(
                            np.asarray(values)
                        )
                    frame_episode_rows.extend(
                        summarize_frame_metric_arrays_by_episode(
                            batch_frame_metrics,
                            horizon=int(horizon),
                            cond_steps=int(cond_steps),
                            episode_indices=batch_episode_indices,
                            late_start=int(horizon) // 2,
                            late_end=int(horizon),
                        )
                    )
            if not args.unsupervised_only:
                if supervised_frame_accumulator is None:
                    pred_frames.append(
                        rollout.detach().cpu().numpy().astype(np.float16)
                    )
                    gt_frames.append(
                        video.detach().cpu().numpy().astype(np.float16)
                    )
            pred_q_all_latent.append(q_latent)
            pred_q_all_px.append(q_px)
            if gt_xy is not None:
                gt_pos.append(gt_xy)
            active_ids.append(selection["active_slot_ids"] if isinstance(selection, dict) else selection.active_slot_ids)
            alpha_scores.append(selection["scores"] if isinstance(selection, dict) else selection.scores)
            alpha_reference_positions.append(
                selection["reference_positions_px"]
                if isinstance(selection, dict)
                else selection.reference_positions_px
            )
            min_selected_distance.append(
                selection["min_selected_distance_px"]
                if isinstance(selection, dict)
                else selection.min_selected_distance_px
            )
            cond_alpha_mass.append(alpha_mass.astype(np.float32))
            episode_indices.append(batch_episode_indices)

            del video, real_video, cond, cond_out, alpha, rollout, z_out
            if device.type == "cuda":
                torch.cuda.empty_cache()

    arrays = {
        "pred_q_all_latent_yx": np.concatenate(pred_q_all_latent, axis=0),
        "pred_q_all_px_xy": np.concatenate(pred_q_all_px, axis=0),
        "active_slot_ids": np.concatenate(active_ids, axis=0),
        "active_slot_scores": np.concatenate(alpha_scores, axis=0),
        "active_slot_reference_positions_px_xy": np.concatenate(alpha_reference_positions, axis=0),
        "min_selected_distance_px": np.concatenate(min_selected_distance, axis=0),
        "conditioning_alpha_mass": np.concatenate(cond_alpha_mass, axis=0),
        "episode_indices": np.concatenate(episode_indices, axis=0),
    }
    if not args.unsupervised_only:
        if supervised_frame_accumulator is None:
            arrays["pred_frames"] = np.concatenate(pred_frames, axis=0)
            arrays["gt_frames"] = np.concatenate(gt_frames, axis=0)
        arrays["gt_pos_px_xy"] = np.concatenate(gt_pos, axis=0)
        if posterior_q_all_px:
            arrays["posterior_q_all_latent_yx"] = np.concatenate(
                posterior_q_all_latent,
                axis=0,
            )
            arrays["posterior_q_all_px_xy"] = np.concatenate(
                posterior_q_all_px,
                axis=0,
            )
    precomputed = {}
    if supervised_frame_accumulator is not None:
        rows, summary, episode_metrics = supervised_frame_accumulator.finalize()
        precomputed["supervised_frame_rows"] = rows
        precomputed["supervised_frame_summary"] = summary
        precomputed["supervised_frame_episode_metrics"] = episode_metrics
    if frame_unsupervised_accumulator is not None:
        rows, summary = frame_unsupervised_accumulator.finalize()
        precomputed["frame_unsupervised_rows"] = rows
        precomputed["frame_unsupervised_summary"] = summary
    if frame_episode_rows:
        precomputed["frame_episode_rows"] = frame_episode_rows
    if frame_episode_metric_arrays:
        precomputed["frame_episode_metric_arrays"] = {
            metric: np.concatenate(chunks, axis=0)
            for metric, chunks in frame_episode_metric_arrays.items()
        }
    metadata = {
        "cell": cell,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": loaded_checkpoint_epoch,
        "checkpoint_reference_epoch": (
            int(args.checkpoint_reference_epoch)
            if args.checkpoint_reference_epoch is not None
            else loaded_checkpoint_epoch
        ),
        "checkpoint_provenance": args.checkpoint_provenance,
        "split": args.split,
        "split_path": str(split_path),
        "training_dataset_root": str(Path(config["root"]).expanduser().resolve()),
        "evaluation_dataset_root": str(evaluation_dataset_root),
        "dataset_manifest": (
            str(args.dataset_manifest.expanduser().resolve())
            if args.dataset_manifest is not None
            else None
        ),
        "num_episodes": int(arrays["pred_q_all_px_xy"].shape[0]),
        "episode_ids_file": (
            str(args.episode_ids_file.expanduser().resolve())
            if args.episode_ids_file is not None
            else None
        ),
        "horizon": int(horizon),
        "available_horizon": int(available_horizon),
        "dataset_horizon": int(dataset_horizon),
        "unsupervised_only": bool(args.unsupervised_only),
        "compute_unsupervised_frame_metrics": bool(
            compute_frame_unsupervised
        ),
        "frame_unsupervised_expected_components": int(
            frame_unsup_expected_components
        ),
        "frame_unsupervised_background_mode": str(
            args.frame_unsup_background_mode
        ),
        "rendered_frame_metrics": bool(render_frames),
        "stream_supervised_frame_metrics": bool(
            args.stream_supervised_frame_metrics
        ),
        "cond_steps": int(cond_steps),
        "n_active": int(args.n_active),
        "n_kp_enc": int(config["n_kp_enc"]),
        "slot_selection": {
            "mode": args.slot_selection_mode,
            "score": "conditioning_alpha_mass"
            if args.slot_selection_mode == "nms"
            else "direct_slot_index",
            "selection_window": int(cond_steps),
            "min_distance_px": float(args.slot_nms_distance_px),
        },
        "image_size": int(image_size),
        "kp_range": list(kp_range),
        "radius_px": float(args.radius_px),
        "contact_margin_px": float(args.contact_margin_px),
    }
    return config, arrays, metadata, precomputed


def _compute_and_write_metrics(cell_dir, arrays, metadata, args, precomputed=None):
    precomputed = {} if precomputed is None else dict(precomputed)
    from eval.metrics.physics_unsupervised import compute_unsupervised_physics_metrics
    from eval.metrics.slot_selection import gather_active_slots

    active_q = gather_active_slots(
        arrays["pred_q_all_px_xy"],
        arrays["active_slot_ids"],
    )
    physics_rows, physics_summary = compute_unsupervised_physics_metrics(
        active_q,
        radius_px=float(args.radius_px),
        image_size=int(metadata["image_size"]),
        contact_margin_px=float(args.contact_margin_px),
    )
    physics_summary.update(_nonfinite_summary(active_q))

    if bool(metadata.get("unsupervised_only", False)):
        frame_rows = []
        frame_summary = {
            "skipped": True,
            "reason": "unsupervised_only_no_ground_truth_reference",
        }
        state_rows = []
        state_summary = {
            "skipped": True,
            "reason": "unsupervised_only_no_ground_truth_reference",
        }
        oracle_summary = None
    else:
        from eval.metrics.frame_space import compute_frame_metrics
        from eval.metrics.slot_selection import best3_oracle_upper_bound
        from eval.metrics.supervised_state import compute_supervised_state_metrics

        if "supervised_frame_rows" in precomputed:
            frame_rows = precomputed["supervised_frame_rows"]
            frame_summary = precomputed["supervised_frame_summary"]
        else:
            frame_rows, frame_summary = compute_frame_metrics(
                arrays["pred_frames"].astype(np.float32),
                arrays["gt_frames"].astype(np.float32),
                cond_steps=metadata["cond_steps"],
                device=args.device if torch.cuda.is_available() else "cpu",
                metric_batch_size=args.metric_batch_size,
                compute_perceptual=not args.skip_perceptual,
            )
        state_rows, state_summary = compute_supervised_state_metrics(
            active_q,
            arrays["gt_pos_px_xy"],
            cond_steps=metadata["cond_steps"],
        )
        oracle_summary = best3_oracle_upper_bound(
            arrays["pred_q_all_px_xy"],
            arrays["gt_pos_px_xy"],
        )
        if args.save_supervised_episode_metrics:
            from eval.metrics.supervised_state import (
                compute_supervised_state_episode_metrics,
            )

            episode_indices = np.asarray(
                arrays.get(
                    "episode_indices",
                    np.arange(active_q.shape[0], dtype=np.int64),
                ),
                dtype=np.int64,
            )
            state_episode_metrics = compute_supervised_state_episode_metrics(
                active_q,
                arrays["gt_pos_px_xy"],
                cond_steps=metadata["cond_steps"],
            )
            np.savez_compressed(
                cell_dir / "supervised_state_episode_metrics.npz",
                episode_indices=episode_indices,
                **state_episode_metrics,
            )
            frame_episode_metrics = precomputed.get(
                "supervised_frame_episode_metrics"
            )
            if frame_episode_metrics is None:
                frame_episode_metrics = {
                    "episode_indices": episode_indices,
                    "mse": (
                        (arrays["pred_frames"].astype(np.float32)
                         - arrays["gt_frames"].astype(np.float32)) ** 2
                    ).mean(axis=(2, 3, 4)),
                }
            np.savez_compressed(
                cell_dir / "supervised_frame_episode_metrics.npz",
                **frame_episode_metrics,
            )
    slot_mode = metadata.get("slot_selection", {}).get("mode", "nms")
    direct_slot_ids = (
        list(range(int(metadata["n_kp_enc"])))
        if slot_mode == "direct"
        else None
    )
    slot_summary = {
        "selection_rule": (
            "direct all slots in latent index order"
            if slot_mode == "direct"
            else "conditioning alpha mass + greedy spatial diversity/NMS"
        ),
        "selection_mode": slot_mode,
        "one_to_one_evaluation": slot_mode == "direct",
        "selection_window": int(metadata["cond_steps"]),
        "n_pred_slots": int(metadata["n_kp_enc"]),
        "n_gt_objects": (
            int(arrays["gt_pos_px_xy"].shape[2])
            if "gt_pos_px_xy" in arrays
            else int(metadata["n_active"])
        ),
        "n_active": int(metadata["n_active"]),
        "direct_slot_ids": direct_slot_ids,
        "nms_distance_px": (
            None if slot_mode == "direct" else float(args.slot_nms_distance_px)
        ),
        "mean_min_selected_distance_px": float(arrays["min_selected_distance_px"].mean()),
        "min_min_selected_distance_px": float(arrays["min_selected_distance_px"].min()),
        "mean_selected_alpha_score": float(
            np.take_along_axis(
                arrays["active_slot_scores"],
                arrays["active_slot_ids"],
                axis=1,
            ).mean()
        ),
        "oracle_upper_bound": oracle_summary,
    }

    _write_csv(cell_dir / "frame_metrics_per_timestep.csv", frame_rows)
    _write_json(cell_dir / "frame_metrics_summary.json", frame_summary)
    _write_csv(cell_dir / "supervised_state_metrics_per_timestep.csv", state_rows)
    _write_json(cell_dir / "supervised_state_summary.json", state_summary)
    _write_csv(cell_dir / "physics_unsupervised_metrics_per_timestep.csv", physics_rows)
    _write_json(cell_dir / "physics_unsupervised_summary.json", physics_summary)
    frame_unsupervised_rows = precomputed.get("frame_unsupervised_rows", [])
    frame_unsupervised_summary = precomputed.get(
        "frame_unsupervised_summary",
        {
            "skipped": True,
            "reason": "rendered_frame_metrics_disabled",
        },
    )
    _write_csv(
        cell_dir / "frame_unsupervised_metrics_per_timestep.csv",
        frame_unsupervised_rows,
    )
    _write_json(
        cell_dir / "frame_unsupervised_summary.json",
        frame_unsupervised_summary,
    )
    if args.save_episode_diagnostics:
        from eval.metrics.physics_unsupervised import (
            compute_unsupervised_physics_episode_diagnostics,
        )

        episode_indices = arrays.get(
            "episode_indices",
            np.arange(active_q.shape[0], dtype=np.int64),
        )
        physics_episode_rows = compute_unsupervised_physics_episode_diagnostics(
            active_q,
            radius_px=float(args.radius_px),
            image_size=int(metadata["image_size"]),
            contact_margin_px=float(args.contact_margin_px),
            episode_indices=episode_indices,
            late_start=int(metadata["horizon"]) // 2,
            late_end=int(metadata["horizon"]),
        )
        frame_by_episode = {
            int(row["episode_index"]): row
            for row in precomputed.get("frame_episode_rows", [])
        }
        episode_rows = []
        for row in physics_episode_rows:
            merged = dict(row)
            merged.update(frame_by_episode.get(int(row["episode_index"]), {}))
            merged["cell"] = metadata["cell"]
            episode_rows.append(merged)
        _write_csv(cell_dir / "episode_diagnostics.csv", episode_rows)
        frame_episode_metric_arrays = precomputed.get(
            "frame_episode_metric_arrays",
            {},
        )
        if frame_episode_metric_arrays:
            frame_payload = {
                "episode_indices": np.asarray(episode_indices, dtype=np.int64),
            }
            for metric, values in frame_episode_metric_arrays.items():
                values = np.asarray(values)
                if values.shape[0] != frame_payload["episode_indices"].shape[0]:
                    raise ValueError(
                        f"per-episode frame metric {metric!r} has shape "
                        f"{values.shape}, expected first dimension "
                        f"{frame_payload['episode_indices'].shape[0]}"
                    )
                frame_payload[metric] = values
            np.savez_compressed(
                cell_dir / "frame_unsupervised_episode_metrics.npz",
                **frame_payload,
            )
    _write_json(cell_dir / "slot_selection_summary.json", slot_summary)

    combined = {
        "metadata": metadata,
        "frame": frame_summary,
        "frame_unsupervised": frame_unsupervised_summary,
        "supervised_state": state_summary,
        "physics_unsupervised": physics_summary,
        "slot_selection": slot_summary,
    }
    _write_json(cell_dir / "rollout_eval_summary.json", combined)
    return combined


def main():
    args = parse_args()
    if args.stream_supervised_frame_metrics and args.save_perturbation_inputs:
        raise ValueError(
            "--stream-supervised-frame-metrics cannot be combined with "
            "--save-perturbation-inputs because the latter exports decoded videos"
        )
    repo_dir = args.repo_dir.resolve()
    sys.path.insert(0, str(repo_dir))
    os.chdir(str(repo_dir))

    from datasets.get_dataset import get_video_dataset
    from eval.eval_full_rollout_mse import build_model, load_checkpoint
    from eval.metrics import slot_selection

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = {}
    for cell in args.cells:
        result = _collect_cell_rollout(
            cell=cell,
            args=args,
            build_model=build_model,
            load_checkpoint=load_checkpoint,
            get_video_dataset=get_video_dataset,
            slot_selection=slot_selection,
        )
        if args.dry_run:
            all_summaries[cell] = result
            continue
        config, arrays, metadata, precomputed = result
        cell_dir = args.output_dir / cell
        cell_dir.mkdir(parents=True, exist_ok=True)
        _write_json(cell_dir / "metadata.json", metadata)
        if not args.no_save_arrays:
            np.savez_compressed(cell_dir / "rollout_arrays.npz", **arrays)
        if args.save_lite_arrays:
            lite_keys = [
                "pred_q_all_latent_yx",
                "pred_q_all_px_xy",
                "active_slot_ids",
                "active_slot_scores",
                "active_slot_reference_positions_px_xy",
                "min_selected_distance_px",
                "conditioning_alpha_mass",
                "episode_indices",
                "gt_pos_px_xy",
            ]
            np.savez_compressed(
                cell_dir / "rollout_lite_arrays.npz",
                **{key: arrays[key] for key in lite_keys if key in arrays},
            )
        if args.save_perturbation_inputs:
            export_dir = (
                args.perturbation_input_dir
                if args.perturbation_input_dir is not None
                else args.output_dir / "perturbation_baseline_inputs"
            )
            _save_perturbation_baseline_inputs(
                export_dir,
                arrays,
                metadata,
                args,
            )
        summary = _compute_and_write_metrics(
            cell_dir,
            arrays,
            metadata,
            args,
            precomputed=precomputed,
        )
        all_summaries[cell] = summary
        if args.unsupervised_only:
            print(
                f"cell {cell}: physics off-contact impulse="
                f"{summary['physics_unsupervised']['off_contact_impulse_ratio']:.3f}, "
                f"overlap={summary['physics_unsupervised']['overlap_rate']:.3f}, "
                f"nonfinite episodes="
                f"{summary['physics_unsupervised']['nonfinite_episode_rate']:.3f}"
            )
        else:
            print(
                f"cell {cell}: pred MSE={summary['frame']['mean_mse_prediction']:.6f}, "
                f"state DE={summary['supervised_state']['position_de_mean']:.3f}px, "
                f"physics off-contact impulse={summary['physics_unsupervised']['off_contact_impulse_ratio']:.3f}"
            )

    if not args.skip_root_summary:
        root_summary_path = args.output_dir / "all_rollout_eval_summaries.json"
        if args.merge_root_summary and root_summary_path.is_file():
            with root_summary_path.open() as handle:
                existing_summaries = json.load(handle)
            if not isinstance(existing_summaries, dict):
                raise ValueError(
                    f"Expected a JSON object in {root_summary_path}, "
                    f"got {type(existing_summaries).__name__}"
                )
            existing_summaries.update(all_summaries)
            all_summaries = existing_summaries
        _write_json(root_summary_path, all_summaries)
    print(f"\nWrote evaluation outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
