#!/usr/bin/env python3
"""Evaluate posterior-residual position interventions in G.

At each selected intervention step, the generated position is replaced by

    q_post + alpha * (q_prior - q_post)

The intervention can be applied only at the first forecast state or at every
forecast state. Corrected positions always enter the transformer's subsequent
history.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval_ab_prior_rollout import (  # noqa: E402
    _apply_slot_assignment,
    _backward_difference_velocity,
    _batch_episode_ids,
    _load_config,
    _load_episode_ids,
    _resolve_checkpoint,
    _validation_horizon,
)
from eval.metrics.residual_scaling import (  # noqa: E402
    DEFAULT_RESIDUAL_SCALES,
    parse_residual_scales,
    reduction_factor,
)
from eval.metrics.slot_selection import gather_active_slots  # noqa: E402


DEFAULT_OUTPUT_DIR = Path(
    "outputs/matrix_a_g/balls/"
    "G_v4_warmstart_first_step_residual_scaling/direct_g_intervention"
)
DEFAULT_RESIDUAL_INPUT = Path(
    "outputs/matrix_a_g/balls/"
    "perturbation_amplification_g_v4_warmstart_posterior_residual/"
    "inputs/G_v4_warmstart_residuals.npz"
)


def _default_scales() -> str:
    return ",".join(f"{value:.8g}" for value in DEFAULT_RESIDUAL_SCALES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("outputs/matrix_a_g/balls"),
    )
    parser.add_argument("--cell", default="G_v4_warmstart")
    parser.add_argument("--stage", default="stage1")
    parser.add_argument("--checkpoint", default="best_lpips")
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
        help="Scientific source epoch recorded in output metadata.",
    )
    parser.add_argument(
        "--checkpoint-provenance",
        default=None,
        help="Optional checkpoint provenance note recorded in output metadata.",
    )
    parser.add_argument("--split", default="valid")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "Evaluation-only dataset root. The checkpoint architecture still "
            "uses the training configuration."
        ),
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=None,
        help="Optional generated-dataset manifest recorded in metadata.",
    )
    parser.add_argument(
        "--expected-episodes",
        type=int,
        default=None,
        help="Fail unless the selected split has this many episodes.",
    )
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--episode-ids-file", type=Path, default=None)
    parser.add_argument("--residual-input", type=Path, default=DEFAULT_RESIDUAL_INPUT)
    parser.add_argument("--residual-scales", default=_default_scales())
    parser.add_argument(
        "--intervention-schedule",
        choices=("first_step", "every_step"),
        default="first_step",
    )
    parser.add_argument(
        "--exclude-episode-ids",
        default="",
        help="Comma-separated dataset episode IDs to omit.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--qualitative-episodes",
        default=None,
        help="Optional comma-separated dataset episode IDs whose frames are saved.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _parse_episode_set(value: str | None) -> set[int]:
    if value is None:
        return set()
    return {
        int(piece.strip())
        for piece in str(value).split(",")
        if piece.strip()
    }


def _safe_device(value: str) -> torch.device:
    if str(value).startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA requested ({value}) but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(value)


def _as_uint8_hwc(frames: torch.Tensor) -> np.ndarray:
    values = frames.detach().cpu().numpy()
    values = np.transpose(values, (0, 1, 3, 4, 2))
    return np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)


def _load_residuals(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


def _episode_rows(
    residuals: dict[str, np.ndarray],
    episode_ids: np.ndarray,
) -> np.ndarray:
    lookup = {
        int(episode): index
        for index, episode in enumerate(residuals["episode_indices"])
    }
    missing = [int(episode) for episode in episode_ids if int(episode) not in lookup]
    if missing:
        raise ValueError(
            f"Residual bundle is missing requested episodes: {missing[:10]}"
        )
    return np.asarray([lookup[int(episode)] for episode in episode_ids], dtype=np.int64)


def _per_timestep_vector_mse(
    predicted: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    diff = predicted.astype(np.float64) - target.astype(np.float64)
    return np.mean(np.sum(diff * diff, axis=-1), axis=-1)


def main() -> None:
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    os.chdir(repo_dir)
    args.run_root = args.run_root.resolve()
    args.residual_input = args.residual_input.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.dataset_root is not None:
        args.dataset_root = args.dataset_root.expanduser().resolve()
    if args.dataset_manifest is not None:
        args.dataset_manifest = args.dataset_manifest.expanduser().resolve()
        if not args.dataset_manifest.is_file():
            raise FileNotFoundError(args.dataset_manifest)
    scales = parse_residual_scales(args.residual_scales)
    if 0.0 not in scales or 1.0 not in scales:
        raise ValueError(
            "The direct intervention requires alpha=0 and alpha=1 as "
            f"endpoint controls; got {scales}"
        )
    if scales != list(DEFAULT_RESIDUAL_SCALES):
        print(f"Using explicitly requested residual scales: {scales}")

    output_path = args.output_dir / "direct_g_scaled_rollouts.npz"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} exists; use --overwrite")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from datasets.get_dataset import get_video_dataset
    from eval.eval_full_rollout_mse import build_model, load_checkpoint
    from eval.metrics import slot_selection

    run_dir = args.run_root / args.cell / "seed_0" / args.stage
    config = _load_config(run_dir)
    checkpoint_path = _resolve_checkpoint(run_dir, args.checkpoint)
    evaluation_dataset_root = (
        Path(config["root"]).expanduser().resolve()
        if args.dataset_root is None
        else args.dataset_root
    )
    horizon, available, total_episodes, split_path = _validation_horizon(
        config,
        args.split,
        args.horizon,
        dataset_root=evaluation_dataset_root,
    )
    if args.expected_episodes is not None and int(total_episodes) != int(
        args.expected_episodes
    ):
        raise ValueError(
            f"Expected {args.expected_episodes} episodes in {split_path}, "
            f"found {total_episodes}"
        )
    cond_steps = int(args.cond_steps)
    if not 0 < cond_steps < horizon:
        raise ValueError(
            f"cond_steps must lie in [1,{horizon - 1}], got {cond_steps}"
        )
    dataset = get_video_dataset(
        config["ds"],
        str(evaluation_dataset_root),
        seq_len=horizon,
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
    excluded_episode_ids = _parse_episode_set(args.exclude_episode_ids)
    if excluded_episode_ids:
        selected_episode_ids = selected_episode_ids[
            ~np.isin(
                selected_episode_ids,
                np.asarray(sorted(excluded_episode_ids), dtype=np.int64),
            )
        ]
    if args.max_episodes is not None:
        selected_episode_ids = selected_episode_ids[: int(args.max_episodes)]
    if selected_episode_ids.size == 0:
        raise ValueError("Episode selection is empty after exclusions")
    if not np.array_equal(selected_episode_ids, np.arange(len(dataset))):
        dataset = Subset(dataset, selected_episode_ids.tolist())
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    residuals = _load_residuals(args.residual_input)
    selected_residual_rows = _episode_rows(residuals, selected_episode_ids)
    residual_row_by_episode = {
        int(episode): int(row)
        for episode, row in zip(selected_episode_ids, selected_residual_rows)
    }

    device = _safe_device(args.device)
    model = build_model(config, device)
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    loaded_checkpoint_epoch = (
        checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    )
    if (
        args.expected_loaded_checkpoint_epoch is not None
        and loaded_checkpoint_epoch
        != int(args.expected_loaded_checkpoint_epoch)
    ):
        raise RuntimeError(
            f"Expected checkpoint epoch "
            f"{args.expected_loaded_checkpoint_epoch}, loaded "
            f"{loaded_checkpoint_epoch} from {checkpoint_path}"
        )
    model.eval()
    model.requires_grad_(False)
    if not getattr(model, "uses_factorized_position_prior", False):
        raise ValueError("Direct intervention requires a factorized position prior")
    if int(model.n_kp_enc) != 3:
        raise ValueError(
            f"G direct intervention expects exactly three slots, got {model.n_kp_enc}"
        )

    anchor = cond_steps
    num_steps = horizon - anchor
    image_size = int(config["image_size"])
    kp_range = tuple(config.get("kp_range", [-1, 1]))
    num_static_frames = int(config.get("num_static_frames", min(4, cond_steps)))
    qualitative_ids = _parse_episode_set(args.qualitative_episodes)

    position_chunks = {scale: [] for scale in scales}
    velocity_chunks = {scale: [] for scale in scales}
    frame_mse_chunks = {scale: [] for scale in scales}
    first_internal_chunks = {scale: [] for scale in scales}
    posterior_target_chunks = []
    posterior_position_chunks = []
    posterior_velocity_chunks = []
    baseline_first_chunks = []
    qualitative_frames: dict[tuple[float, int], np.ndarray] = {}
    episode_offset = 0

    with torch.inference_mode():
        for batch in tqdm(loader, desc="direct G residual scales", unit="batch"):
            video = batch[0][:, :horizon].to(device, non_blocking=True)
            batch_size = int(video.shape[0])
            batch_episode_ids = _batch_episode_ids(
                selected_episode_ids,
                episode_offset,
                batch_size,
            )
            episode_offset += batch_size
            batch_rows = np.asarray(
                [residual_row_by_episode[int(ep)] for ep in batch_episode_ids],
                dtype=np.int64,
            )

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
            posterior_q = posterior_out["mu_q"].view(
                batch_size,
                horizon,
                model.n_kp_enc,
                2,
            )
            if args.intervention_schedule == "every_step":
                posterior_target = posterior_q[:, anchor:horizon].detach()
            else:
                posterior_target = posterior_q[:, anchor].detach()
            posterior_target_first = (
                posterior_target[:, 0]
                if posterior_target.ndim == 4
                else posterior_target
            )
            posterior_target_chunks.append(
                posterior_target.cpu().numpy().astype(np.float32)
            )
            posterior_q_px = slot_selection.latent_yx_to_pixel_xy(
                posterior_q.detach().cpu().numpy().astype(np.float32),
                image_size=image_size,
                kp_range=kp_range,
            )
            posterior_active_q = gather_active_slots(
                posterior_q_px,
                residuals["active_slot_ids"][batch_rows],
            )
            posterior_aligned_q = _apply_slot_assignment(
                posterior_active_q,
                residuals["object_assignment_active_col_by_gt"][batch_rows],
            )
            posterior_aligned_v = _backward_difference_velocity(
                posterior_aligned_q
            )
            posterior_position_chunks.append(
                posterior_aligned_q[:, anchor].astype(np.float32)
            )
            posterior_velocity_chunks.append(
                posterior_aligned_v[:, anchor].astype(np.float32)
            )

            first_by_scale = {}
            conditioning_reference = None
            for scale in scales:
                intervention = None
                if float(scale) != 1.0:
                    intervention = {
                        "step": 0,
                        "posterior_target": posterior_target,
                        "residual_scale": float(scale),
                    }
                rollout, z_out = model.sample(
                    video,
                    cond_steps=cond_steps,
                    num_steps=num_steps,
                    deterministic=True,
                    bg_masks_from_fg=False,
                    return_z=True,
                    decode=True,
                    position_intervention=intervention,
                )
                rollout = rollout.clamp(0.0, 1.0)
                q_latent = z_out["z_pos"]
                if conditioning_reference is None:
                    conditioning_reference = q_latent[:, :anchor].detach()
                elif not torch.equal(
                    q_latent[:, :anchor],
                    conditioning_reference,
                ):
                    raise RuntimeError(
                        "Conditioning history changed across residual scales"
                    )
                first_by_scale[scale] = q_latent[:, anchor].detach()
                first_internal_chunks[scale].append(
                    first_by_scale[scale].cpu().numpy().astype(np.float32)
                )
                if (
                    args.intervention_schedule == "every_step"
                    and float(scale) == 0.0
                    and not torch.allclose(
                        q_latent[:, anchor:horizon],
                        posterior_target,
                        rtol=0.0,
                        atol=2.0e-6,
                    )
                ):
                    max_error = (
                        q_latent[:, anchor:horizon] - posterior_target
                    ).abs().max().item()
                    raise RuntimeError(
                        "Every-step alpha=0 posterior reset failed; "
                        f"max error={max_error}"
                    )

                q_px = slot_selection.latent_yx_to_pixel_xy(
                    q_latent.detach().cpu().numpy().astype(np.float32),
                    image_size=image_size,
                    kp_range=kp_range,
                )
                active_ids = residuals["active_slot_ids"][batch_rows]
                active_q = gather_active_slots(q_px, active_ids)
                assignment = residuals[
                    "object_assignment_active_col_by_gt"
                ][batch_rows]
                aligned_q = _apply_slot_assignment(active_q, assignment)
                aligned_v = _backward_difference_velocity(aligned_q)
                position_chunks[scale].append(
                    aligned_q[:, anchor:].astype(np.float32)
                )
                velocity_chunks[scale].append(
                    aligned_v[:, anchor:].astype(np.float32)
                )

                gt_frames = residuals["gt_frames_hwc_uint8"][
                    batch_rows, anchor:
                ]
                gt_frames_chw = np.transpose(
                    gt_frames.astype(np.float32) / 255.0,
                    (0, 1, 4, 2, 3),
                )
                pred_frames = rollout[:, anchor:].detach().cpu().numpy()
                frame_mse = np.mean(
                    (pred_frames.astype(np.float32) - gt_frames_chw) ** 2,
                    axis=(2, 3, 4),
                )
                frame_mse_chunks[scale].append(frame_mse.astype(np.float32))

                if qualitative_ids:
                    frames_uint8 = _as_uint8_hwc(rollout[:, anchor:])
                    for local_index, episode in enumerate(batch_episode_ids):
                        if int(episode) in qualitative_ids:
                            qualitative_frames[(scale, int(episode))] = (
                                frames_uint8[local_index]
                            )
                del rollout, z_out, q_latent

            baseline_first = first_by_scale[1.0]
            baseline_first_chunks.append(
                baseline_first.cpu().numpy().astype(np.float32)
            )
            for scale in scales:
                expected = posterior_target_first + float(scale) * (
                    baseline_first - posterior_target_first
                )
                if not torch.allclose(
                    first_by_scale[scale],
                    expected,
                    rtol=0.0,
                    atol=2.0e-6,
                ):
                    max_error = (
                        first_by_scale[scale] - expected
                    ).abs().max().item()
                    raise RuntimeError(
                        "First-step intervention identity failed for "
                        f"alpha={scale:g}; max error={max_error}"
                    )
            del video, posterior_out, posterior_q
            if device.type == "cuda":
                torch.cuda.empty_cache()

    positions = np.stack(
        [np.concatenate(position_chunks[scale], axis=0) for scale in scales],
        axis=0,
    )
    velocities = np.stack(
        [np.concatenate(velocity_chunks[scale], axis=0) for scale in scales],
        axis=0,
    )
    frame_mse_curves = np.stack(
        [np.concatenate(frame_mse_chunks[scale], axis=0) for scale in scales],
        axis=0,
    )
    first_internal = np.stack(
        [
            np.concatenate(first_internal_chunks[scale], axis=0)
            for scale in scales
        ],
        axis=0,
    )
    posterior_targets = np.concatenate(posterior_target_chunks, axis=0)
    baseline_first = np.concatenate(baseline_first_chunks, axis=0)

    gt_positions = residuals["gt_q_px_xy"][selected_residual_rows, anchor:]
    gt_velocities = residuals["gt_v_px_xy"][selected_residual_rows, anchor:]
    posterior_positions = np.concatenate(
        posterior_position_chunks,
        axis=0,
    ).astype(np.float64)
    posterior_velocities = np.concatenate(
        posterior_velocity_chunks,
        axis=0,
    ).astype(np.float64)
    saved_posterior_position = residuals["posterior_q_px_xy"][
        selected_residual_rows, anchor
    ].astype(np.float64)
    saved_prior_position = residuals["pred_q_px_xy"][
        selected_residual_rows, anchor
    ].astype(np.float64)
    baseline_index = scales.index(1.0)
    baseline_position = positions[baseline_index, :, 0].astype(np.float64)
    baseline_velocity = velocities[baseline_index, :, 0].astype(np.float64)
    fresh_saved_posterior_rmse = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (posterior_positions - saved_posterior_position) ** 2,
                    axis=-1,
                )
            )
        )
    )
    fresh_saved_prior_rmse = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (baseline_position - saved_prior_position) ** 2,
                    axis=-1,
                )
            )
        )
    )
    for scale_index, scale in enumerate(scales):
        expected_position = posterior_positions + float(scale) * (
            baseline_position - posterior_positions
        )
        expected_velocity = posterior_velocities + float(scale) * (
            baseline_velocity - posterior_velocities
        )
        np.testing.assert_allclose(
            positions[scale_index, :, 0],
            expected_position,
            rtol=0.0,
            atol=2.0e-4,
            err_msg=f"pixel position intervention failed for alpha={scale:g}",
        )
        np.testing.assert_allclose(
            velocities[scale_index, :, 0],
            expected_velocity,
            rtol=0.0,
            atol=4.0e-4,
            err_msg=f"finite-difference intervention failed for alpha={scale:g}",
        )
    position_mse_curves = np.stack(
        [
            _per_timestep_vector_mse(values, gt_positions)
            for values in positions
        ],
        axis=0,
    )
    velocity_mse_curves = np.stack(
        [
            _per_timestep_vector_mse(values, gt_velocities)
            for values in velocities
        ],
        axis=0,
    )
    np.savez_compressed(
        output_path,
        cell=np.asarray(args.cell),
        scales=np.asarray(scales, dtype=np.float64),
        episode_indices=selected_episode_ids,
        residual_rows=selected_residual_rows,
        anchor=np.asarray(anchor, dtype=np.int64),
        comparison_steps=np.asarray(num_steps, dtype=np.int64),
        positions_px_xy=positions,
        velocities_px_xy=velocities,
        position_mse_curves=position_mse_curves,
        velocity_mse_curves=velocity_mse_curves,
        frame_mse_curves=frame_mse_curves,
        posterior_target_latent_yx=posterior_targets,
        posterior_target_px_xy=posterior_positions.astype(np.float32),
        posterior_velocity_px_xy=posterior_velocities.astype(np.float32),
        saved_posterior_target_px_xy=saved_posterior_position.astype(
            np.float32
        ),
        saved_prior_first_px_xy=saved_prior_position.astype(np.float32),
        baseline_first_latent_yx=baseline_first,
        corrected_first_latent_yx=first_internal,
    )

    episode_rows = []
    for scale_index, scale in enumerate(scales):
        for episode_row, episode in enumerate(selected_episode_ids):
            position_curve = position_mse_curves[scale_index, episode_row]
            velocity_curve = velocity_mse_curves[scale_index, episode_row]
            frame_curve = frame_mse_curves[scale_index, episode_row]
            episode_rows.append(
                {
                    "cell": args.cell,
                    "episode_index": int(episode),
                    "residual_scale": float(scale),
                    "error_reduction_factor": reduction_factor(scale),
                    "intervention_schedule": args.intervention_schedule,
                    "anchor_array_index": anchor,
                    "forecast_step": 1,
                    "num_steps": num_steps,
                    "position_mse_mean": float(position_curve.mean()),
                    "position_mse_final": float(position_curve[-1]),
                    "position_mse_auc": float(np.trapz(position_curve)),
                    "velocity_mse_mean": float(velocity_curve.mean()),
                    "velocity_mse_final": float(velocity_curve[-1]),
                    "frame_mse_mean": float(frame_curve.mean()),
                    "frame_mse_final": float(frame_curve[-1]),
                    "frame_mse_auc": float(np.trapz(frame_curve)),
                    "nonfinite_position": int(
                        not np.isfinite(
                            positions[scale_index, episode_row]
                        ).all()
                    ),
                }
            )
    _write_csv(args.output_dir / "direct_g_scaled_metrics.csv", episode_rows)

    if qualitative_frames:
        episodes = sorted(
            {
                episode
                for _, episode in qualitative_frames
            }
        )
        missing = [
            (scale, episode)
            for scale in scales
            for episode in episodes
            if (scale, episode) not in qualitative_frames
        ]
        if missing:
            raise RuntimeError(f"Missing qualitative frames: {missing[:5]}")
        frame_array = np.stack(
            [
                np.stack(
                    [
                        qualitative_frames[(scale, episode)]
                        for episode in episodes
                    ],
                    axis=0,
                )
                for scale in scales
            ],
            axis=0,
        )
        np.savez_compressed(
            args.output_dir / "direct_g_qualitative_frames.npz",
            scales=np.asarray(scales, dtype=np.float64),
            episode_indices=np.asarray(episodes, dtype=np.int64),
            frames=frame_array,
        )

    metadata = {
        "cell": args.cell,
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
        "training_dataset_root": str(
            Path(config["root"]).expanduser().resolve()
        ),
        "evaluation_dataset_root": str(evaluation_dataset_root),
        "dataset_manifest": (
            str(args.dataset_manifest)
            if args.dataset_manifest is not None
            else None
        ),
        "dataset_total_episodes": int(total_episodes),
        "num_episodes": int(selected_episode_ids.size),
        "excluded_episode_ids": sorted(excluded_episode_ids),
        "horizon": horizon,
        "cond_steps": cond_steps,
        "anchor_array_index": anchor,
        "anchor_one_based_frame": anchor + 1,
        "forecast_step": 1,
        "comparison_steps": num_steps,
        "residual_scales": scales,
        "intervention_schedule": args.intervention_schedule,
        "intervention": (
            "q_post[t] + alpha * (q_prior[t] - q_post[t]); "
            + (
                "t=first_forecast"
                if args.intervention_schedule == "first_step"
                else "every forecast t"
            )
        ),
        "alpha_zero_semantics": (
            "posterior reset on "
            + (
                "the first forecast state followed by autonomous learned "
                "rollout"
                if args.intervention_schedule == "first_step"
                else "every forecast state"
            )
        ),
        "alpha_one_semantics": "unmodified deterministic G rollout",
        "residual_input": str(args.residual_input),
        "fresh_saved_posterior_first_rmse_px": (
            fresh_saved_posterior_rmse
        ),
        "fresh_saved_prior_first_rmse_px": fresh_saved_prior_rmse,
        "output_npz": str(output_path),
    }
    _write_json(args.output_dir / "direct_g_scaled_metadata.json", metadata)
    print(f"Wrote {output_path}")
    print(f"Wrote {args.output_dir / 'direct_g_scaled_metrics.csv'}")


if __name__ == "__main__":
    main()
