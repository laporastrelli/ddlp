#!/usr/bin/env python3
"""Evaluate cells A/B on full prior-rollout video prediction.

This script separates:

1. supervised frame-space metrics,
2. supervised object-state metrics using a fixed active-slot rule, and
3. unsupervised physics-plausibility metrics computed only from generated
   latent trajectories.

Active slots are chosen without GT from the conditioning window using
alpha-mass plus spatial diversity/NMS.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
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
    parser.add_argument("--stage", default="stage1")
    parser.add_argument(
        "--checkpoint",
        default="last",
        help="'last', 'best_lpips', 'best', or a direct checkpoint filename/path.",
    )
    parser.add_argument("--split", default="valid", choices=["valid", "val", "test", "train"])
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--n-active", type=int, default=3)
    parser.add_argument("--slot-nms-distance-px", type=float, default=8.0)
    parser.add_argument("--radius-px", type=float, default=4.0)
    parser.add_argument("--contact-margin-px", type=float, default=1.0)
    parser.add_argument("--metric-batch-size", type=int, default=32)
    parser.add_argument("--skip-perceptual", action="store_true")
    parser.add_argument("--no-save-arrays", action="store_true")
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
        "last": ["stage1_native_last.pth", "stage2_rollout_last.pth"],
        "best": ["stage1_native_best.pth", "stage2_rollout_best.pth"],
        "best_lpips": ["stage1_native_best_lpips.pth"],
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


def _validation_horizon(config, split, requested_horizon):
    split_name = "val" if split == "valid" else split
    split_path = Path(config["root"]) / f"{split_name}.hdf5"
    if not split_path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {split_path}")
    with h5py.File(str(split_path), "r") as handle:
        available = int(handle["imgs"].shape[1])
        episodes = int(handle["imgs"].shape[0])
    horizon = available if requested_horizon is None else int(requested_horizon)
    if horizon <= 0 or horizon > available:
        raise ValueError(f"Invalid horizon {horizon}; available={available}")
    return horizon, available, episodes, split_path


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


def _collect_cell_rollout(
    *,
    cell,
    args,
    build_model,
    load_checkpoint,
    get_video_dataset,
    slot_selection,
):
    run_dir = args.run_root / cell / "seed_0" / args.stage
    config = _load_config(run_dir)
    checkpoint_path = _resolve_checkpoint(run_dir, args.checkpoint)
    horizon, available_horizon, split_episodes, split_path = _validation_horizon(
        config,
        args.split,
        args.horizon,
    )
    cond_steps = int(args.cond_steps)
    if not 0 < cond_steps < horizon:
        raise ValueError(
            f"cond_steps must be between 1 and horizon-1; got {cond_steps}, horizon={horizon}"
        )

    dataset = get_video_dataset(
        config["ds"],
        config["root"],
        seq_len=horizon,
        mode=args.split,
        image_size=config["image_size"],
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    if args.max_episodes is not None:
        dataset = Subset(dataset, range(min(int(args.max_episodes), len(dataset))))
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
    model.eval()
    model.requires_grad_(False)

    print(f"\n=== cell {cell} ===")
    print(f"run:        {run_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"epoch:      {_checkpoint_epoch(checkpoint)}")
    print(f"split:      {split_path}")
    print(f"episodes:   {len(dataset)} / {split_episodes}")
    print(f"horizon:    {horizon} / {available_horizon}")
    print(f"cond_steps: {cond_steps}")
    print(f"device:     {device}")

    if args.dry_run:
        return {
            "cell": cell,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": _checkpoint_epoch(checkpoint),
            "dry_run": True,
        }

    pred_frames = []
    gt_frames = []
    pred_q_all_latent = []
    pred_q_all_px = []
    gt_pos = []
    active_ids = []
    alpha_scores = []
    alpha_reference_positions = []
    min_selected_distance = []
    cond_alpha_mass = []

    image_size = int(config["image_size"])
    kp_range = tuple(config.get("kp_range", [-1, 1]))
    num_static_frames = int(config.get("num_static_frames", min(4, cond_steps)))

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc=f"cell {cell}", unit="batch"):
            video = batch[0][:, :horizon].to(device, non_blocking=True)
            gt_xy = np.asarray(batch[1][:, :horizon, : args.n_active], dtype=np.float32)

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
            )
            rollout = rollout.clamp(0.0, 1.0)
            q_latent = z_out["z_pos"].detach().cpu().numpy().astype(np.float32)
            q_px = slot_selection.latent_yx_to_pixel_xy(
                q_latent,
                image_size=image_size,
                kp_range=kp_range,
            )

            pred_frames.append(rollout.detach().cpu().numpy().astype(np.float16))
            gt_frames.append(video.detach().cpu().numpy().astype(np.float16))
            pred_q_all_latent.append(q_latent)
            pred_q_all_px.append(q_px)
            gt_pos.append(gt_xy)
            active_ids.append(selection.active_slot_ids)
            alpha_scores.append(selection.scores)
            alpha_reference_positions.append(selection.reference_positions_px)
            min_selected_distance.append(selection.min_selected_distance_px)
            cond_alpha_mass.append(alpha_mass.astype(np.float32))

            del video, cond, cond_out, alpha, rollout, z_out
            if device.type == "cuda":
                torch.cuda.empty_cache()

    arrays = {
        "pred_frames": np.concatenate(pred_frames, axis=0),
        "gt_frames": np.concatenate(gt_frames, axis=0),
        "pred_q_all_latent_yx": np.concatenate(pred_q_all_latent, axis=0),
        "pred_q_all_px_xy": np.concatenate(pred_q_all_px, axis=0),
        "gt_pos_px_xy": np.concatenate(gt_pos, axis=0),
        "active_slot_ids": np.concatenate(active_ids, axis=0),
        "active_slot_scores": np.concatenate(alpha_scores, axis=0),
        "active_slot_reference_positions_px_xy": np.concatenate(alpha_reference_positions, axis=0),
        "min_selected_distance_px": np.concatenate(min_selected_distance, axis=0),
        "conditioning_alpha_mass": np.concatenate(cond_alpha_mass, axis=0),
    }
    metadata = {
        "cell": cell,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": _checkpoint_epoch(checkpoint),
        "split": args.split,
        "split_path": str(split_path),
        "num_episodes": int(arrays["pred_frames"].shape[0]),
        "horizon": int(horizon),
        "available_horizon": int(available_horizon),
        "cond_steps": int(cond_steps),
        "n_active": int(args.n_active),
        "n_kp_enc": int(config["n_kp_enc"]),
        "slot_selection": {
            "score": "conditioning_alpha_mass",
            "selection_window": int(cond_steps),
            "min_distance_px": float(args.slot_nms_distance_px),
        },
        "image_size": int(image_size),
        "kp_range": list(kp_range),
        "radius_px": float(args.radius_px),
        "contact_margin_px": float(args.contact_margin_px),
    }
    return config, arrays, metadata


def _compute_and_write_metrics(cell_dir, arrays, metadata, args):
    from eval.metrics.frame_space import compute_frame_metrics
    from eval.metrics.physics_unsupervised import compute_unsupervised_physics_metrics
    from eval.metrics.slot_selection import best3_oracle_upper_bound, gather_active_slots
    from eval.metrics.supervised_state import compute_supervised_state_metrics

    active_q = gather_active_slots(
        arrays["pred_q_all_px_xy"],
        arrays["active_slot_ids"],
    )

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
    physics_rows, physics_summary = compute_unsupervised_physics_metrics(
        active_q,
        radius_px=float(args.radius_px),
        image_size=int(metadata["image_size"]),
        contact_margin_px=float(args.contact_margin_px),
    )
    oracle_summary = best3_oracle_upper_bound(
        arrays["pred_q_all_px_xy"],
        arrays["gt_pos_px_xy"],
    )
    slot_summary = {
        "selection_rule": "conditioning alpha mass + greedy spatial diversity/NMS",
        "selection_window": int(metadata["cond_steps"]),
        "nms_distance_px": float(args.slot_nms_distance_px),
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
    _write_json(cell_dir / "slot_selection_summary.json", slot_summary)

    combined = {
        "metadata": metadata,
        "frame": frame_summary,
        "supervised_state": state_summary,
        "physics_unsupervised": physics_summary,
        "slot_selection": slot_summary,
    }
    _write_json(cell_dir / "rollout_eval_summary.json", combined)
    return combined


def main():
    args = parse_args()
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
        config, arrays, metadata = result
        cell_dir = args.output_dir / cell
        cell_dir.mkdir(parents=True, exist_ok=True)
        _write_json(cell_dir / "metadata.json", metadata)
        if not args.no_save_arrays:
            np.savez_compressed(cell_dir / "rollout_arrays.npz", **arrays)
        summary = _compute_and_write_metrics(cell_dir, arrays, metadata, args)
        all_summaries[cell] = summary
        print(
            f"cell {cell}: pred MSE={summary['frame']['mean_mse_prediction']:.6f}, "
            f"state DE={summary['supervised_state']['position_de_mean']:.3f}px, "
            f"physics off-contact impulse={summary['physics_unsupervised']['off_contact_impulse_ratio']:.3f}"
        )

    _write_json(args.output_dir / "all_rollout_eval_summaries.json", all_summaries)
    print(f"\nWrote evaluation outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
