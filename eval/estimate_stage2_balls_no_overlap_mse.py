#!/usr/bin/env python3
"""Estimate frame MSE when dynamic objects occupy disjoint image regions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Per-episode statistics; defaults beside --output-json.",
    )
    parser.add_argument(
        "--separation-margin-px",
        type=float,
        default=1.0,
        help="Extra center-distance margin beyond the sum of disk radii.",
    )
    parser.add_argument(
        "--max-pairs-per-episode",
        type=int,
        default=512,
        help="Uniformly sample at most this many qualifying pairs per episode.",
    )
    parser.add_argument("--pair-block-size", type=int, default=64)
    parser.add_argument("--frame-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional development cap; omitted for the full dataset estimate.",
    )
    return parser.parse_args()


def _qualifying_pairs(positions, radii, *, margin_px, block_size):
    positions = np.asarray(positions, dtype=np.float32)
    radii = np.asarray(radii, dtype=np.float32)
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError(f"expected positions [T,N,2], got {positions.shape}")
    if radii.shape != positions.shape[:2]:
        raise ValueError(
            f"radii must have shape {positions.shape[:2]}, got {radii.shape}"
        )

    timesteps = positions.shape[0]
    right_times = np.arange(timesteps, dtype=np.int64)[None, :]
    left_chunks = []
    right_chunks = []
    for start in range(0, timesteps, int(block_size)):
        end = min(start + int(block_size), timesteps)
        left_positions = positions[start:end]
        distances = np.linalg.norm(
            left_positions[:, None, :, None, :]
            - positions[None, :, None, :, :],
            axis=-1,
        )
        required = (
            radii[start:end, None, :, None]
            + radii[None, :, None, :]
            + float(margin_px)
        )
        qualifies = (distances >= required).all(axis=(2, 3))

        # Keep each unordered frame pair exactly once.
        left_times = np.arange(start, end, dtype=np.int64)[:, None]
        qualifies &= right_times > left_times
        left_index, right_index = np.nonzero(qualifies)
        if left_index.size:
            left_chunks.append(left_index.astype(np.int64) + start)
            right_chunks.append(right_index.astype(np.int64))

    if not left_chunks:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty
    return np.concatenate(left_chunks), np.concatenate(right_chunks)


def _pair_mse(images, left, right, *, batch_size):
    values = []
    for start in range(0, len(left), int(batch_size)):
        end = min(start + int(batch_size), len(left))
        x = np.asarray(images[left[start:end]], dtype=np.float32) / 255.0
        y = np.asarray(images[right[start:end]], dtype=np.float32) / 255.0
        values.append(np.mean((x - y) ** 2, axis=(1, 2, 3)))
    if not values:
        return np.empty((0,), dtype=np.float64)
    return np.concatenate(values).astype(np.float64, copy=False)


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["episode_index"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.max_pairs_per_episode <= 0:
        raise ValueError("--max-pairs-per-episode must be positive")
    if args.pair_block_size <= 0 or args.frame_batch_size <= 0:
        raise ValueError("block and batch sizes must be positive")
    if args.separation_margin_px < 0:
        raise ValueError("--separation-margin-px must be non-negative")

    dataset = args.dataset.expanduser().resolve()
    output_json = args.output_json.expanduser().resolve()
    output_csv = (
        args.output_csv.expanduser().resolve()
        if args.output_csv is not None
        else output_json.with_name(f"{output_json.stem}_episodes.csv")
    )
    rng = np.random.default_rng(int(args.seed))
    episode_rows = []
    episode_means = []
    pooled_values = []

    with h5py.File(dataset, "r") as handle:
        required_keys = {"imgs", "positions", "sizes"}
        missing = sorted(required_keys.difference(handle.keys()))
        if missing:
            raise KeyError(f"dataset is missing required arrays: {missing}")
        images = handle["imgs"]
        positions = handle["positions"]
        sizes = handle["sizes"]
        if images.shape[:2] != positions.shape[:2]:
            raise ValueError("imgs and positions must share episode/time dimensions")
        if sizes.shape != positions.shape[:-1]:
            raise ValueError("sizes must have shape [E,T,N]")

        total_episodes = int(images.shape[0])
        episodes = total_episodes
        if args.max_episodes is not None:
            episodes = min(total_episodes, int(args.max_episodes))
        for episode in range(episodes):
            left, right = _qualifying_pairs(
                positions[episode],
                np.asarray(sizes[episode], dtype=np.float32) / 2.0,
                margin_px=args.separation_margin_px,
                block_size=args.pair_block_size,
            )
            qualifying_count = int(len(left))
            if qualifying_count > args.max_pairs_per_episode:
                chosen = rng.choice(
                    qualifying_count,
                    size=int(args.max_pairs_per_episode),
                    replace=False,
                )
                left = left[chosen]
                right = right[chosen]
            values = _pair_mse(
                images[episode],
                left,
                right,
                batch_size=args.frame_batch_size,
            )
            row = {
                "episode_index": int(episode),
                "qualifying_pair_count": qualifying_count,
                "sampled_pair_count": int(values.size),
                "mean_mse": float(values.mean()) if values.size else math.nan,
                "std_mse": (
                    float(values.std(ddof=1)) if values.size > 1 else math.nan
                ),
                "median_mse": (
                    float(np.median(values)) if values.size else math.nan
                ),
            }
            episode_rows.append(row)
            if values.size:
                episode_means.append(float(values.mean()))
                pooled_values.append(values)
            print(
                f"episode {episode + 1}/{episodes}: "
                f"qualifying={qualifying_count}, sampled={values.size}"
            )

        image_size = int(handle.attrs.get("image_size", images.shape[2]))
        split = str(handle.attrs.get("split", "unknown"))
        coordinate_transform = str(
            handle.attrs.get("coordinate_transform", "unknown")
        )

    if not pooled_values:
        raise RuntimeError("No geometrically disjoint frame pairs were found")
    episode_means_array = np.asarray(episode_means, dtype=np.float64)
    pooled = np.concatenate(pooled_values)
    quantile_levels = [0.05, 0.25, 0.5, 0.75, 0.95]
    quantiles = np.quantile(pooled, quantile_levels)
    mean_mse = float(episode_means_array.mean())
    episode_std = (
        float(episode_means_array.std(ddof=1))
        if episode_means_array.size > 1
        else math.nan
    )
    result = {
        "schema_version": 1,
        "metric": "normalized_rgb_mse",
        "reference_name": "GT dynamic-object no-overlap",
        "plot_label": f"GT no-overlap reference (MSE = {mean_mse:.4f})",
        "mean_mse": mean_mse,
        "episode_std_mse": episode_std,
        "episode_sem_mse": (
            episode_std / math.sqrt(episode_means_array.size)
            if episode_means_array.size > 1
            else math.nan
        ),
        "pooled_mean_mse": float(pooled.mean()),
        "pooled_std_mse": float(pooled.std(ddof=1)),
        "pooled_quantiles": {
            f"q{int(level * 100):02d}": float(value)
            for level, value in zip(quantile_levels, quantiles)
        },
        "dataset": str(dataset),
        "split": split,
        "image_size": image_size,
        "coordinate_transform": coordinate_transform,
        "total_episodes": total_episodes,
        "evaluated_episodes": int(len(episode_rows)),
        "episodes_with_qualifying_pairs": int(episode_means_array.size),
        "sampled_pair_count": int(pooled.size),
        "qualifying_pair_count": int(
            sum(row["qualifying_pair_count"] for row in episode_rows)
        ),
        "seed": int(args.seed),
        "max_pairs_per_episode": int(args.max_pairs_per_episode),
        "criterion": {
            "description": (
                "Within-episode frame pairs only. Every dynamic disk in one "
                "frame must be separated from every dynamic disk in the paired "
                "frame by at least the sum of their radii plus the margin."
            ),
            "size_interpretation": "stored sizes are pixel diameters",
            "separation_margin_px": float(args.separation_margin_px),
            "unique_unordered_pairs": True,
        },
        "aggregation": {
            "mean_mse": (
                "mean of per-episode MSE means, so episodes receive equal weight"
            ),
            "pooled_statistics": "all sampled qualifying frame pairs",
        },
        "episode_statistics_csv": str(output_csv),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w") as handle:
        json.dump(result, handle, indent=2, allow_nan=True)
    _write_csv(output_csv, episode_rows)
    print(f"Wrote {output_json}")
    print(f"Wrote {output_csv}")
    print(
        f"Episode-balanced no-overlap MSE: {mean_mse:.8f} "
        f"(episodes={episode_means_array.size}, pairs={pooled.size})"
    )


if __name__ == "__main__":
    main()
