#!/usr/bin/env python3
"""Render compact examples from eval_ab_prior_rollout rollout_arrays.npz."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    f"/tmp/matplotlib-{os.environ.get('USER', 'ddlp')}",
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _parse_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def _to_image(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame, dtype=np.float32)
    if frame.ndim != 3:
        raise ValueError(f"Expected [C,H,W] frame, got {frame.shape}")
    frame = np.moveaxis(frame, 0, -1)
    return np.clip(frame, 0.0, 1.0)


def _render_frame_sheet(arrays, episode: int, timesteps: list[int], output: Path, dpi: int):
    pred = arrays["pred_frames"]
    gt = arrays["gt_frames"]
    max_t = pred.shape[1] - 1
    ts = [min(max(t, 0), max_t) for t in timesteps]

    fig, axes = plt.subplots(3, len(ts), figsize=(2.2 * len(ts), 6.0), squeeze=False)
    for col, t in enumerate(ts):
        gt_img = _to_image(gt[episode, t])
        pred_img = _to_image(pred[episode, t])
        err_img = np.clip(np.abs(pred_img - gt_img) * 4.0, 0.0, 1.0)
        for row, image, title in [
            (0, gt_img, f"GT t={t}"),
            (1, pred_img, f"Pred t={t}"),
            (2, err_img, f"|err| x4 t={t}"),
        ]:
            axes[row, col].imshow(image)
            axes[row, col].set_title(title, fontsize=9)
            axes[row, col].axis("off")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def _render_trajectory_overlay(arrays, episode: int, output: Path, dpi: int):
    pred_all = arrays["pred_q_all_px_xy"]
    gt = arrays["gt_pos_px_xy"]
    active_ids = arrays["active_slot_ids"][episode].astype(np.int64)
    pred = pred_all[episode, :, active_ids, :]
    gt_ep = gt[episode]
    image_size = float(max(gt_ep.max(initial=0.0), pred.max(initial=0.0), 64.0))
    if "gt_frames" in arrays:
        image_size = float(arrays["gt_frames"].shape[-1])

    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    n_obj = min(pred.shape[1], gt_ep.shape[1])
    for obj in range(n_obj):
        color = colors[obj % len(colors)]
        ax.plot(gt_ep[:, obj, 0], gt_ep[:, obj, 1], "-", color=color, linewidth=2.0, label=f"GT obj {obj}")
        ax.plot(pred[:, obj, 0], pred[:, obj, 1], "--", color=color, linewidth=2.0, label=f"Pred slot {active_ids[obj]}")
        ax.scatter(gt_ep[0, obj, 0], gt_ep[0, obj, 1], color=color, marker="o", s=30)
        ax.scatter(pred[-1, obj, 0], pred[-1, obj, 1], color=color, marker="x", s=45)
    ax.set_xlim(0, image_size)
    ax.set_ylim(image_size, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_title(f"Episode {episode}: GT trajectories vs selected predicted slots")
    ax.set_xlabel("x px")
    ax.set_ylabel("y px")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", default="0")
    parser.add_argument("--timesteps", default="0,10,20,40,60,80,99")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()

    arrays = np.load(args.arrays)
    episodes = _parse_ints(args.episodes)
    timesteps = _parse_ints(args.timesteps)
    for episode in episodes:
        _render_frame_sheet(
            arrays,
            episode,
            timesteps,
            args.output_dir / f"episode_{episode:03d}_frames.png",
            args.dpi,
        )
        _render_trajectory_overlay(
            arrays,
            episode,
            args.output_dir / f"episode_{episode:03d}_trajectories.png",
            args.dpi,
        )
    print(f"Wrote examples to {args.output_dir}")


if __name__ == "__main__":
    main()
