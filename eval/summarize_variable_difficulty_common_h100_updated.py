#!/usr/bin/env python3
"""Build generated-only H100 plots with an updated G checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summarize_variable_difficulty_rollout import (
    CELL_LABELS,
    COHORT_LABELS,
    COLORS,
    GENERATED_COHORTS,
    _indices_for_ids,
    _load_bundle,
)


CELLS = (
    "A",
    "B",
    "G_v4_warmstart",
    "G_v4_warmstart_position_only_native_delta_prior",
)
UPDATED_CELL = "G_v4_warmstart"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--updated-eval-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--cond-steps", type=int, default=10)
    return parser.parse_args()


def _read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def _write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_bundle_from_dir(cell_dir):
    paths = {
        "frame": cell_dir / "supervised_frame_episode_metrics.npz",
        "state": cell_dir / "supervised_state_episode_metrics.npz",
        "lite": cell_dir / "rollout_lite_arrays.npz",
        "metadata": cell_dir / "metadata.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing updated G outputs:\n  " + "\n  ".join(missing))
    frame = dict(np.load(paths["frame"], allow_pickle=False))
    state = dict(np.load(paths["state"], allow_pickle=False))
    lite = dict(np.load(paths["lite"], allow_pickle=False))
    episode_ids = np.asarray(frame["episode_indices"], dtype=np.int64)
    for name, payload in (("state", state), ("lite", lite)):
        other = np.asarray(payload["episode_indices"], dtype=np.int64)
        if not np.array_equal(episode_ids, other):
            raise ValueError(f"Updated G episode ordering differs for {name}")
    metadata = _read_json(paths["metadata"])
    checkpoint = Path(metadata["checkpoint"])
    if checkpoint.parent.parent.name != "stage1":
        raise ValueError(f"Updated G checkpoint is not from Stage 1: {checkpoint}")
    return {
        "frame": frame,
        "state": state,
        "lite": lite,
        "episode_ids": episode_ids,
        "metadata": metadata,
    }


def _manifest_parent(eval_root, base):
    if base == "original_test":
        return eval_root / "original_test_h100"
    return eval_root / "generated_h960" / base


def _previous_union_oob_ids(eval_root, base):
    parent = _manifest_parent(eval_root, base)
    sources = {
        "G_v4_warmstart": parent / "paired_g_oob_filtered_manifest.json",
        "G_v4_warmstart_position_only_native_delta_prior": (
            parent / "paired_g_abs_pos_oob_filter_manifest.json"
        ),
    }
    by_cell = {}
    for cell, path in sources.items():
        payload = _read_json(path)
        by_cell[cell] = [int(value) for value in payload["removed_episode_ids"]]
    union = sorted({value for values in by_cell.values() for value in values})
    return union, by_cell


def _plot_generated_grid(curves, path, *, metric, ylabel, horizon):
    fig, axes = plt.subplots(1, len(GENERATED_COHORTS), figsize=(20, 4.8), sharex=True)
    for axis, cohort in zip(axes, GENERATED_COHORTS):
        for cell in CELLS:
            axis.plot(
                curves[(cohort, cell, metric)][:horizon],
                label=CELL_LABELS.get(cell, cell),
                color=COLORS.get(cell),
            )
        axis.axvline(10, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(COHORT_LABELS[cohort])
        axis.set_xlabel("Timestep")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=len(CELLS),
        frameon=False,
    )
    fig.suptitle(f"Variable-difficulty rollout: {ylabel}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_generated_delayed_only(curves, path, horizon):
    cohort = "generated_delayed_11_20"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for cell in CELLS:
        label = CELL_LABELS.get(cell, cell)
        color = COLORS.get(cell)
        axes[0].plot(curves[(cohort, cell, "frame_mse")][:horizon], label=label, color=color)
        axes[1].plot(curves[(cohort, cell, "position_mse")][:horizon], label=label, color=color)
    axes[0].set_title("Frame MSE")
    axes[1].set_title("Position MSE")
    for axis in axes:
        axis.axvline(10, color="#777777", linestyle=":")
        axis.set_xlabel("Timestep")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=len(CELLS),
        frameon=False,
    )
    fig.suptitle("Generated collision frames 11-20", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    args.eval_root = args.eval_root.resolve()
    args.updated_eval_root = args.updated_eval_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    curves = {}
    summary_rows = []
    manifest = {
        "filter": "paired_union_of_previous_G_and_G_absolute_position_OOB_episodes",
        "paired_across_cells": list(CELLS),
        "datasets": {},
    }

    for base in (*GENERATED_COHORTS, "original_test"):
        union_ids, by_cell = _previous_union_oob_ids(args.eval_root, base)
        manifest["datasets"][base] = {
            "removed_episode_ids": union_ids,
            "removed_by_filter_cell": by_cell,
        }
    _write_json(args.output_dir / "paired_union_oob_filter_manifest.json", manifest)

    for cohort in GENERATED_COHORTS:
        union_ids = manifest["datasets"][cohort]["removed_episode_ids"]
        for cell in CELLS:
            if cell == UPDATED_CELL:
                bundle = _load_bundle_from_dir(
                    args.updated_eval_root / "generated_h100" / cohort / cell
                )
            else:
                bundle = _load_bundle(args.eval_root, cohort, cell)
            if bundle["frame"]["mse"].shape[1] < args.horizon:
                raise ValueError(f"{cohort}/{cell} is shorter than {args.horizon}")
            keep_ids = bundle["episode_ids"][
                ~np.isin(bundle["episode_ids"], union_ids)
            ]
            indices = _indices_for_ids(bundle["episode_ids"], keep_ids)
            frame = bundle["frame"]
            state = bundle["state"]
            frame_mse = np.asarray(frame["mse"][indices, : args.horizon], dtype=np.float64)
            position_mse = np.asarray(
                state["position_mse"][indices, : args.horizon], dtype=np.float64
            )
            curves[(cohort, cell, "frame_mse")] = np.nanmean(frame_mse, axis=0)
            curves[(cohort, cell, "position_mse")] = np.nanmean(position_mse, axis=0)
            prediction = slice(args.cond_steps, args.horizon)
            summary_rows.append(
                {
                    "cohort": cohort,
                    "cell": cell,
                    "episodes": int(len(indices)),
                    "removed_episode_ids": ",".join(map(str, union_ids)),
                    "mean_frame_mse": float(np.nanmean(frame_mse[:, prediction])),
                    "final_frame_mse": float(np.nanmean(frame_mse[:, -1])),
                    "mean_position_mse_px2": float(
                        np.nanmean(position_mse[:, prediction])
                    ),
                    "final_position_mse_px2": float(np.nanmean(position_mse[:, -1])),
                    "checkpoint": bundle["metadata"]["checkpoint"],
                    "checkpoint_epoch": bundle["metadata"].get("checkpoint_epoch"),
                }
            )

    _write_csv(args.output_dir / "variable_difficulty_summary.csv", summary_rows)
    _plot_generated_grid(
        curves,
        args.output_dir / "model_by_difficulty_frame_metrics.png",
        metric="frame_mse",
        ylabel="Frame MSE",
        horizon=args.horizon,
    )
    _plot_generated_grid(
        curves,
        args.output_dir / "model_by_difficulty_position_metrics.png",
        metric="position_mse",
        ylabel="Position MSE (px^2)",
        horizon=args.horizon,
    )
    _plot_generated_delayed_only(
        curves,
        args.output_dir / "generated_vs_original_delayed_error.png",
        args.horizon,
    )

    lines = [
        "# Updated Common-H100 Variable-Difficulty Evaluation",
        "",
        "The four displayed panels contain only generated datasets. Original-test cohorts are omitted from the plots. OOB exclusions are the paired union of IDs previously detected for G and G absolute position.",
        "",
        "| Dataset | Removed IDs |",
        "|---|---|",
    ]
    for base, payload in manifest["datasets"].items():
        values = payload["removed_episode_ids"]
        lines.append(f"| {base} | {', '.join(map(str, values)) or 'None'} |")
    (args.output_dir / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote updated common-H100 outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
