#!/usr/bin/env python3
"""Summarize fixed-checkpoint rollouts across collision-difficulty cohorts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


GENERATED_COHORTS = (
    "easy_structured",
    "structured_parallel_staggered",
    "structured_crossing_collision_free",
    "generated_not_delayed_le10",
    "controlled_medium_speed3_tilted",
    "controlled_parallel_staggered_50_70",
    "controlled_crossing_50_70",
    "generated_delayed_11_20",
)
ORIGINAL_COHORTS = (
    "original_test_not_delayed_le10",
    "original_test_delayed_11_30",
)
COHORTS = GENERATED_COHORTS + ORIGINAL_COHORTS
COHORT_LABELS = {
    "easy_structured": "Easy structured (no collisions)",
    "structured_parallel_staggered": "Staggered parallel (no collisions)",
    "structured_crossing_collision_free": "Crossing paths (no collisions)",
    "generated_not_delayed_le10": "Generated collision frames 1-10",
    "generated_delayed_11_20": "Generated collision frames 11-20",
    "controlled_medium_speed3_tilted": "Controlled collision frames 50-70",
    "controlled_parallel_staggered_50_70": (
        "Staggered parallel collision frames 50-70"
    ),
    "controlled_crossing_50_70": "Crossing-path collision frames 50-70",
    "original_test_not_delayed_le10": "Original collision frames 1-10",
    "original_test_delayed_11_30": "Original collision frames 11-30",
}
CELL_LABELS = {
    "A": "A",
    "B": "B",
    "G_v4_warmstart": "G",
    "G_v4_warmstart_position_only_native_delta_prior": "G absolute position",
}
COLORS = {
    "A": "#2673b8",
    "B": "#d55e00",
    "G_v4_warmstart": "#169c62",
    "G_v4_warmstart_position_only_native_delta_prior": "#8b5fbf",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--generated-data-root", type=Path, required=True)
    parser.add_argument("--original-data-root", type=Path, required=True)
    parser.add_argument(
        "--cells",
        nargs="+",
        default=list(CELL_LABELS),
    )
    parser.add_argument(
        "--oob-filter-cell",
        default="G_v4_warmstart_position_only_native_delta_prior",
    )
    parser.add_argument(
        "--filtered-output-only",
        action="store_true",
        help=(
            "Write only outputs associated with the selected paired OOB filter. "
            "This preserves existing unfiltered and other-filter summaries."
        ),
    )
    parser.add_argument("--oob-penetration-margin-px", type=float, default=0.5)
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--common-horizon", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260802)
    return parser.parse_args()


def _write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _oob_filter_view_name(cell):
    known = {
        "G_v4_warmstart": "g_oob_filtered",
        "G_v4_warmstart_position_only_native_delta_prior": (
            "g_abs_pos_oob_filtered"
        ),
    }
    if cell in known:
        return known[cell]
    slug = re.sub(r"[^a-z0-9]+", "_", str(cell).lower()).strip("_")
    return f"{slug}_oob_filtered"


def _read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _cell_dir(eval_root, cohort, cell):
    if cohort in GENERATED_COHORTS:
        return eval_root / "generated_h960" / cohort / cell
    return eval_root / "original_test_h100" / cell


def _load_bundle(eval_root, cohort, cell):
    cell_dir = _cell_dir(eval_root, cohort, cell)
    required = {
        "frame": cell_dir / "supervised_frame_episode_metrics.npz",
        "state": cell_dir / "supervised_state_episode_metrics.npz",
        "lite": cell_dir / "rollout_lite_arrays.npz",
        "metadata": cell_dir / "metadata.json",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing evaluation outputs:\n  " + "\n  ".join(missing))
    frame = dict(np.load(required["frame"], allow_pickle=False))
    state = dict(np.load(required["state"], allow_pickle=False))
    lite = dict(np.load(required["lite"], allow_pickle=False))
    episode_ids = np.asarray(frame["episode_indices"], dtype=np.int64)
    for payload_name, payload in (("state", state), ("lite", lite)):
        other = np.asarray(payload["episode_indices"], dtype=np.int64)
        if not np.array_equal(episode_ids, other):
            raise ValueError(f"Episode ordering differs between frame and {payload_name}")
    active = np.stack(
        [
            lite["pred_q_all_px_xy"][episode][
                :, lite["active_slot_ids"][episode], :
            ]
            for episode in range(len(episode_ids))
        ],
        axis=0,
    )
    expected_active_shape = (
        len(episode_ids),
        lite["pred_q_all_px_xy"].shape[1],
        lite["active_slot_ids"].shape[1],
        2,
    )
    if active.shape != expected_active_shape:
        raise ValueError(
            f"Active-position gather produced {active.shape}, expected "
            f"{expected_active_shape}"
        )
    return {
        "frame": frame,
        "state": state,
        "lite": lite,
        "active_q": active,
        "episode_ids": episode_ids,
        "metadata": _read_json(required["metadata"]),
    }


def _cohort_ids(eval_root, cohort, all_ids):
    if cohort in GENERATED_COHORTS:
        return np.asarray(all_ids, dtype=np.int64)
    path = eval_root / "original_test_h100" / "cohorts" / f"{cohort}.json"
    payload = _read_json(path)
    return np.asarray(payload["episode_ids"], dtype=np.int64)


def _indices_for_ids(all_ids, selected_ids):
    lookup = {int(value): index for index, value in enumerate(all_ids)}
    missing = [int(value) for value in selected_ids if int(value) not in lookup]
    if missing:
        raise ValueError(f"Cohort references absent episode IDs: {missing[:5]}")
    return np.asarray([lookup[int(value)] for value in selected_ids], dtype=np.int64)


def _oob_ids(bundle, margin):
    metadata = bundle["metadata"]
    radius = float(metadata.get("radius_px", 4.0))
    image_size = int(metadata.get("image_size", 64))
    lo = radius - float(margin)
    hi = image_size - 1.0 - radius + float(margin)
    q = bundle["active_q"]
    oob = (
        (q[..., 0] < lo)
        | (q[..., 0] > hi)
        | (q[..., 1] < lo)
        | (q[..., 1] > hi)
        | ~np.isfinite(q).all(axis=-1)
    )
    return bundle["episode_ids"][oob.any(axis=(1, 2))]


def _mean(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(values)) if values.size else math.nan


def _aggregate(bundle, indices, start, stop):
    frame = bundle["frame"]
    state = bundle["state"]
    stop = min(int(stop), int(frame["mse"].shape[1]))
    q = bundle["active_q"][indices, :stop]
    finite_episode = np.isfinite(q).all(axis=(1, 2, 3))
    row = {
        "episodes": int(len(indices)),
        "finite_episodes": int(finite_episode.sum()),
        "start_timestep": int(start),
        "stop_timestep_exclusive": int(stop),
        "mean_frame_mse": _mean(frame["mse"][indices, start:stop]),
        "final_frame_mse": _mean(frame["mse"][indices, stop - 1]),
        "mean_position_de_px": _mean(state["position_de"][indices, start:stop]),
        "final_position_de_px": _mean(state["position_de"][indices, stop - 1]),
        "mean_position_mse_px2": _mean(state["position_mse"][indices, start:stop]),
        "final_position_mse_px2": _mean(state["position_mse"][indices, stop - 1]),
        "mean_velocity_mse": _mean(state["velocity_mse"][indices, start:stop]),
    }
    if "ssim" in frame:
        row["mean_ssim"] = _mean(frame["ssim"][indices, start:stop])
        row["final_ssim"] = _mean(frame["ssim"][indices, stop - 1])
    if "lpips" in frame:
        row["mean_lpips"] = _mean(frame["lpips"][indices, start:stop])
        row["final_lpips"] = _mean(frame["lpips"][indices, stop - 1])
    return row


def _load_events(args, cohort):
    if cohort in GENERATED_COHORTS:
        path = args.generated_data_root / cohort / "test.hdf5"
        with h5py.File(path, "r") as handle:
            return {
                "episode_ids": np.arange(handle["imgs"].shape[0], dtype=np.int64),
                "pair": np.asarray(handle["object_collision_pair_by_transition"]),
                "object": np.asarray(handle["object_collision_by_transition"]),
                "wall": np.asarray(handle["wall_bounce_by_transition"]),
                "gt_positions": np.asarray(handle["positions"]),
            }
    path = (
        args.eval_root
        / "original_test_h100"
        / "cohorts"
        / "original_test_collision_events.npz"
    )
    payload = np.load(path, allow_pickle=False)
    with h5py.File(args.original_data_root / "test.hdf5", "r") as handle:
        gt_positions = np.asarray(handle["positions"])
    return {
        "episode_ids": np.asarray(payload["episode_indices"], dtype=np.int64),
        "pair": np.asarray(payload["object_collision_pair_by_transition"]),
        "object": np.asarray(payload["object_collision_by_transition"]),
        "wall": np.asarray(payload["wall_bounce_by_transition"]),
        "gt_positions": gt_positions,
    }


def _first_event_frame(pair_events, *, minimum_frame):
    any_event = np.asarray(pair_events).any(axis=(2, 3))
    output = np.full(any_event.shape[0], -1, dtype=np.int64)
    for episode in range(any_event.shape[0]):
        transitions = np.flatnonzero(any_event[episode])
        frames = transitions + 1
        frames = frames[frames >= int(minimum_frame)]
        if frames.size:
            output[episode] = int(frames[0])
    return output


def _predicted_first_contact(active_q, *, minimum_frame, radius_px=8.0):
    q = np.asarray(active_q, dtype=np.float32)
    distance = np.linalg.norm(q[:, :, :, None] - q[:, :, None, :], axis=-1)
    diagonal = np.eye(q.shape[2], dtype=bool)[None, None]
    contact = np.where(diagonal, False, distance < 2.0 * float(radius_px)).any(
        axis=(2, 3)
    )
    output = np.full(q.shape[0], -1, dtype=np.int64)
    for episode in range(q.shape[0]):
        frames = np.flatnonzero(contact[episode])
        frames = frames[frames >= int(minimum_frame)]
        if frames.size:
            output[episode] = int(frames[0])
    return output


def _bootstrap_interval(values, rng, samples):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return math.nan, math.nan, math.nan
    draws = rng.integers(0, len(values), size=(int(samples), len(values)))
    estimates = values[draws].mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def _bootstrap_independent_difference(
    left,
    right,
    rng,
    samples,
    *,
    left_draw_size=None,
):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if not len(left) or not len(right):
        return math.nan, math.nan, math.nan
    left_size = len(left) if left_draw_size is None else int(left_draw_size)
    left_draws = rng.integers(0, len(left), size=(int(samples), left_size))
    right_draws = rng.integers(0, len(right), size=(int(samples), len(right)))
    estimates = right[right_draws].mean(axis=1) - left[left_draws].mean(axis=1)
    return (
        float(right.mean() - left.mean()),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def _plot_cohort_grid(curves, path, *, metric, ylabel, cells, horizon):
    fig, axes = plt.subplots(2, 5, figsize=(25, 8), sharex=True)
    for axis, cohort in zip(axes.flat, COHORTS):
        for cell in cells:
            values = curves[(cohort, cell, metric)][:horizon]
            axis.plot(values, label=CELL_LABELS.get(cell, cell), color=COLORS.get(cell))
        axis.axvline(10, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(COHORT_LABELS[cohort])
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel(ylabel)
    axes[1, 0].set_ylabel(ylabel)
    for axis in axes[1]:
        axis.set_xlabel("Timestep")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(cells),
        frameon=False,
    )
    fig.suptitle(f"Variable-difficulty rollout: {ylabel}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_extended(curves, path, *, metric, ylabel, cells):
    fig, axes = plt.subplots(2, 4, figsize=(21, 8), sharex=True)
    for axis, cohort in zip(axes.flat, GENERATED_COHORTS):
        for cell in cells:
            axis.plot(
                curves[(cohort, cell, metric)],
                label=CELL_LABELS.get(cell, cell),
                color=COLORS.get(cell),
            )
        axis.axvline(10, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(COHORT_LABELS[cohort])
        axis.grid(alpha=0.2)
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel)
    for axis in axes[-1]:
        axis.set_xlabel("Timestep")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(cells),
        frameon=False,
    )
    fig.suptitle(f"Extended 960-frame rollout: {ylabel}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_two_cohort_comparison(
    curves,
    path,
    *,
    cohorts,
    cells,
    horizon,
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    styles = ("-", "--")
    for cell in cells:
        for cohort, style in zip(cohorts, styles):
            label = f"{CELL_LABELS.get(cell, cell)}: {COHORT_LABELS[cohort]}"
            axes[0].plot(
                curves[(cohort, cell, "frame_mse")][:horizon],
                style,
                color=COLORS.get(cell),
                label=label,
            )
            axes[1].plot(
                curves[(cohort, cell, "position_mse")][:horizon],
                style,
                color=COLORS.get(cell),
                label=label,
            )
    axes[0].set_title("Frame MSE")
    axes[1].set_title("Position MSE")
    for axis in axes:
        axis.axvline(10, color="#777777", linestyle=":")
        axis.set_xlabel("Timestep")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.79))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_filtered_outputs(
    *,
    args,
    out_common,
    out_extended,
    filter_view,
    filtered_curves,
    filtered_summary_rows,
    filtered_extended_rows,
    oob_by_base,
):
    common_stem = f"variable_difficulty_summary_{filter_view}"
    _write_csv(out_common / f"{common_stem}.csv", filtered_summary_rows)
    _write_csv(
        out_extended / f"{common_stem}.csv",
        filtered_extended_rows,
    )
    _plot_cohort_grid(
        filtered_curves,
        out_common / f"model_by_difficulty_frame_metrics_{filter_view}.png",
        metric="frame_mse",
        ylabel="Frame MSE",
        cells=args.cells,
        horizon=args.common_horizon,
    )
    _plot_cohort_grid(
        filtered_curves,
        out_common / f"model_by_difficulty_position_metrics_{filter_view}.png",
        metric="position_mse",
        ylabel="Position MSE (px^2)",
        cells=args.cells,
        horizon=args.common_horizon,
    )
    _plot_extended(
        filtered_curves,
        out_extended / f"model_by_difficulty_frame_metrics_h960_{filter_view}.png",
        metric="frame_mse",
        ylabel="Frame MSE",
        cells=args.cells,
    )
    _plot_extended(
        filtered_curves,
        out_extended / f"model_by_difficulty_position_metrics_h960_{filter_view}.png",
        metric="position_mse",
        ylabel="Position MSE (px^2)",
        cells=args.cells,
    )
    _plot_two_cohort_comparison(
        filtered_curves,
        out_common / f"original_not_delayed_vs_delayed_error_{filter_view}.png",
        cohorts=(
            "original_test_not_delayed_le10",
            "original_test_delayed_11_30",
        ),
        cells=args.cells,
        horizon=args.common_horizon,
    )
    _plot_two_cohort_comparison(
        filtered_curves,
        out_common / f"generated_vs_original_delayed_error_{filter_view}.png",
        cohorts=(
            "generated_delayed_11_20",
            "original_test_delayed_11_30",
        ),
        cells=args.cells,
        horizon=args.common_horizon,
    )

    lines = [
        f"# Variable-Difficulty Rollout: {filter_view}",
        "",
        f"Paired OOB exclusions are derived from `{args.oob_filter_cell}` and "
        "applied to every model within each base dataset.",
        "",
        "| Base dataset | Removed episodes | Episode IDs |",
        "|---|---:|---|",
    ]
    for base, removed in oob_by_base.items():
        ids = ", ".join(str(int(value)) for value in removed) or "None"
        lines.append(f"| {base} | {len(removed)} | {ids} |")
    lines.extend(
        [
            "",
            "| Cohort | Cell | Episodes | Frame MSE | Position MSE (px^2) | LPIPS |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in filtered_summary_rows:
        lines.append(
            f"| {row['cohort_label']} | {row['cell_label']} | {row['episodes']} | "
            f"{row['mean_frame_mse']:.6f} | {row['mean_position_mse_px2']:.3f} | "
            f"{row.get('mean_lpips', math.nan):.4f} |"
        )
    (out_common / f"{common_stem}.md").write_text("\n".join(lines) + "\n")


def _plot_collision_aligned(rows, path, metric, ylabel, cells):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for axis, cell in zip(axes.flat, cells):
        for cohort in COHORTS:
            selected = [
                row for row in rows
                if row["cell"] == cell and row["cohort"] == cohort
            ]
            if not selected:
                continue
            axis.plot(
                [row["relative_timestep"] for row in selected],
                [row[metric] for row in selected],
                label=COHORT_LABELS[cohort],
            )
        axis.axvline(0, color="#222222", linestyle="--", linewidth=1)
        axis.set_title(CELL_LABELS.get(cell, cell))
        axis.grid(alpha=0.2)
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel)
    for axis in axes[-1]:
        axis.set_xlabel("Frames relative to first forecast-period collision")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    args.eval_root = args.eval_root.resolve()
    out_common = args.eval_root / "common_h100"
    out_extended = args.eval_root / "extended_h960"
    out_common.mkdir(parents=True, exist_ok=True)
    out_extended.mkdir(parents=True, exist_ok=True)
    if args.oob_filter_cell not in args.cells:
        raise ValueError("--oob-filter-cell must be included in --cells")
    filter_view = _oob_filter_view_name(args.oob_filter_cell)

    curves = {}
    filtered_curves = {}
    summary_rows = []
    filtered_summary_rows = []
    extended_rows = []
    filtered_extended_rows = []
    oob_rows = []
    collision_rows = []
    collision_summary_rows = []
    path_rows = []
    bootstrap_rows = []
    rng = np.random.default_rng(args.bootstrap_seed)
    bundle_cache = {}
    event_cache = {}
    oob_by_base = {}

    for base in (*GENERATED_COHORTS, "original_test"):
        representative = base if base in GENERATED_COHORTS else ORIGINAL_COHORTS[0]
        anchor = _load_bundle(args.eval_root, representative, args.oob_filter_cell)
        removed = _oob_ids(anchor, args.oob_penetration_margin_px)
        oob_by_base[base] = removed
        _write_json(
            (_cell_dir(args.eval_root, representative, args.oob_filter_cell).parent)
            / f"paired_{filter_view}_manifest.json",
            {
                "filter_cell": args.oob_filter_cell,
                "criterion": "center leaves radius-adjusted image bounds",
                "penetration_margin_px": args.oob_penetration_margin_px,
                "total_samples": int(len(anchor["episode_ids"])),
                "removed_samples": int(len(removed)),
                "removed_episode_ids": [int(value) for value in removed],
                "paired_across_cells": args.cells,
            },
        )

    for cohort in COHORTS:
        base = cohort if cohort in GENERATED_COHORTS else "original_test"
        events = event_cache.setdefault(cohort, _load_events(args, cohort))
        forecast_collision = _first_event_frame(
            events["pair"], minimum_frame=args.cond_steps
        )
        cohort_event_indices = _indices_for_ids(
            events["episode_ids"],
            _cohort_ids(args.eval_root, cohort, events["episode_ids"]),
        )
        cohort_ids = events["episode_ids"][cohort_event_indices]

        for cell in args.cells:
            key = (cohort, cell)
            bundle = bundle_cache.setdefault(
                key, _load_bundle(args.eval_root, cohort, cell)
            )
            indices = _indices_for_ids(bundle["episode_ids"], cohort_ids)
            frame_mse = bundle["frame"]["mse"][indices]
            position_mse = bundle["state"]["position_mse"][indices]
            curves[(cohort, cell, "frame_mse")] = np.nanmean(frame_mse, axis=0)
            curves[(cohort, cell, "position_mse")] = np.nanmean(position_mse, axis=0)

            removed = oob_by_base[base]
            filtered_ids = cohort_ids[~np.isin(cohort_ids, removed)]
            filtered_indices = _indices_for_ids(bundle["episode_ids"], filtered_ids)
            filtered_frame_mse = bundle["frame"]["mse"][filtered_indices]
            filtered_position_mse = bundle["state"]["position_mse"][filtered_indices]
            filtered_curves[(cohort, cell, "frame_mse")] = np.nanmean(
                filtered_frame_mse,
                axis=0,
            )
            filtered_curves[(cohort, cell, "position_mse")] = np.nanmean(
                filtered_position_mse,
                axis=0,
            )
            for filter_name, selected in (
                ("unfiltered", indices),
                (filter_view, filtered_indices),
            ):
                row = {
                    "scope": "common_h100",
                    "cohort": cohort,
                    "cohort_label": COHORT_LABELS[cohort],
                    "cell": cell,
                    "cell_label": CELL_LABELS.get(cell, cell),
                    "filter": filter_name,
                }
                row.update(
                    _aggregate(
                        bundle,
                        selected,
                        args.cond_steps,
                        args.common_horizon,
                    )
                )
                summary_rows.append(row)
                if filter_name == filter_view:
                    filtered_summary_rows.append(row)

            active_selected = bundle["active_q"][indices, : args.common_horizon]
            cell_oob = _oob_ids(
                {
                    **bundle,
                    "active_q": active_selected,
                    "episode_ids": cohort_ids,
                },
                args.oob_penetration_margin_px,
            )
            predicted_collision = _predicted_first_contact(
                active_selected,
                minimum_frame=args.cond_steps,
            )
            gt_collision = forecast_collision[cohort_event_indices]
            both = (predicted_collision >= 0) & (gt_collision >= 0)
            oob_rows.append(
                {
                    "cohort": cohort,
                    "cell": cell,
                    "episodes": int(len(indices)),
                    "oob_episodes": int(len(cell_oob)),
                    "oob_episode_rate": float(len(cell_oob) / len(indices)),
                    "predicted_collision_missing_rate": float(
                        ((predicted_collision < 0) & (gt_collision >= 0)).mean()
                    ),
                    "predicted_collision_extra_rate": float(
                        ((predicted_collision >= 0) & (gt_collision < 0)).mean()
                    ),
                    "collision_timing_mae_frames": (
                        _mean(np.abs(predicted_collision[both] - gt_collision[both]))
                        if both.any() else math.nan
                    ),
                    "collision_timing_comparable_episodes": int(both.sum()),
                }
            )

            for local_episode, collision_frame in enumerate(gt_collision):
                if collision_frame < 0:
                    continue
                for tau in range(-10, 31):
                    timestep = int(collision_frame + tau)
                    if args.cond_steps <= timestep < args.common_horizon:
                        collision_rows.append(
                            {
                                "cohort": cohort,
                                "cell": cell,
                                "episode_id": int(cohort_ids[local_episode]),
                                "relative_timestep": tau,
                                "frame_mse": float(frame_mse[local_episode, timestep]),
                                "position_mse": float(position_mse[local_episode, timestep]),
                            }
                        )

            gt_q = events["gt_positions"][cohort_event_indices, : args.common_horizon]
            travelled = np.concatenate(
                [
                    np.zeros((len(gt_q), 1), dtype=np.float64),
                    np.cumsum(
                        np.linalg.norm(np.diff(gt_q, axis=1), axis=-1).mean(axis=-1),
                        axis=1,
                    ),
                ],
                axis=1,
            )
            for timestep in range(args.cond_steps, args.common_horizon):
                path_rows.append(
                    {
                        "cohort": cohort,
                        "cell": cell,
                        "timestep": timestep,
                        "mean_gt_path_length_px": _mean(travelled[:, timestep]),
                        "mean_position_mse_px2": _mean(position_mse[:, timestep]),
                        "path_normalized_position_mse": _mean(
                            position_mse[:, timestep]
                            / np.maximum(travelled[:, timestep], 1.0e-8)
                        ),
                    }
                )

            if cohort in GENERATED_COHORTS:
                windows = ((10, 100), (100, 240), (240, 480), (480, 960))
                for start, stop in windows:
                    row = {
                        "scope": "extended_h960",
                        "cohort": cohort,
                        "cohort_label": COHORT_LABELS[cohort],
                        "cell": cell,
                        "cell_label": CELL_LABELS.get(cell, cell),
                        "window": f"{start}-{stop}",
                    }
                    row.update(_aggregate(bundle, indices, start, stop))
                    extended_rows.append(row)
                    filtered_row = {
                        **row,
                        "filter": filter_view,
                    }
                    filtered_row.update(
                        _aggregate(bundle, filtered_indices, start, stop)
                    )
                    filtered_extended_rows.append(filtered_row)

        reference_cell = "G_v4_warmstart"
        if reference_cell in args.cells:
            ref_bundle = bundle_cache[(cohort, reference_cell)]
            ref_indices = _indices_for_ids(ref_bundle["episode_ids"], cohort_ids)
            for metric_group, metric_key in (("frame", "mse"), ("state", "position_mse")):
                ref_scores = np.nanmean(
                    ref_bundle[metric_group][metric_key][
                        ref_indices, args.cond_steps : args.common_horizon
                    ],
                    axis=1,
                )
                for cell in args.cells:
                    if cell == reference_cell:
                        continue
                    bundle = bundle_cache[(cohort, cell)]
                    indices = _indices_for_ids(bundle["episode_ids"], cohort_ids)
                    scores = np.nanmean(
                        bundle[metric_group][metric_key][
                            indices, args.cond_steps : args.common_horizon
                        ],
                        axis=1,
                    )
                    estimate, lower, upper = _bootstrap_interval(
                        scores - ref_scores,
                        rng,
                        args.bootstrap_samples,
                    )
                    bootstrap_rows.append(
                        {
                            "comparison_type": "paired_within_cohort",
                            "cohort": cohort,
                            "metric": "frame_mse" if metric_group == "frame" else "position_mse",
                            "cell_minus_reference": cell,
                            "reference_cell": reference_cell,
                            "episodes": int(len(scores)),
                            "mean_difference": estimate,
                            "ci_2p5": lower,
                            "ci_97p5": upper,
                        }
                    )

    _write_filtered_outputs(
        args=args,
        out_common=out_common,
        out_extended=out_extended,
        filter_view=filter_view,
        filtered_curves=filtered_curves,
        filtered_summary_rows=filtered_summary_rows,
        filtered_extended_rows=filtered_extended_rows,
        oob_by_base=oob_by_base,
    )
    if args.filtered_output_only:
        print(f"Wrote paired {filter_view} outputs to {out_common} and {out_extended}")
        return

    if collision_rows:
        grouped = {}
        for row in collision_rows:
            key = (row["cohort"], row["cell"], row["relative_timestep"])
            grouped.setdefault(key, []).append(row)
        aligned_rows = []
        for (cohort, cell, tau), values in grouped.items():
            aligned_rows.append(
                {
                    "cohort": cohort,
                    "cell": cell,
                    "relative_timestep": tau,
                    "episodes": len(values),
                    "frame_mse": _mean([row["frame_mse"] for row in values]),
                    "position_mse": _mean([row["position_mse"] for row in values]),
                }
            )
        aligned_rows.sort(key=lambda row: (row["cell"], row["cohort"], row["relative_timestep"]))
        for cohort in COHORTS:
            for cell in args.cells:
                selected = [
                    row for row in aligned_rows
                    if row["cohort"] == cohort and row["cell"] == cell
                ]
                by_tau = {int(row["relative_timestep"]): row for row in selected}
                if not by_tau:
                    continue
                pre_taus = [tau for tau in range(-10, 0) if tau in by_tau]
                post_taus = [tau for tau in range(1, 11) if tau in by_tau]
                for metric in ("frame_mse", "position_mse"):
                    pre_slope = (
                        float(np.polyfit(pre_taus, [by_tau[t][metric] for t in pre_taus], 1)[0])
                        if len(pre_taus) >= 2 else math.nan
                    )
                    post_slope = (
                        float(np.polyfit(post_taus, [by_tau[t][metric] for t in post_taus], 1)[0])
                        if len(post_taus) >= 2 else math.nan
                    )
                    collision_summary_rows.append(
                        {
                            "cohort": cohort,
                            "cell": cell,
                            "metric": metric,
                            "pre_collision_slope": pre_slope,
                            "immediate_collision_jump": (
                                by_tau[1][metric] - by_tau[-1][metric]
                                if -1 in by_tau and 1 in by_tau else math.nan
                            ),
                            "post_collision_slope": post_slope,
                        }
                    )
        _write_csv(out_common / "collision_aligned_metrics.csv", aligned_rows)
        _plot_collision_aligned(
            aligned_rows,
            out_common / "collision_aligned_position_error.png",
            "position_mse",
            "Position MSE (px^2)",
            args.cells,
        )

    early_cohort = "original_test_not_delayed_le10"
    delayed_cohort = "original_test_delayed_11_30"
    for cell in args.cells:
        early_bundle = bundle_cache[(early_cohort, cell)]
        delayed_bundle = bundle_cache[(delayed_cohort, cell)]
        early_ids = _cohort_ids(
            args.eval_root, early_cohort, early_bundle["episode_ids"]
        )
        delayed_ids = _cohort_ids(
            args.eval_root, delayed_cohort, delayed_bundle["episode_ids"]
        )
        early_indices = _indices_for_ids(early_bundle["episode_ids"], early_ids)
        delayed_indices = _indices_for_ids(delayed_bundle["episode_ids"], delayed_ids)
        for metric_group, metric_key, metric_name in (
            ("frame", "mse", "frame_mse"),
            ("state", "position_mse", "position_mse"),
        ):
            early_scores = np.nanmean(
                early_bundle[metric_group][metric_key][
                    early_indices, args.cond_steps : args.common_horizon
                ],
                axis=1,
            )
            delayed_scores = np.nanmean(
                delayed_bundle[metric_group][metric_key][
                    delayed_indices, args.cond_steps : args.common_horizon
                ],
                axis=1,
            )
            for comparison_type, draw_size in (
                ("original_independent_160_vs_40", None),
                ("original_size_controlled_40_vs_40", len(delayed_scores)),
            ):
                estimate, lower, upper = _bootstrap_independent_difference(
                    early_scores,
                    delayed_scores,
                    rng,
                    args.bootstrap_samples,
                    left_draw_size=draw_size,
                )
                bootstrap_rows.append(
                    {
                        "comparison_type": comparison_type,
                        "cohort": f"{delayed_cohort}_minus_{early_cohort}",
                        "metric": metric_name,
                        "cell_minus_reference": cell,
                        "reference_cell": "same cell / original early cohort",
                        "episodes": f"{len(early_scores)} vs {len(delayed_scores)}",
                        "mean_difference": estimate,
                        "ci_2p5": lower,
                        "ci_97p5": upper,
                    }
                )
        _plot_collision_aligned(
            aligned_rows,
            out_common / "collision_aligned_frame_error.png",
            "frame_mse",
            "Frame MSE",
            args.cells,
        )

    _write_csv(out_common / "variable_difficulty_summary.csv", summary_rows)
    _write_csv(out_extended / "variable_difficulty_summary.csv", extended_rows)
    _write_csv(out_common / "oob_and_failure_rates.csv", oob_rows)
    _write_csv(out_common / "collision_timing_and_growth.csv", collision_summary_rows)
    _write_csv(out_common / "error_vs_cumulative_distance.csv", path_rows)
    _write_csv(out_common / "bootstrap_confidence_intervals.csv", bootstrap_rows)

    if collision_summary_rows:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharex=True)
        metrics = (("frame_mse", "Frame MSE"), ("position_mse", "Position MSE"))
        cohort_order = [cohort for cohort in COHORTS if cohort != "easy_structured"]
        width = min(0.15, 0.8 / max(len(cohort_order), 1))
        x = np.arange(len(args.cells), dtype=np.float64)
        for axis, (metric, label) in zip(axes, metrics):
            for cohort_index, cohort in enumerate(cohort_order):
                values = []
                for cell in args.cells:
                    match = next(
                        (
                            row for row in collision_summary_rows
                            if row["cohort"] == cohort
                            and row["cell"] == cell
                            and row["metric"] == metric
                        ),
                        None,
                    )
                    values.append(
                        math.nan if match is None else match["immediate_collision_jump"]
                    )
                offset = (cohort_index - (len(cohort_order) - 1) / 2.0) * width
                axis.bar(
                    x + offset,
                    values,
                    width=width,
                    label=COHORT_LABELS[cohort],
                )
            axis.axhline(0.0, color="#333333", linewidth=1)
            axis.set_title(f"Immediate collision-associated {label} change")
            axis.set_xticks(x, [CELL_LABELS.get(cell, cell) for cell in args.cells])
            axis.grid(axis="y", alpha=0.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(out_common / "pre_vs_post_collision_growth.png", dpi=180)
        plt.close(fig)

    _plot_cohort_grid(
        curves,
        out_common / "model_by_difficulty_frame_metrics.png",
        metric="frame_mse",
        ylabel="Frame MSE",
        cells=args.cells,
        horizon=args.common_horizon,
    )
    _plot_cohort_grid(
        curves,
        out_common / "model_by_difficulty_position_metrics.png",
        metric="position_mse",
        ylabel="Position MSE (px^2)",
        cells=args.cells,
        horizon=args.common_horizon,
    )
    _plot_extended(
        curves,
        out_extended / "model_by_difficulty_frame_metrics_h960.png",
        metric="frame_mse",
        ylabel="Frame MSE",
        cells=args.cells,
    )
    _plot_extended(
        curves,
        out_extended / "model_by_difficulty_position_metrics_h960.png",
        metric="position_mse",
        ylabel="Position MSE (px^2)",
        cells=args.cells,
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for cell in args.cells:
        for cohort, style in (
            ("original_test_not_delayed_le10", "-"),
            ("original_test_delayed_11_30", "--"),
        ):
            label = f"{CELL_LABELS.get(cell, cell)}: {COHORT_LABELS[cohort]}"
            axes[0].plot(curves[(cohort, cell, "frame_mse")][:100], style, color=COLORS.get(cell), label=label)
            axes[1].plot(curves[(cohort, cell, "position_mse")][:100], style, color=COLORS.get(cell), label=label)
    axes[0].set_title("Frame MSE")
    axes[1].set_title("Position MSE")
    for axis in axes:
        axis.axvline(10, color="#777777", linestyle=":")
        axis.set_xlabel("Timestep")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.79))
    fig.savefig(out_common / "original_not_delayed_vs_delayed_error.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for cell in args.cells:
        for cohort, style in (
            ("generated_delayed_11_20", "-"),
            ("original_test_delayed_11_30", "--"),
        ):
            label = f"{CELL_LABELS.get(cell, cell)}: {COHORT_LABELS[cohort]}"
            axes[0].plot(
                curves[(cohort, cell, "frame_mse")][:100],
                style,
                color=COLORS.get(cell),
                label=label,
            )
            axes[1].plot(
                curves[(cohort, cell, "position_mse")][:100],
                style,
                color=COLORS.get(cell),
                label=label,
            )
    axes[0].set_title("Frame MSE")
    axes[1].set_title("Position MSE")
    for axis in axes:
        axis.axvline(10, color="#777777", linestyle=":")
        axis.set_xlabel("Timestep")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.79))
    fig.savefig(out_common / "generated_vs_original_delayed_error.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for cell in args.cells:
        selected = [row for row in path_rows if row["cell"] == cell]
        for cohort in GENERATED_COHORTS:
            rows = [row for row in selected if row["cohort"] == cohort]
            axes[0].plot(
                [row["mean_gt_path_length_px"] for row in rows],
                [row["mean_position_mse_px2"] for row in rows],
                label=f"{CELL_LABELS.get(cell, cell)} / {COHORT_LABELS[cohort]}",
            )
            axes[1].plot(
                [row["mean_gt_path_length_px"] for row in rows],
                [row["path_normalized_position_mse"] for row in rows],
            )
    axes[0].set_ylabel("Position MSE (px^2)")
    axes[1].set_ylabel("Position MSE / path length")
    for axis in axes:
        axis.set_xlabel("Mean cumulative GT path length (px)")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out_common / "error_vs_cumulative_distance.png", dpi=180)
    plt.close(fig)

    unfiltered = [row for row in summary_rows if row["filter"] == "unfiltered"]
    lines = [
        "# Variable-Difficulty Rollout Evaluation",
        "",
        "All checkpoints are fixed Stage-1 `best_lpips` checkpoints. Generated cohorts are evaluated once for 960 frames and their first 100 frames supply the common comparison. The two original-test rows are derived from one 200-episode inference pass.",
        "",
        "| Cohort | Cell | Episodes | Frame MSE | Position MSE (px^2) | LPIPS | OOB rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    oob_lookup = {(row["cohort"], row["cell"]): row for row in oob_rows}
    for row in unfiltered:
        oob = oob_lookup[(row["cohort"], row["cell"])]["oob_episode_rate"]
        lines.append(
            f"| {row['cohort_label']} | {row['cell_label']} | {row['episodes']} | "
            f"{row['mean_frame_mse']:.6f} | {row['mean_position_mse_px2']:.3f} | "
            f"{row.get('mean_lpips', math.nan):.4f} | {oob:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Unfiltered results are primary. Rows marked `{filter_view}` in the CSV apply a fresh paired exclusion derived independently for each base dataset from `{args.oob_filter_cell}`.",
        ]
    )
    (out_common / "variable_difficulty_summary.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote common H100 outputs to {out_common}")
    print(f"Wrote generated-set H960 outputs to {out_extended}")


if __name__ == "__main__":
    main()
