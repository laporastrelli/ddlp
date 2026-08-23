#!/usr/bin/env python3
"""Summarize the eight generated variable-difficulty rollout cohorts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Optional

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COHORTS = (
    "easy_structured",
    "structured_parallel_staggered",
    "structured_crossing_collision_free",
    "generated_not_delayed_le10",
    "controlled_medium_speed3_tilted",
    "controlled_parallel_staggered_50_70",
    "controlled_crossing_50_70",
    "generated_delayed_11_20",
)
CONTROLLED_LATE_COHORTS = (
    "controlled_medium_speed3_tilted",
    "controlled_parallel_staggered_50_70",
    "controlled_crossing_50_70",
)
COHORT_LABELS = {
    "easy_structured": "Synchronized parallel\nno collisions",
    "structured_parallel_staggered": "Staggered parallel\nno collisions",
    "structured_crossing_collision_free": "Crossing paths\nno collisions",
    "generated_not_delayed_le10": "Generated collision\nframes 1-10",
    "controlled_medium_speed3_tilted": "Synchronized near-parallel\ncollision 50-70",
    "controlled_parallel_staggered_50_70": "Staggered near-parallel\ncollision 50-70",
    "controlled_crossing_50_70": "Crossing paths\ncollision 50-70",
    "generated_delayed_11_20": "Generated collision\nframes 11-20",
}
CELLS = (
    "A",
    "B",
    "G_v4_warmstart",
    "G_v4_warmstart_position_only_native_delta_prior",
    "G_v4_warmstart_scale_content_pair_bias_native_delta_prior",
    "A_warmstart",
)
CELL_LABELS = {
    "A": "A",
    "B": "B",
    "G_v4_warmstart": "G",
    "G_v4_warmstart_position_only_native_delta_prior": "G absolute position",
    "G_v4_warmstart_scale_content_pair_bias_native_delta_prior": (
        "G scale/content pair bias"
    ),
    "A_warmstart": "A-warmstart",
}
COLORS = {
    "A": "#2673b8",
    "B": "#d55e00",
    "G_v4_warmstart": "#169c62",
    "G_v4_warmstart_position_only_native_delta_prior": "#8b5fbf",
    "G_v4_warmstart_scale_content_pair_bias_native_delta_prior": "#cc79a7",
    "A_warmstart": "#cc79a7",
}
OOB_ANCHOR_CELLS = (
    "G_v4_warmstart",
    "G_v4_warmstart_position_only_native_delta_prior",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--generated-data-root", type=Path, required=True)
    parser.add_argument("--h100-subdir", default="generated_h100")
    parser.add_argument("--h960-subdir", default="generated_h960")
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        choices=(100, 960),
        default=(100, 960),
        help="Rollout horizons to summarize. Default: 100 960.",
    )
    parser.add_argument("--common-output-dir", type=Path)
    parser.add_argument("--extended-output-dir", type=Path)
    parser.add_argument("--cells", nargs="+", default=list(CELLS))
    parser.add_argument(
        "--oob-filter-cells",
        nargs="+",
        default=list(OOB_ANCHOR_CELLS),
        help=(
            "Remove the per-cohort union of OOB episodes detected for these "
            "cells. Defaults to G and G absolute position."
        ),
    )
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--oob-penetration-margin-px", type=float, default=0.5)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260807)
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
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


def _load_bundle(root: Path, cohort: str, cell: str) -> dict:
    cell_dir = root / cohort / cell
    paths = {
        "frame": cell_dir / "supervised_frame_episode_metrics.npz",
        "state": cell_dir / "supervised_state_episode_metrics.npz",
        "lite": cell_dir / "rollout_lite_arrays.npz",
        "metadata": cell_dir / "metadata.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing rollout outputs:\n  " + "\n  ".join(missing))
    frame = dict(np.load(paths["frame"], allow_pickle=False))
    state = dict(np.load(paths["state"], allow_pickle=False))
    lite = dict(np.load(paths["lite"], allow_pickle=False))
    episode_ids = np.asarray(frame["episode_indices"], dtype=np.int64)
    for name, payload in (("state", state), ("lite", lite)):
        other = np.asarray(payload["episode_indices"], dtype=np.int64)
        if not np.array_equal(episode_ids, other):
            raise ValueError(f"Episode ordering differs for {cohort}/{cell}/{name}")
    active_q = np.stack(
        [
            lite["pred_q_all_px_xy"][index][
                :, lite["active_slot_ids"][index], :
            ]
            for index in range(len(episode_ids))
        ],
        axis=0,
    )
    metadata = _read_json(paths["metadata"])
    checkpoint = Path(metadata["checkpoint"])
    if "stage1" not in checkpoint.parts:
        raise ValueError(f"Non-Stage-1 checkpoint in {cohort}/{cell}: {checkpoint}")
    return {
        "frame": frame,
        "state": state,
        "active_q": active_q,
        "episode_ids": episode_ids,
        "metadata": metadata,
    }


def _oob_ids(
    bundle: dict,
    margin: float,
    *,
    horizon: Optional[int] = None,
) -> np.ndarray:
    radius = float(bundle["metadata"].get("radius_px", 4.0))
    image_size = int(bundle["metadata"].get("image_size", 64))
    lo = radius - margin
    hi = image_size - 1.0 - radius + margin
    q = np.asarray(bundle["active_q"], dtype=np.float64)
    if horizon is not None:
        q = q[:, :horizon]
    oob = (
        (q[..., 0] < lo)
        | (q[..., 0] > hi)
        | (q[..., 1] < lo)
        | (q[..., 1] > hi)
        | ~np.isfinite(q).all(axis=-1)
    )
    return bundle["episode_ids"][oob.any(axis=(1, 2))]


def _indices_after_filter(bundle: dict, removed_ids: list[int]) -> np.ndarray:
    return np.flatnonzero(~np.isin(bundle["episode_ids"], removed_ids))


def _safe_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(values)) if values.size else math.nan


def _summary_row(
    bundle: dict,
    indices: np.ndarray,
    *,
    cohort: str,
    cell: str,
    horizon: int,
    cond_steps: int,
    filter_name: str,
) -> dict:
    frame_mse = bundle["frame"]["mse"][indices, :horizon]
    position_mse = bundle["state"]["position_mse"][indices, :horizon]
    row = {
        "cohort": cohort,
        "cohort_label": COHORT_LABELS[cohort].replace("\n", " "),
        "cell": cell,
        "cell_label": CELL_LABELS.get(cell, cell),
        "horizon": horizon,
        "filter": filter_name,
        "episodes": int(len(indices)),
        "mean_frame_mse": _safe_mean(frame_mse[:, cond_steps:]),
        "final_frame_mse": _safe_mean(frame_mse[:, -1]),
        "mean_position_mse_px2": _safe_mean(position_mse[:, cond_steps:]),
        "final_position_mse_px2": _safe_mean(position_mse[:, -1]),
        "checkpoint": bundle["metadata"]["checkpoint"],
        "checkpoint_epoch": bundle["metadata"].get("checkpoint_epoch"),
    }
    if "lpips" in bundle["frame"]:
        lpips = bundle["frame"]["lpips"][indices, :horizon]
        row["mean_lpips"] = _safe_mean(lpips[:, cond_steps:])
        row["final_lpips"] = _safe_mean(lpips[:, -1])
    if "velocity_mse" in bundle["state"]:
        velocity = bundle["state"]["velocity_mse"][indices, :horizon]
        row["mean_velocity_mse"] = _safe_mean(velocity[:, cond_steps:])
    return row


def _plot_grid(
    curves: dict,
    path: Path,
    *,
    metric: str,
    ylabel: str,
    cells: list[str],
    horizon: int,
    title: str,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(21, 8.5), sharex=True)
    for axis, cohort in zip(axes.flat, COHORTS):
        for cell in cells:
            axis.plot(
                curves[(cohort, cell, metric)][:horizon],
                label=CELL_LABELS.get(cell, cell),
                color=COLORS.get(cell),
                linewidth=1.7,
            )
        axis.axvline(10, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(COHORT_LABELS[cohort], fontsize=10)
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
        bbox_to_anchor=(0.5, 0.965),
        ncol=len(cells),
        frameon=False,
    )
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _collision_aligned_rows(
    bundles: dict,
    data_root: Path,
    cells: list[str],
    cond_steps: int,
) -> tuple[list[dict], list[dict]]:
    rows = []
    growth_rows = []
    for cohort in CONTROLLED_LATE_COHORTS:
        with h5py.File(data_root / cohort / "test.hdf5", "r") as handle:
            first_collision = np.asarray(
                handle["first_object_collision_frame"], dtype=np.int64
            )
        for cell in cells:
            bundle = bundles[(cohort, cell)]
            for metric_group, metric_key, metric_name in (
                ("frame", "mse", "frame_mse"),
                ("state", "position_mse", "position_mse"),
            ):
                values = np.asarray(bundle[metric_group][metric_key], dtype=np.float64)
                before = []
                jumps = []
                after = []
                for episode, collision in enumerate(first_collision):
                    if collision < cond_steps or collision + 10 >= values.shape[1]:
                        continue
                    for relative in range(-20, 31):
                        timestep = collision + relative
                        if cond_steps <= timestep < values.shape[1]:
                            rows.append(
                                {
                                    "cohort": cohort,
                                    "cell": cell,
                                    "metric": metric_name,
                                    "relative_timestep": relative,
                                    "value": float(values[episode, timestep]),
                                }
                            )
                    before.append(
                        np.polyfit(
                            np.arange(collision - cond_steps),
                            values[episode, cond_steps:collision],
                            1,
                        )[0]
                    )
                    jumps.append(values[episode, collision + 1] - values[episode, collision - 1])
                    after.append(
                        np.polyfit(
                            np.arange(10),
                            values[episode, collision + 1 : collision + 11],
                            1,
                        )[0]
                    )
                growth_rows.append(
                    {
                        "cohort": cohort,
                        "cell": cell,
                        "metric": metric_name,
                        "episodes": len(jumps),
                        "pre_collision_slope": _safe_mean(before),
                        "immediate_collision_jump": _safe_mean(jumps),
                        "post_collision_slope_10_frames": _safe_mean(after),
                    }
                )
    return rows, growth_rows


def _plot_collision_aligned(
    rows: list[dict],
    path: Path,
    *,
    metric: str,
    ylabel: str,
    cells: list[str],
) -> None:
    columns = min(3, len(cells))
    rows_count = math.ceil(len(cells) / columns)
    fig, axes = plt.subplots(
        rows_count,
        columns,
        figsize=(5.6 * columns, 4.2 * rows_count),
        sharex=True,
        squeeze=False,
    )
    for axis, cell in zip(axes.flat, cells):
        for cohort in CONTROLLED_LATE_COHORTS:
            selected = [
                row for row in rows
                if row["cell"] == cell
                and row["cohort"] == cohort
                and row["metric"] == metric
            ]
            by_timestep = {}
            for row in selected:
                by_timestep.setdefault(row["relative_timestep"], []).append(row["value"])
            timesteps = sorted(by_timestep)
            axis.plot(
                timesteps,
                [_safe_mean(by_timestep[timestep]) for timestep in timesteps],
                label=COHORT_LABELS[cohort].replace("\n", " "),
            )
        axis.axvline(0, color="#222222", linestyle="--", linewidth=1)
        axis.set_title(CELL_LABELS.get(cell, cell))
        axis.grid(alpha=0.2)
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel)
    for axis in axes[-1]:
        axis.set_xlabel("Frames relative to first ball collision")
    for axis in axes.flat[len(cells) :]:
        axis.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _transition_conditioned_rows(
    bundles: dict,
    data_root: Path,
    cells: list[str],
    cond_steps: int,
) -> list[dict]:
    rows = []
    for cohort in COHORTS:
        with h5py.File(data_root / cohort / "test.hdf5", "r") as handle:
            object_event = np.asarray(
                handle["object_collision_by_transition"], dtype=bool
            ).any(axis=-1)
            wall_event = np.asarray(
                handle["wall_bounce_by_transition"], dtype=bool
            ).any(axis=-1)
        regimes = {
            "free_flight": ~object_event & ~wall_event,
            "wall_bounce": wall_event & ~object_event,
            "ball_collision": object_event,
        }
        transition_index = np.arange(object_event.shape[1]) + 1
        forecast = transition_index >= cond_steps
        for cell in cells:
            bundle = bundles[(cohort, cell)]
            for metric_group, metric_key, metric_name in (
                ("frame", "mse", "frame_mse"),
                ("state", "position_mse", "position_mse"),
            ):
                values = np.asarray(bundle[metric_group][metric_key])[:, 1:100]
                transition_count = values.shape[1]
                for regime, mask in regimes.items():
                    selected = (
                        mask[:, :transition_count]
                        & forecast[None, :transition_count]
                    )
                    rows.append(
                        {
                            "cohort": cohort,
                            "cell": cell,
                            "metric": metric_name,
                            "transition_regime": regime,
                            "transitions": int(selected.sum()),
                            "mean_error": _safe_mean(values[selected]),
                        }
                    )
    return rows


def _bootstrap_rows(
    bundles: dict,
    cells: list[str],
    cond_steps: int,
    samples: int,
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    reference = "G_v4_warmstart"
    for cohort in COHORTS:
        ref = bundles[(cohort, reference)]
        for metric_group, metric_key, metric_name in (
            ("frame", "mse", "frame_mse"),
            ("state", "position_mse", "position_mse"),
        ):
            ref_scores = np.nanmean(
                ref[metric_group][metric_key][:, cond_steps:100], axis=1
            )
            for cell in cells:
                if cell == reference:
                    continue
                scores = np.nanmean(
                    bundles[(cohort, cell)][metric_group][metric_key][
                        :, cond_steps:100
                    ],
                    axis=1,
                )
                difference = scores - ref_scores
                draws = rng.integers(0, len(difference), size=(samples, len(difference)))
                estimates = difference[draws].mean(axis=1)
                rows.append(
                    {
                        "cohort": cohort,
                        "metric": metric_name,
                        "cell_minus_reference": cell,
                        "reference_cell": reference,
                        "episodes": len(difference),
                        "mean_difference": float(np.mean(difference)),
                        "ci_2p5": float(np.quantile(estimates, 0.025)),
                        "ci_97p5": float(np.quantile(estimates, 0.975)),
                    }
                )
    return rows


def _summarize_horizon(
    *,
    root: Path,
    output_dir: Path,
    horizon: int,
    cells: list[str],
    cond_steps: int,
    margin: float,
    oob_filter_cells: list[str],
    fallback_roots: tuple[Path, ...] = (),
) -> tuple[dict, dict, list[dict]]:
    bundles = {}
    removed_by_cohort = {}
    removed_by_cohort_and_cell = {}
    curves = {}
    filtered_curves = {}
    summary_rows = []
    for cohort in COHORTS:
        for cell in cells:
            preferred_dir = root / cohort / cell
            load_root = root
            if not (preferred_dir / "rollout_lite_arrays.npz").is_file():
                candidates = [
                    fallback
                    for fallback in fallback_roots
                    if (fallback / cohort / cell / "rollout_lite_arrays.npz").is_file()
                ]
                if not candidates:
                    raise FileNotFoundError(preferred_dir)
                load_root = candidates[0]
            bundle = _load_bundle(load_root, cohort, cell)
            if bundle["frame"]["mse"].shape[1] < horizon:
                raise ValueError(f"{root}/{cohort}/{cell} is shorter than {horizon}")
            bundles[(cohort, cell)] = bundle
        removed_by_cell = {
            cell: sorted(
                int(episode)
                for episode in _oob_ids(
                    bundles[(cohort, cell)],
                    margin,
                    horizon=horizon,
                )
            )
            for cell in oob_filter_cells
        }
        removed = sorted(
            {
                episode
                for cell_removed in removed_by_cell.values()
                for episode in cell_removed
            }
        )
        removed_by_cohort[cohort] = removed
        removed_by_cohort_and_cell[cohort] = removed_by_cell
        for cell in cells:
            bundle = bundles[(cohort, cell)]
            all_indices = np.arange(len(bundle["episode_ids"]), dtype=np.int64)
            filtered_indices = _indices_after_filter(bundle, removed)
            for metric_group, metric_key, metric_name in (
                ("frame", "mse", "frame_mse"),
                ("state", "position_mse", "position_mse"),
            ):
                values = np.asarray(bundle[metric_group][metric_key])[:, :horizon]
                curves[(cohort, cell, metric_name)] = np.nanmean(values, axis=0)
                filtered_curves[(cohort, cell, metric_name)] = np.nanmean(
                    values[filtered_indices], axis=0
                )
            summary_rows.append(
                _summary_row(
                    bundle,
                    all_indices,
                    cohort=cohort,
                    cell=cell,
                    horizon=horizon,
                    cond_steps=cond_steps,
                    filter_name="unfiltered",
                )
            )
            summary_rows.append(
                _summary_row(
                    bundle,
                    filtered_indices,
                    cohort=cohort,
                    cell=cell,
                    horizon=horizon,
                    cond_steps=cond_steps,
                    filter_name="paired_union_OOB_filtered",
                )
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "variable_difficulty_summary.csv", summary_rows)
    _write_json(
        output_dir / "paired_union_oob_filter_manifest.json",
        {
            "filter_cells": list(oob_filter_cells),
            "paired_across_cells": cells,
            "removed_episode_ids_by_cohort": removed_by_cohort,
            "removed_episode_ids_by_cohort_and_filter_cell": (
                removed_by_cohort_and_cell
            ),
        },
    )
    suffix = "" if horizon == 100 else "_h960"
    _plot_grid(
        curves,
        output_dir / f"model_by_difficulty_frame_metrics{suffix}.png",
        metric="frame_mse",
        ylabel="Frame MSE",
        cells=cells,
        horizon=horizon,
        title=f"Variable-difficulty rollout ({horizon} frames): frame MSE",
    )
    _plot_grid(
        curves,
        output_dir / f"model_by_difficulty_position_metrics{suffix}.png",
        metric="position_mse",
        ylabel="Position MSE (px^2)",
        cells=cells,
        horizon=horizon,
        title=f"Variable-difficulty rollout ({horizon} frames): position MSE",
    )
    _plot_grid(
        filtered_curves,
        output_dir / f"model_by_difficulty_frame_metrics{suffix}_oob_filtered.png",
        metric="frame_mse",
        ylabel="Frame MSE",
        cells=cells,
        horizon=horizon,
        title=f"Variable-difficulty rollout ({horizon} frames): paired OOB-filtered frame MSE",
    )
    _plot_grid(
        filtered_curves,
        output_dir / f"model_by_difficulty_position_metrics{suffix}_oob_filtered.png",
        metric="position_mse",
        ylabel="Position MSE (px^2)",
        cells=cells,
        horizon=horizon,
        title=f"Variable-difficulty rollout ({horizon} frames): paired OOB-filtered position MSE",
    )
    return bundles, removed_by_cohort, summary_rows


def main() -> None:
    args = parse_args()
    args.eval_root = args.eval_root.resolve()
    args.generated_data_root = args.generated_data_root.resolve()
    cells = list(args.cells)
    unknown = [cell for cell in cells if cell not in CELLS]
    if unknown:
        raise ValueError(f"Unsupported cells: {unknown}")
    oob_filter_cells = list(args.oob_filter_cells)
    if not oob_filter_cells:
        raise ValueError("--oob-filter-cells must contain at least one cell")
    unknown_filter_cells = [
        cell for cell in oob_filter_cells if cell not in cells
    ]
    if unknown_filter_cells:
        raise ValueError(
            "OOB filter cells must be included in --cells: "
            f"{unknown_filter_cells}"
        )

    common_output = (
        args.common_output_dir.resolve()
        if args.common_output_dir
        else args.eval_root / "common_h100_augmented"
    )
    extended_output = (
        args.extended_output_dir.resolve()
        if args.extended_output_dir
        else args.eval_root / "extended_h960_augmented"
    )
    if 100 in args.horizons:
        h100_bundles, _, _ = _summarize_horizon(
            root=args.eval_root / args.h100_subdir,
            output_dir=common_output,
            horizon=100,
            cells=cells,
            cond_steps=args.cond_steps,
            margin=args.oob_penetration_margin_px,
            oob_filter_cells=oob_filter_cells,
            fallback_roots=(
                args.eval_root
                / "common_h100_updated"
                / "evaluations"
                / "generated_h100",
                args.eval_root / args.h960_subdir,
            ),
        )
        aligned_rows, growth_rows = _collision_aligned_rows(
            h100_bundles,
            args.generated_data_root,
            cells,
            args.cond_steps,
        )
        transition_rows = _transition_conditioned_rows(
            h100_bundles,
            args.generated_data_root,
            cells,
            args.cond_steps,
        )
        bootstrap_rows = _bootstrap_rows(
            h100_bundles,
            cells,
            args.cond_steps,
            args.bootstrap_samples,
            args.bootstrap_seed,
        )
        _write_csv(common_output / "collision_timing_and_growth.csv", growth_rows)
        _write_csv(common_output / "transition_conditioned_metrics.csv", transition_rows)
        _write_csv(common_output / "bootstrap_confidence_intervals.csv", bootstrap_rows)
        _plot_collision_aligned(
            aligned_rows,
            common_output / "collision_aligned_frame_error.png",
            metric="frame_mse",
            ylabel="Frame MSE",
            cells=cells,
        )
        _plot_collision_aligned(
            aligned_rows,
            common_output / "collision_aligned_position_error.png",
            metric="position_mse",
            ylabel="Position MSE (px^2)",
            cells=cells,
        )

        readme = [
            "# Structured Variable-Difficulty Augmentation",
            "",
            "This summary combines the four original generated cohorts with four structured additions. Unfiltered results are primary; paired OOB-filtered plots remove the per-cohort union of failures detected for: "
            + ", ".join(CELL_LABELS.get(cell, cell) for cell in oob_filter_cells)
            + ".",
            "",
            "All checkpoint paths are validated as Stage-1 checkpoints.",
        ]
        (common_output / "README.md").write_text("\n".join(readme) + "\n")
        print(f"Wrote augmented H100 outputs to {common_output}")

    if 960 in args.horizons:
        _summarize_horizon(
            root=args.eval_root / args.h960_subdir,
            output_dir=extended_output,
            horizon=960,
            cells=cells,
            cond_steps=args.cond_steps,
            margin=args.oob_penetration_margin_px,
            oob_filter_cells=oob_filter_cells,
            fallback_roots=(),
        )
        print(f"Wrote augmented H960 outputs to {extended_output}")


if __name__ == "__main__":
    main()
