#!/usr/bin/env python3
"""Create eight-cohort first-step residual-scaling comparison figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


CELL = "G_v4_warmstart_position_only_native_delta_prior"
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
COHORT_LABELS = {
    "easy_structured": "Synchronized parallel\nno collisions",
    "structured_parallel_staggered": "Staggered parallel\nno collisions",
    "structured_crossing_collision_free": "Crossing paths\nno collisions",
    "generated_not_delayed_le10": "Generated collision\nframes 1-10",
    "controlled_medium_speed3_tilted": (
        "Synchronized near-parallel\ncollision 50-70"
    ),
    "controlled_parallel_staggered_50_70": (
        "Staggered near-parallel\ncollision 50-70"
    ),
    "controlled_crossing_50_70": "Crossing paths\ncollision 50-70",
    "generated_delayed_11_20": "Generated collision\nframes 11-20",
}
VIEWS = {
    "comparison": "unfiltered",
    "comparison_oob_filtered": "OOB filtered",
}
STATE_SUBSETS = {
    "all": "all anchor states",
    "free_flight": "free-flight anchor states",
    "collision_conditioned": "collision-conditioned anchor states",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cohorts", nargs="+", default=list(COHORTS))
    parser.add_argument(
        "--views",
        nargs="+",
        choices=tuple(VIEWS),
        default=list(VIEWS),
    )
    parser.add_argument(
        "--state-subsets",
        nargs="+",
        choices=tuple(STATE_SUBSETS),
        default=["all"],
    )
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _metric_curves(
    rows: list[dict[str, str]], metric: str, state_subset: str
) -> tuple[np.ndarray, dict[tuple[str, float], np.ndarray], int]:
    selected = [
        row
        for row in rows
        if row["subset"] == state_subset
        and row["metric"] == metric
        and row["source"] in {"simulator", "direct_g"}
    ]
    if not selected:
        return np.asarray([], dtype=np.float64), {}, 0
    episode_counts = {int(row["num_episodes"]) for row in selected}
    if len(episode_counts) != 1:
        raise ValueError(
            f"Inconsistent episode counts for subset={state_subset}: "
            f"{sorted(episode_counts)}"
        )
    scales = np.asarray(
        sorted({float(row["residual_scale"]) for row in selected}),
        dtype=np.float64,
    )
    curves: dict[tuple[str, float], np.ndarray] = {}
    for source in ("simulator", "direct_g"):
        for scale in scales:
            values = sorted(
                (
                    int(row["relative_timestep"]),
                    float(row["mean"]),
                )
                for row in selected
                if row["source"] == source
                and float(row["residual_scale"]) == float(scale)
            )
            if not values:
                raise ValueError(
                    f"Missing {metric} curve for {source}, alpha={scale:g}"
                )
            expected = np.arange(len(values), dtype=np.int64)
            actual = np.asarray([item[0] for item in values], dtype=np.int64)
            if not np.array_equal(actual, expected):
                raise ValueError(
                    f"Non-contiguous relative timesteps for {source}, "
                    f"alpha={scale:g}"
                )
            curves[(source, float(scale))] = np.asarray(
                [item[1] for item in values], dtype=np.float64
            )
    return scales, curves, episode_counts.pop()


def _plot_grid(
    *,
    experiment_root: Path,
    output_path: Path,
    cohorts: list[str],
    view: str,
    metric: str,
    state_subset: str,
) -> None:
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(20, 9),
        sharex=True,
        sharey=True,
    )
    colors = None
    reference_scales = None
    for axis, cohort in zip(axes.flat, cohorts):
        rows = _read_csv(
            experiment_root / cohort / view / "scaled_response_curves.csv"
        )
        scales, curves, num_episodes = _metric_curves(
            rows,
            metric,
            state_subset,
        )
        title = COHORT_LABELS.get(cohort, cohort)
        if num_episodes == 0:
            axis.text(
                0.5,
                0.5,
                "No episodes in subset",
                ha="center",
                va="center",
                transform=axis.transAxes,
                fontsize=10,
            )
            axis.set_title(f"{title}\n(n=0)", fontsize=10)
            axis.grid(alpha=0.25)
            axis.set_xlabel("Relative timestep after first forecast")
            continue
        if reference_scales is None:
            reference_scales = scales
            colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(scales)))
        else:
            np.testing.assert_allclose(
                scales, reference_scales, rtol=0.0, atol=0.0
            )
        for index, scale in enumerate(scales):
            simulator = curves[("simulator", float(scale))]
            direct = curves[("direct_g", float(scale))]
            time = np.arange(simulator.shape[0])
            axis.plot(
                time,
                simulator,
                color=colors[index],
                linestyle="--",
                linewidth=1.5,
            )
            axis.plot(
                time,
                direct,
                color=colors[index],
                linestyle="-",
                linewidth=1.5,
            )
        axis.set_title(f"{title}\n(n={num_episodes})", fontsize=10)
        axis.grid(alpha=0.25)
        axis.set_xlabel("Relative timestep after first forecast")
    axes[0, 0].set_ylabel(
        "Frame MSE" if metric == "frame" else "Position MSE (px^2)"
    )
    axes[1, 0].set_ylabel(
        "Frame MSE" if metric == "frame" else "Position MSE (px^2)"
    )
    if reference_scales is None or colors is None:
        raise ValueError(f"No data found for state subset {state_subset}")
    alpha_handles = [
        Line2D([0], [0], color=colors[index], label=f"alpha={scale:g}")
        for index, scale in enumerate(reference_scales)
    ]
    source_handles = [
        Line2D([0], [0], color="black", linestyle="--", label="True simulator"),
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="-",
            label="Direct G absolute position",
        ),
    ]
    fig.legend(
        handles=[*alpha_handles, *source_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=5,
        fontsize=9,
        frameon=False,
    )
    metric_label = "frame-MSE" if metric == "frame" else "position-MSE"
    fig.suptitle(
        "First-step posterior-residual scaling: simulator versus "
        f"G absolute position: {metric_label} response "
        f"({VIEWS[view]}, {STATE_SUBSETS[state_subset]})",
        fontsize=15,
        y=0.995,
    )
    fig.subplots_adjust(
        left=0.055,
        right=0.99,
        bottom=0.08,
        top=0.82,
        wspace=0.08,
        hspace=0.34,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    root = args.experiment_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "comparison_all_cohorts"
    )
    cohorts = list(args.cohorts)
    if len(cohorts) != 8:
        raise ValueError(f"Expected eight cohorts, got {len(cohorts)}")

    state_subsets = list(args.state_subsets)
    combined_rows: list[dict[str, object]] = []
    output_dirs = {}
    for state_subset in state_subsets:
        subset_output_dir = (
            output_dir
            if state_subsets == ["all"]
            else output_dir / f"subset={state_subset}"
        )
        output_dirs[state_subset] = str(subset_output_dir)
        for view in args.views:
            suffix = "" if view == "comparison" else "_oob_filtered"
            for metric in ("frame", "position"):
                _plot_grid(
                    experiment_root=root,
                    output_path=(
                        subset_output_dir
                        / f"simulator_vs_G_{metric}_response_first_timestep{suffix}.png"
                    ),
                    cohorts=cohorts,
                    view=view,
                    metric=metric,
                    state_subset=state_subset,
                )
            for cohort in cohorts:
                rows = _read_csv(
                    root / cohort / view / "scaled_response_metrics.csv"
                )
                for row in rows:
                    if row["subset"] == state_subset:
                        combined_rows.append(
                            {"cohort": cohort, "view": VIEWS[view], **row}
                        )

    _write_csv(output_dir / "scaled_response_metrics_all_cohorts.csv", combined_rows)
    metadata = {
        "cell": CELL,
        "experiment_root": str(root),
        "cohorts": cohorts,
        "views": {view: VIEWS[view] for view in args.views},
        "state_subsets": state_subsets,
        "state_subset_output_dirs": output_dirs,
        "position_metric": "mean squared Euclidean distance in pixel coordinates",
        "frame_metric": "mean normalized RGB pixel MSE",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scaled_response_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"Wrote combined residual-scaling results to {output_dir}")


if __name__ == "__main__":
    main()
