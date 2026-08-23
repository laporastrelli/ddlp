#!/usr/bin/env python3
"""Plot rollout metric CSVs from arbitrary evaluation directories."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DISPLAY_LABELS = {
    "free_flight_acceleration_norm": "Free flight acceleration",
    "free_flight_momentum_step_drift": "Free flight momentum drift",
    "free_flight_kinetic_step_drift": "Free flight kinetic drift",
}

PLOT_SPECS = (
    (
        "frame_metrics",
        "frame_metrics_per_timestep.csv",
        ("mse", "psnr", "ssim", "lpips"),
        "Supervised frame-space rollout metrics",
    ),
    (
        "position_metrics",
        "supervised_state_metrics_per_timestep.csv",
        ("position_de", "position_mse", "running_ade", "velocity_mse"),
        "Supervised object-state rollout metrics",
    ),
    (
        "physics_metrics",
        "physics_unsupervised_metrics_per_timestep.csv",
        (
            "free_flight_acceleration_norm",
            "free_flight_momentum_step_drift",
            "free_flight_kinetic_step_drift",
        ),
        "Unsupervised physics-plausibility metrics",
    ),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        action="append",
        required=True,
        metavar="LABEL=DIR",
        help=(
            "Add a labeled metric directory. Repeat for each plotted model. "
            "Directories must contain the three per-timestep metric CSVs."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--comparison-name", required=True)
    parser.add_argument(
        "--sample-note",
        default="",
        help="Optional cohort note appended to each plot title.",
    )
    return parser.parse_args()


def _parse_series(entries):
    series = []
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"--series must have form LABEL=DIR, got {entry!r}")
        label, directory = entry.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"--series label must be non-empty: {entry!r}")
        series.append((label, Path(directory).expanduser().resolve()))
    return series


def _read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def _to_float(rows, key):
    values = []
    for row in rows:
        try:
            values.append(float(row.get(key, "")))
        except (TypeError, ValueError):
            values.append(math.nan)
    return values


def _series_group(label):
    group = label.lower()
    group = re.sub(r"\b(stage[- ]?1|finetuned|best)\b", " ", group)
    group = re.sub(r"[^a-z0-9]+", " ", group)
    return " ".join(group.split()) or label.lower()


def _series_styles(series):
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    group_colors = {}
    styles = {}
    for label, _directory in series:
        group = _series_group(label)
        if group not in group_colors:
            group_colors[group] = colors[len(group_colors) % len(colors)]
        styles[label] = {
            "color": group_colors[group],
            "linestyle": "--" if "finetuned" in label.lower() else "-",
            "linewidth": 2.1 if "finetuned" in label.lower() else 1.8,
        }
    return styles


def _validate_inputs(series):
    missing = []
    for label, directory in series:
        for _suffix, csv_name, _metrics, _title in PLOT_SPECS:
            path = directory / csv_name
            if not path.is_file():
                missing.append(f"{label}: {path}")
    if missing:
        raise FileNotFoundError(
            "Missing per-timestep metric CSVs:\n  " + "\n  ".join(missing)
        )


def _plot(output_dir, comparison_name, sample_note, series, spec, styles):
    suffix, csv_name, metrics, title = spec
    rows_by_label = {
        label: _read_csv(directory / csv_name) for label, directory in series
    }
    fig, axes = plt.subplots(
        len(metrics),
        1,
        figsize=(9.5, 3.1 * len(metrics)),
        sharex=True,
    )
    if len(metrics) == 1:
        axes = [axes]
    for axis, metric in zip(axes, metrics):
        for label, _directory in series:
            rows = rows_by_label[label]
            timesteps = [int(float(row["timestep"])) for row in rows]
            axis.plot(
                timesteps,
                _to_float(rows, metric),
                label=label,
                **styles[label],
            )
        axis.set_ylabel(
            DISPLAY_LABELS.get(metric, metric.replace("_", " ")),
            fontsize=12,
        )
        axis.tick_params(axis="both", labelsize=11)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=9, ncol=2)
    axes[-1].set_xlabel("timestep", fontsize=12)
    plot_title = f"{title}\n({sample_note})" if sample_note else title
    fig.suptitle(plot_title, fontsize=14)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    output_path = output_dir / f"{comparison_name}_{suffix}.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Wrote {output_path}")


def main():
    args = parse_args()
    series = _parse_series(args.series)
    _validate_inputs(series)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    styles = _series_styles(series)
    for spec in PLOT_SPECS:
        _plot(
            args.output_dir,
            args.comparison_name,
            args.sample_note,
            series,
            spec,
            styles,
        )


if __name__ == "__main__":
    main()
