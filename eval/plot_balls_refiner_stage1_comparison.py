#!/usr/bin/env python3
"""Overlay seed-aggregated trajectory refiners on the Stage-1 balls plots."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASELINE_CELLS = (
    ("A", "A"),
    ("B", "B"),
    ("G", "G_v4_warmstart"),
    ("G-abs-pos (older eval)", "G_v4_warmstart_position_only_native_delta_prior"),
    ("A-warmstart", "A_warmstart"),
)

MODE_LABELS = {
    "causal_one_shot": "Causal one-shot",
    "bidirectional_one_shot": "Bidirectional one-shot",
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

DISPLAY_LABELS = {
    "free_flight_acceleration_norm": "Free flight acceleration",
    "free_flight_momentum_step_drift": "Free flight momentum drift",
    "free_flight_kinetic_step_drift": "Free flight kinetic drift",
}

SUMMARY_METRICS = (
    ("frame_mse", "frame", "mean_mse_prediction"),
    ("lpips", "frame", "mean_lpips_prediction"),
    ("position_de", "supervised_state", "position_de_mean"),
    ("position_mse", "supervised_state", "position_mse_mean"),
    ("fde", "supervised_state", "fde"),
    ("velocity_mse", "supervised_state", "velocity_mse_mean"),
    (
        "free_flight_acceleration",
        "physics_unsupervised",
        "free_flight_acceleration_norm",
    ),
    (
        "free_flight_momentum_drift",
        "physics_unsupervised",
        "free_flight_momentum_step_drift",
    ),
    (
        "free_flight_kinetic_drift",
        "physics_unsupervised",
        "free_flight_kinetic_step_drift",
    ),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--refiner-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--comparison-name", required=True)
    parser.add_argument(
        "--horizons", type=int, nargs="+", default=[5, 8, 10, 12, 15]
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["causal_one_shot", "bidirectional_one_shot"],
    )
    parser.add_argument("--run-seeds", type=int, nargs="+", default=[0, 1, 2])
    return parser.parse_args()


def _read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _metric_array(rows, metric):
    values = []
    for row in rows:
        try:
            values.append(float(row[metric]))
        except (KeyError, TypeError, ValueError):
            values.append(math.nan)
    return np.asarray(values, dtype=np.float64)


def _refiner_dir(root, mode, horizon, seed):
    label = (
        f"balls_native_delta__{mode}__train_h{horizon:03d}"
        f"__seed{seed}__best"
    )
    return root / label


def _validate(args):
    missing = []
    for _label, cell in BASELINE_CELLS:
        for _suffix, csv_name, _metrics, _title in PLOT_SPECS:
            path = args.baseline_root / cell / csv_name
            if not path.is_file():
                missing.append(path)
    for mode in args.modes:
        if mode not in MODE_LABELS:
            raise ValueError(f"Unsupported refiner mode: {mode}")
        for horizon in args.horizons:
            for seed in args.run_seeds:
                directory = _refiner_dir(args.refiner_root, mode, horizon, seed)
                for _suffix, csv_name, _metrics, _title in PLOT_SPECS:
                    path = directory / csv_name
                    if not path.is_file():
                        missing.append(path)
                summary = directory / "rollout_eval_summary.json"
                if not summary.is_file():
                    missing.append(summary)
    if missing:
        details = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"Missing comparison inputs:\n{details}")


def _seed_curves(args, rows_by_run, metric, mode, horizon):
    curves = []
    timesteps = None
    for seed in args.run_seeds:
        rows = rows_by_run[(mode, horizon, seed)]
        current_timesteps = np.asarray(
            [int(float(row["timestep"])) for row in rows], dtype=np.int64
        )
        if timesteps is None:
            timesteps = current_timesteps
        elif not np.array_equal(timesteps, current_timesteps):
            raise ValueError(
                f"Timestep mismatch for {mode}, H={horizon}, seed={seed}"
            )
        curves.append(_metric_array(rows, metric))
    values = np.stack(curves, axis=0)
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    mean = np.full(values.shape[1], np.nan, dtype=np.float64)
    np.divide(
        np.where(finite, values, 0.0).sum(axis=0),
        counts,
        out=mean,
        where=counts > 0,
    )
    variance = np.full(values.shape[1], np.nan, dtype=np.float64)
    centered = np.where(finite, values - mean[None, :], 0.0)
    np.divide(
        np.square(centered).sum(axis=0),
        counts,
        out=variance,
        where=counts > 0,
    )
    return timesteps, mean, np.sqrt(variance)


def _plot_spec(args, spec):
    suffix, csv_name, metrics, title = spec
    baseline_rows = {
        cell: _read_csv(args.baseline_root / cell / csv_name)
        for _label, cell in BASELINE_CELLS
    }
    refiner_rows = {
        (mode, horizon, seed): _read_csv(
            _refiner_dir(args.refiner_root, mode, horizon, seed) / csv_name
        )
        for mode in args.modes
        for horizon in args.horizons
        for seed in args.run_seeds
    }
    baseline_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    horizon_colors = plt.get_cmap("viridis")(
        np.linspace(0.12, 0.88, len(args.horizons))
    )
    mode_styles = {
        "causal_one_shot": "-",
        "bidirectional_one_shot": (0, (5, 2)),
    }

    fig, axes = plt.subplots(
        len(metrics),
        1,
        figsize=(15.5, 3.25 * len(metrics)),
        sharex=True,
    )
    if len(metrics) == 1:
        axes = [axes]

    for axis, metric in zip(axes, metrics):
        for index, (label, cell) in enumerate(BASELINE_CELLS):
            rows = baseline_rows[cell]
            timesteps = [int(float(row["timestep"])) for row in rows]
            axis.plot(
                timesteps,
                _metric_array(rows, metric),
                color=baseline_colors[index % len(baseline_colors)],
                linewidth=1.35,
                alpha=0.58,
                label=label,
                zorder=2,
            )

        for mode in args.modes:
            for color, horizon in zip(horizon_colors, args.horizons):
                timesteps, mean, std = _seed_curves(
                    args, refiner_rows, metric, mode, horizon
                )
                label = f"{MODE_LABELS[mode]}, H={horizon}"
                axis.plot(
                    timesteps,
                    mean,
                    color=color,
                    linestyle=mode_styles[mode],
                    linewidth=2.05,
                    label=label,
                    zorder=4,
                )
                axis.fill_between(
                    timesteps,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.045,
                    linewidth=0,
                    zorder=3,
                )

        axis.set_ylabel(
            DISPLAY_LABELS.get(metric, metric.replace("_", " ")), fontsize=11
        )
        axis.tick_params(axis="both", labelsize=10)
        axis.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(),
        unique.keys(),
        loc="center left",
        bbox_to_anchor=(0.735, 0.5),
        fontsize=8.5,
        ncol=1,
        frameon=True,
    )
    axes[-1].set_xlabel("timestep", fontsize=11)
    fig.suptitle(title, fontsize=14, y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 0.72, 0.95))
    output_path = args.output_dir / f"{args.comparison_name}_{suffix}.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}")


def _summary_rows(args):
    rows = []
    for mode in args.modes:
        for horizon in args.horizons:
            values = {name: [] for name, _section, _key in SUMMARY_METRICS}
            for seed in args.run_seeds:
                path = (
                    _refiner_dir(args.refiner_root, mode, horizon, seed)
                    / "rollout_eval_summary.json"
                )
                with path.open() as handle:
                    summary = json.load(handle)
                for name, section, key in SUMMARY_METRICS:
                    values[name].append(float(summary[section][key]))
            row = {
                "mode": mode,
                "mode_label": MODE_LABELS[mode],
                "horizon": horizon,
                "seeds": len(args.run_seeds),
            }
            for name, _section, _key in SUMMARY_METRICS:
                array = np.asarray(values[name], dtype=np.float64)
                row[f"{name}_mean"] = float(np.mean(array))
                row[f"{name}_std"] = float(np.std(array))
            rows.append(row)
    return rows


def _write_summary(args, rows):
    csv_path = args.output_dir / f"{args.comparison_name}_summary.csv"
    fieldnames = ["mode", "mode_label", "horizon", "seeds"]
    for name, _section, _key in SUMMARY_METRICS:
        fieldnames.extend((f"{name}_mean", f"{name}_std"))
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_path = args.output_dir / f"{args.comparison_name}_summary.md"
    header = (
        "| Mode | H | Frame MSE | LPIPS | Position DE | Position MSE | "
        "FDE | Velocity MSE | Free-flight acceleration | Momentum drift | "
        "Kinetic drift |\n"
    )
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"

    def fmt(row, name, digits=4):
        mean = row[f"{name}_mean"]
        std = row[f"{name}_std"]
        return f"{mean:.{digits}f} +/- {std:.{digits}f}"

    with md_path.open("w") as handle:
        handle.write("# Balls trajectory-refiner H100 evaluation\n\n")
        handle.write(
            "Each entry is the mean +/- population standard deviation over the "
            "three seed-specific best checkpoints. All metrics use the full "
            "200-episode validation cohort; lower is better.\n\n"
        )
        handle.write(header)
        handle.write(separator)
        for row in rows:
            handle.write(
                f"| {row['mode_label']} | {row['horizon']} | "
                f"{fmt(row, 'frame_mse', 5)} | {fmt(row, 'lpips', 4)} | "
                f"{fmt(row, 'position_de', 3)} | {fmt(row, 'position_mse', 1)} | "
                f"{fmt(row, 'fde', 3)} | {fmt(row, 'velocity_mse', 3)} | "
                f"{fmt(row, 'free_flight_acceleration', 3)} | "
                f"{fmt(row, 'free_flight_momentum_drift', 4)} | "
                f"{fmt(row, 'free_flight_kinetic_drift', 4)} |\n"
            )
        handle.write(
            "\nThe older G-absolute-position curve in the source plots was "
            "evaluated before the Stage-1 checkpoint was updated. Refiner runs "
            "use source SHA-256 "
            "`7b2aece1ce48bbb843d13177973c3445af4b5c7f943780ebaf2459671f333de3`; "
            "the table therefore reports raw refiner metrics rather than "
            "percentage changes against that older baseline.\n"
        )
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


def main():
    args = parse_args()
    args.baseline_root = args.baseline_root.expanduser().resolve()
    args.refiner_root = args.refiner_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _validate(args)
    for spec in PLOT_SPECS:
        _plot_spec(args, spec)
    _write_summary(args, _summary_rows(args))


if __name__ == "__main__":
    main()
