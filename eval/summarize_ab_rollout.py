#!/usr/bin/env python3
"""Summarize prior-rollout evaluation outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _safe_name(value):
    out = []
    for char in str(value):
        out.append(char if char.isalnum() or char in "._-" else "_")
    return "".join(out).strip("_") or "rollout_eval"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls/rollout_eval"
        ),
    )
    parser.add_argument("--cells", nargs="+", default=["A", "B"])
    parser.add_argument(
        "--comparison-name",
        default=None,
        help=(
            "Filename prefix for summary outputs. Defaults to A_vs_B for the "
            "default A/B comparison, otherwise a sanitized join of --cells."
        ),
    )
    parser.add_argument(
        "--cell-dir",
        action="append",
        default=[],
        metavar="CELL=DIR",
        help=(
            "Read one cell's metric files from DIR instead of <eval-dir>/<CELL>. "
            "DIR must contain rollout_eval_summary.json and the per-timestep CSVs."
        ),
    )
    return parser.parse_args()


def _read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def _parse_cell_dirs(entries, cells, eval_dir):
    cell_dirs = {cell: eval_dir / cell for cell in cells}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"--cell-dir must have form CELL=DIR, got {entry!r}")
        cell, directory = entry.split("=", 1)
        cell = cell.strip()
        if cell not in cell_dirs:
            raise ValueError(
                f"--cell-dir specified {cell!r}, but --cells are {cells}"
            )
        cell_dirs[cell] = Path(directory).expanduser().resolve()
    return cell_dirs


def _to_float(values, key):
    out = []
    for row in values:
        value = row.get(key, "")
        try:
            out.append(float(value))
        except Exception:
            out.append(math.nan)
    return out


def _timesteps(rows):
    return [int(float(row["timestep"])) for row in rows]


DISPLAY_LABELS = {
    "free_flight_acceleration_norm": "Free flight acceleration",
    "free_flight_momentum_step_drift": "Free flight momentum drift",
    "free_flight_kinetic_step_drift": "Free flight kinetic drift",
}


def _plot_curves(output_dir, cells, cell_dirs, filename, csv_name, metrics, ylabel, title):
    fig, axes = plt.subplots(len(metrics), 1, figsize=(8, 3.0 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]
    for axis, metric in zip(axes, metrics):
        for cell in cells:
            rows = _read_csv(cell_dirs[cell] / csv_name)
            axis.plot(_timesteps(rows), _to_float(rows, metric), label=cell)
        axis.set_ylabel(DISPLAY_LABELS.get(metric, metric.replace("_", " ")), fontsize=12)
        axis.tick_params(axis="both", labelsize=11)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=11)
    axes[-1].set_xlabel("timestep", fontsize=12)
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    out = output_dir / filename
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    try:
        value = float(value)
    except Exception:
        return str(value)
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def _markdown_table(headers, rows):
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    args = parse_args()
    eval_dir = args.eval_dir.resolve()
    if args.comparison_name:
        comparison_name = _safe_name(args.comparison_name)
    elif args.cells == ["A", "B"]:
        comparison_name = "A_vs_B"
    else:
        comparison_name = _safe_name("_vs_".join(args.cells))
    comparison_title = " vs ".join(args.cells)
    cell_dirs = _parse_cell_dirs(args.cell_dir, args.cells, eval_dir)
    missing_summaries = [
        (cell, cell_dirs[cell] / "rollout_eval_summary.json")
        for cell in args.cells
        if not (cell_dirs[cell] / "rollout_eval_summary.json").is_file()
    ]
    if missing_summaries:
        details = "\n".join(f"  {cell}: {path}" for cell, path in missing_summaries)
        raise FileNotFoundError(
            "Missing rollout evaluation summaries required for plotting:\n"
            f"{details}\n"
            "Run the corresponding rollout evaluation or finetuned checkpoint "
            "summarizer/augmentation step before plotting."
        )
    summaries = {
        cell: _read_json(cell_dirs[cell] / "rollout_eval_summary.json")
        for cell in args.cells
    }
    with (eval_dir / "all_rollout_eval_summaries.json").open("w") as handle:
        json.dump(summaries, handle, indent=2, allow_nan=True)

    plots = [
        _plot_curves(
            eval_dir,
            args.cells,
            cell_dirs,
            f"{comparison_name}_frame_metrics.png",
            "frame_metrics_per_timestep.csv",
            ["mse", "psnr", "ssim", "lpips"],
            "frame metric",
            f"{comparison_title} supervised frame-space rollout metrics",
        ),
        _plot_curves(
            eval_dir,
            args.cells,
            cell_dirs,
            f"{comparison_name}_position_metrics.png",
            "supervised_state_metrics_per_timestep.csv",
            ["position_de", "position_mse", "running_ade", "velocity_mse"],
            "state metric",
            f"{comparison_title} supervised object-state rollout metrics",
        ),
        _plot_curves(
            eval_dir,
            args.cells,
            cell_dirs,
            f"{comparison_name}_physics_metrics.png",
            "physics_unsupervised_metrics_per_timestep.csv",
            [
                "free_flight_acceleration_norm",
                "free_flight_momentum_step_drift",
                "free_flight_kinetic_step_drift",
            ],
            "physics metric",
            f"{comparison_title} unsupervised physics-plausibility metrics",
        ),
    ]

    rows = []
    for cell in args.cells:
        s = summaries[cell]
        rows.append(
            [
                cell,
                _fmt(s["frame"].get("mean_mse_prediction"), 6),
                _fmt(s["frame"].get("mean_lpips_prediction"), 4),
                _fmt(s["supervised_state"].get("position_de_mean"), 3),
                _fmt(s["supervised_state"].get("fde"), 3),
                _fmt(s["supervised_state"].get("velocity_mse_mean"), 4),
                _fmt(s["physics_unsupervised"].get("free_flight_momentum_step_drift"), 4),
                _fmt(s["physics_unsupervised"].get("off_contact_impulse_ratio"), 4),
            ]
        )

    md = []
    md.append(f"# {comparison_title} prior-rollout evaluation\n")
    md.append("This report separates exact supervised validation prediction from unsupervised physical plausibility of the generated latent trajectory.\n")
    md.append("## Headline metrics\n")
    md.append(
        _markdown_table(
            [
                "cell",
                "pred MSE",
                "pred LPIPS",
                "pos DE px",
                "FDE px",
                "vel MSE",
                "free momentum drift",
                "off-contact impulse",
            ],
            rows,
        )
    )
    md.append("\n## Slot selection\n")
    slot_rows = []
    for cell in args.cells:
        slot = summaries[cell]["slot_selection"]
        oracle = slot.get("oracle_upper_bound", {})
        slot_rows.append(
            [
                cell,
                slot.get("selection_rule", ""),
                _fmt(slot.get("mean_min_selected_distance_px"), 2),
                _fmt(oracle.get("oracle_best3_all3_6px"), 3),
                _fmt(oracle.get("oracle_best3_mean_error_px"), 3),
            ]
        )
    md.append(
        _markdown_table(
            [
                "cell",
                "active-slot rule",
                "mean min selected distance px",
                "oracle all-3 ≤6px",
                "oracle mean err px",
            ],
            slot_rows,
        )
    )
    md.append("\n## Plots\n")
    for plot in plots:
        md.append(f"- [{plot.name}]({plot.name})")
    md.append("\n## Interpretation guide\n")
    if args.cells == ["A", "B"]:
        md.append(
            "- If B improves supervised frame/state metrics and unsupervised physics metrics, the free-collision prior is strongly favoured.\n"
            "- If B has worse supervised metrics but better physics metrics, it may be physically plausible but phase/timing-shifted.\n"
            "- If A has better supervised metrics but worse physics metrics, the legacy prior may fit validation videos without learning cleaner physical structure.\n"
            "- If both models have poor slot-health or high duplicate rates, rollout metrics should be interpreted through that failure mode first.\n"
        )
    else:
        md.append(
            "- Compare frame metrics for image-space rollout fidelity.\n"
            "- Compare position/velocity metrics for object-state rollout quality and identity stability.\n"
            "- Compare physics metrics for unsupervised plausibility of the generated latent trajectory.\n"
            "- For one-to-one formulations, prefer direct all-slot evaluation and inspect identity-position error together with duplicate rates.\n"
        )

    out = eval_dir / f"{comparison_name}_summary.md"
    out.write_text("\n".join(md) + "\n")
    print(f"Wrote {out}")
    for plot in plots:
        print(f"Wrote {plot}")


if __name__ == "__main__":
    main()
