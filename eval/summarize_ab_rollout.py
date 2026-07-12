#!/usr/bin/env python3
"""Summarize A/B prior-rollout evaluation outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
    return parser.parse_args()


def _read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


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


def _plot_curves(eval_dir, cells, filename, csv_name, metrics, ylabel, title):
    fig, axes = plt.subplots(len(metrics), 1, figsize=(8, 3.0 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]
    for axis, metric in zip(axes, metrics):
        for cell in cells:
            rows = _read_csv(eval_dir / cell / csv_name)
            axis.plot(_timesteps(rows), _to_float(rows, metric), label=cell)
        axis.set_ylabel(metric)
        axis.grid(True, alpha=0.3)
        axis.legend()
    axes[-1].set_xlabel("timestep")
    fig.suptitle(title)
    fig.tight_layout()
    out = eval_dir / filename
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
    summaries = {
        cell: _read_json(eval_dir / cell / "rollout_eval_summary.json")
        for cell in args.cells
    }
    with (eval_dir / "all_rollout_eval_summaries.json").open("w") as handle:
        json.dump(summaries, handle, indent=2, allow_nan=True)

    plots = [
        _plot_curves(
            eval_dir,
            args.cells,
            "A_vs_B_frame_metrics.png",
            "frame_metrics_per_timestep.csv",
            ["mse", "psnr", "ssim", "lpips"],
            "frame metric",
            "A vs B supervised frame-space rollout metrics",
        ),
        _plot_curves(
            eval_dir,
            args.cells,
            "A_vs_B_position_metrics.png",
            "supervised_state_metrics_per_timestep.csv",
            ["position_de", "position_mse", "running_ade", "velocity_mse"],
            "state metric",
            "A vs B supervised object-state rollout metrics",
        ),
        _plot_curves(
            eval_dir,
            args.cells,
            "A_vs_B_physics_metrics.png",
            "physics_unsupervised_metrics_per_timestep.csv",
            [
                "free_flight_acceleration_norm",
                "free_flight_momentum_step_drift",
                "free_flight_kinetic_step_drift",
                "overlap_rate",
            ],
            "physics metric",
            "A vs B unsupervised physics-plausibility metrics",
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
    md.append("# A vs B prior-rollout evaluation\n")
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
    md.append(
        "- If B improves supervised frame/state metrics and unsupervised physics metrics, the free-collision prior is strongly favoured.\n"
        "- If B has worse supervised metrics but better physics metrics, it may be physically plausible but phase/timing-shifted.\n"
        "- If A has better supervised metrics but worse physics metrics, the legacy prior may fit validation videos without learning cleaner physical structure.\n"
        "- If both models have poor slot-health or high duplicate rates, rollout metrics should be interpreted through that failure mode first.\n"
    )

    out = eval_dir / "A_vs_B_summary.md"
    out.write_text("\n".join(md) + "\n")
    print(f"Wrote {out}")
    for plot in plots:
        print(f"Wrote {plot}")


if __name__ == "__main__":
    main()
