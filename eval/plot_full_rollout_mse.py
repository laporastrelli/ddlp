#!/usr/bin/env python3
"""Plot per-timestep rollout MSE results from multiple DDLP checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-plot", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def load_result(path):
    with path.open("r") as handle:
        result = json.load(handle)
    if len(result["timesteps"]) != len(result["mse_by_timestep"]):
        raise ValueError("Mismatched timestep and MSE lengths in {}".format(path))
    return result


def main():
    args = parse_args()
    results = [load_result(path.resolve()) for path in args.inputs]
    horizons = {result["horizon"] for result in results}
    cond_steps_values = {result["cond_steps"] for result in results}
    if len(horizons) != 1:
        raise ValueError("Results have different horizons: {}".format(horizons))
    if len(cond_steps_values) != 1:
        raise ValueError(
            "Results have different conditioning lengths: {}".format(
                cond_steps_values
            )
        )
    horizon = horizons.pop()
    cond_steps = cond_steps_values.pop()

    output_csv = args.output_csv.resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        fieldnames = ["timestep", "phase"] + [
            result["label"] for result in results
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for timestep in range(horizon):
            row = {
                "timestep": timestep,
                "phase": (
                    "conditioning" if timestep < cond_steps else "prediction"
                ),
            }
            for result in results:
                row[result["label"]] = result["mse_by_timestep"][timestep]
            writer.writerow(row)

    fig, axis = plt.subplots(figsize=(11, 6.5))
    for result in results:
        axis.plot(
            result["timesteps"],
            result["mse_by_timestep"],
            linewidth=2.0,
            label=result["label"],
        )
    axis.axvspan(
        -0.5,
        cond_steps - 0.5,
        color="0.85",
        alpha=0.6,
        label="Conditioning frames",
    )
    axis.axvline(
        cond_steps - 0.5,
        color="0.35",
        linestyle="--",
        linewidth=1.2,
    )
    axis.set_xlim(-0.5, horizon - 0.5)
    axis.set_ylim(bottom=0.0)
    axis.set_xlabel("Timestep (0-based)")
    axis.set_ylabel("Pixel MSE")
    axis.set_title(
        "DDLP full-validation rollout MSE ({} conditioning + {} predicted frames)".format(
            cond_steps, horizon - cond_steps
        )
    )
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()

    output_plot = args.output_plot.resolve()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_plot), dpi=180)
    plt.close(fig)
    print("Saved {}".format(output_csv))
    print("Saved {}".format(output_plot))


if __name__ == "__main__":
    main()
