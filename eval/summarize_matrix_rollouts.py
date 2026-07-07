#!/usr/bin/env python3
"""Aggregate A-G rollout MSE curves across seeds and plot mean ± std."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in args.inputs:
        result = json.loads(path.read_text())
        key = (
            result["matrix_dataset"],
            result["matrix_stage"],
            result["matrix_cell"],
        )
        groups[key].append(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for dataset in sorted({key[0] for key in groups}):
        for stage in sorted({key[1] for key in groups if key[0] == dataset}):
            selected = {
                cell: groups[(dataset, stage, cell)]
                for cell in "ABCDEFG"
                if (dataset, stage, cell) in groups
            }
            if not selected:
                continue
            fig, axis = plt.subplots(figsize=(11, 6.5))
            csv_path = args.output_dir / f"{dataset}_{stage}_mse.csv"
            rows = []
            for cell, results in selected.items():
                curves = np.asarray(
                    [result["mse_by_timestep"] for result in results],
                    dtype=np.float64,
                )
                mean = curves.mean(axis=0)
                std = curves.std(axis=0)
                timesteps = np.arange(mean.size)
                axis.plot(timesteps, mean, label=f"{cell} (n={len(results)})")
                axis.fill_between(
                    timesteps, mean - std, mean + std, alpha=0.18
                )
                for timestep, (mean_value, std_value) in enumerate(
                    zip(mean, std)
                ):
                    rows.append(
                        {
                            "dataset": dataset,
                            "stage": stage,
                            "cell": cell,
                            "timestep": timestep,
                            "mean_mse": mean_value,
                            "std_mse": std_value,
                            "num_seeds": len(results),
                        }
                    )
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(rows[0]),
                )
                writer.writeheader()
                writer.writerows(rows)
            axis.set_xlabel("Timestep")
            axis.set_ylabel("Pixel MSE")
            axis.set_title(f"{dataset}: A-G {stage} rollout")
            axis.set_ylim(bottom=0)
            axis.grid(alpha=0.25)
            axis.legend(ncol=2)
            fig.tight_layout()
            fig.savefig(
                args.output_dir / f"{dataset}_{stage}_mse.png",
                dpi=180,
            )
            plt.close(fig)


if __name__ == "__main__":
    main()
