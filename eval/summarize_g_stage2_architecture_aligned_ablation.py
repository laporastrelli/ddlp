#!/usr/bin/env python3
"""Aggregate architecture-aligned G Stage-2 rollout evaluations by seed."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


DEFAULT_CELLS = [
    "G_v4_warmstart",
    "G_v4_warmstart_position_only_native_delta_prior",
]
SCORE_METRICS = [
    ("pred_mse", 1.0),
    ("pred_lpips", 1.0),
    ("pos_de_px", 1.0),
    ("fde_px", 0.5),
    ("velocity_mse", 0.5),
]
MEAN_METRICS = [
    "pred_mse",
    "pred_lpips",
    "pos_de_px",
    "fde_px",
    "velocity_mse",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep-root",
        action="append",
        type=Path,
        required=True,
        help="Evaluation sweep containing finetune_checkpoint_sweep_ranked.csv.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    return parser.parse_args()


def _float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _mean(rows, key):
    values = [_float(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return statistics.mean(values) if values else math.nan


def _std(rows, key):
    values = [_float(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _phase(stage):
    parts = Path(stage).parts
    for candidate in ("learning_rate", "lr_expand", "pipeline_control"):
        if candidate in parts:
            return candidate
    return "unknown"


def _read_rows(sweep_roots, cells):
    rows = []
    for root in sweep_roots:
        path = root / "finetune_checkpoint_sweep_ranked.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing ranked sweep CSV: {path}")
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("source_type") != "finetuned":
                    continue
                if row.get("cell") not in cells:
                    continue
                if row.get("checkpoint_kind") != "best":
                    continue
                row = dict(row)
                row["phase"] = _phase(row.get("stage", ""))
                rows.append(row)
    if not rows:
        raise RuntimeError("No finetuned best-checkpoint rows were found")
    return rows


def _rebase_scores_to_sweep_initialization(rows):
    sources = {}
    for cell in {row["cell"] for row in rows}:
        initial = [
            row
            for row in rows
            if row["cell"] == cell
            and int(_float(row.get("checkpoint_epoch"))) == -1
        ]
        if not initial:
            continue
        reference = initial[0]
        sources[cell] = {
            metric: _float(reference.get(metric))
            for metric, _weight in SCORE_METRICS
        }

    total_weight = sum(weight for _metric, weight in SCORE_METRICS)
    for row in rows:
        source = sources.get(row["cell"])
        if source is None:
            row["normalized_score"] = _float(
                row.get("weighted_score_vs_stage1")
            )
            row["score_baseline"] = "external_stage1"
            continue
        weighted = 0.0
        for metric, weight in SCORE_METRICS:
            denominator = source[metric]
            if not math.isfinite(denominator) or abs(denominator) <= 1e-12:
                raise ValueError(
                    f"Invalid initialization baseline for {row['cell']} "
                    f"metric {metric}: {denominator}"
                )
            weighted += weight * _float(row.get(metric)) / denominator
        row["normalized_score"] = weighted / total_weight
        row["score_baseline"] = "sweep_initialization"
    return sources


def _aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        horizon = int(float(row["checkpoint_horizon"]))
        lr = _float(row.get("stage2_lr"))
        grouped[(row["cell"], row["phase"], horizon, lr)].append(row)

    summaries = []
    for (cell, phase, horizon, lr), group in sorted(grouped.items()):
        rankable = [
            row
            for row in group
            if math.isfinite(_float(row.get("normalized_score")))
        ]
        best = min(
            rankable,
            key=lambda row: _float(row["normalized_score"]),
        )
        summary = {
            "cell": cell,
            "phase": phase,
            "horizon": horizon,
            "learning_rate": lr,
            "num_seeds": len(group),
            "init_selected": sum(
                int(_float(row.get("checkpoint_epoch"))) == -1
                for row in group
            ),
            "score_baseline": best["score_baseline"],
            "score_mean": _mean(group, "normalized_score"),
            "score_std": _std(group, "normalized_score"),
            "score_best": _float(best["normalized_score"]),
            "best_seed": int(float(best["stage2_run_seed"])),
            "best_checkpoint_epoch": int(float(best["checkpoint_epoch"])),
            "best_stage": best["stage"],
            "best_checkpoint_path": best["checkpoint_path"],
        }
        for metric in MEAN_METRICS:
            summary[f"{metric}_mean"] = _mean(group, metric)
        summaries.append(summary)
    return summaries


def _select_learning_rates(summaries):
    candidates = defaultdict(list)
    for row in summaries:
        if row["phase"] == "learning_rate" and row["horizon"] == 5:
            candidates[row["cell"]].append(row)
    selected = {}
    for cell, rows in candidates.items():
        best_observed = min(
            rows,
            key=lambda row: (
                row["score_mean"],
                row["score_std"],
                row["learning_rate"],
            ),
        )
        improving = [
            row
            for row in rows
            if row["score_mean"] < 1.0 - 1e-6
            and row["init_selected"] < row["num_seeds"]
        ]
        if not improving:
            selected[cell] = {
                "status": "no_mean_rollout_improvement",
                "learning_rate": None,
                "best_observed_learning_rate": best_observed[
                    "learning_rate"
                ],
                "score_mean": best_observed["score_mean"],
                "score_std": best_observed["score_std"],
                "num_seeds": best_observed["num_seeds"],
                "init_selected": best_observed["init_selected"],
            }
            continue
        best = min(
            improving,
            key=lambda row: (
                row["score_mean"],
                row["score_std"],
                row["learning_rate"],
            ),
        )
        selected[cell] = {
            "status": "selected",
            "learning_rate": best["learning_rate"],
            "score_mean": best["score_mean"],
            "score_std": best["score_std"],
            "num_seeds": best["num_seeds"],
            "init_selected": best["init_selected"],
        }
    return selected


def _format(value, digits=6):
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}g}"


def _write_csv(path, summaries):
    fields = list(summaries[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)


def _write_markdown(path, summaries, selected):
    lines = [
        "# Architecture-Aligned Stage-2 Ablation",
        "",
        "Lower normalized rollout score is better; 1.0 matches Stage 1.",
        "When available, 1.0 is the immutable no-update sweep initialization; "
        "otherwise it is the external Stage-1 baseline.",
        "Learning rates are selected by mean score across seeds.",
        "",
        "| cell | phase | H | LR | seeds | init | mean score | std | best |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            "| {cell} | {phase} | {horizon} | {lr} | {num_seeds} | "
            "{init_selected} | {mean} | {std} | {best} |".format(
                cell=row["cell"],
                phase=row["phase"],
                horizon=row["horizon"],
                lr=_format(row["learning_rate"], 3),
                num_seeds=row["num_seeds"],
                init_selected=row["init_selected"],
                mean=_format(row["score_mean"]),
                std=_format(row["score_std"]),
                best=_format(row["score_best"]),
            )
        )
    if selected:
        lines.extend(["", "## Selected Learning Rates", ""])
        for cell, row in selected.items():
            if row["learning_rate"] is None:
                lines.append(
                    f"- `{cell}`: no learning rate improved mean rollout "
                    f"performance (best observed score "
                    f"{_format(row['score_mean'])}, with "
                    f"{row['init_selected']}/{row['num_seeds']} no-update "
                    "checkpoints)."
                )
            else:
                lines.append(
                    f"- `{cell}`: `{_format(row['learning_rate'], 3)}` "
                    f"(mean score {_format(row['score_mean'])})"
                )
    path.write_text("\n".join(lines) + "\n")


def _cell_label(cell):
    if cell == "G_v4_warmstart":
        return "Standard G"
    if cell == "G_v4_warmstart_position_only_native_delta_prior":
        return "Native-delta G"
    return cell.replace("_", " ")


def _plot_phase(path, summaries, phase, x_key, x_label):
    phase_rows = [row for row in summaries if row["phase"] == phase]
    if not phase_rows:
        return False
    import matplotlib.pyplot as plt

    cells = list(dict.fromkeys(row["cell"] for row in phase_rows))
    figure, axes = plt.subplots(
        1,
        len(cells),
        figsize=(6.2 * len(cells), 4.2),
        squeeze=False,
        sharey=True,
    )
    for axis, cell in zip(axes[0], cells):
        rows = sorted(
            (row for row in phase_rows if row["cell"] == cell),
            key=lambda row: row[x_key],
        )
        x = [row[x_key] for row in rows]
        y = [row["score_mean"] for row in rows]
        yerr = [row["score_std"] for row in rows]
        axis.errorbar(x, y, yerr=yerr, marker="o", capsize=4, linewidth=1.8)
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        axis.set_title(_cell_label(cell))
        axis.set_xlabel(x_label)
        axis.grid(alpha=0.25)
        if x_key == "learning_rate":
            axis.set_xscale("log")
    axes[0, 0].set_ylabel("Normalized 100-frame rollout score")
    title = (
        "Architecture-aligned learning-rate sweep"
        if phase == "learning_rate"
        else "Architecture-aligned rollout-horizon sweep"
    )
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return True


def main():
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(
        [path.resolve() for path in args.sweep_root],
        args.cells,
    )
    _rebase_scores_to_sweep_initialization(rows)
    summaries = _aggregate(rows)
    selected = _select_learning_rates(summaries)

    grouped_csv = output_dir / "architecture_aligned_ablation_grouped.csv"
    selected_json = output_dir / "architecture_aligned_best_learning_rates.json"
    summary_md = output_dir / "architecture_aligned_ablation_summary.md"
    lr_plot = output_dir / "architecture_aligned_learning_rate_sweep.png"
    horizon_plot = output_dir / "architecture_aligned_horizon_sweep.png"
    _write_csv(grouped_csv, summaries)
    selected_json.write_text(json.dumps(selected, indent=2) + "\n")
    _write_markdown(summary_md, summaries, selected)
    wrote_lr_plot = _plot_phase(
        lr_plot,
        summaries,
        "learning_rate",
        "learning_rate",
        "Learning rate",
    )
    wrote_horizon_plot = _plot_phase(
        horizon_plot,
        summaries,
        "lr_expand",
        "horizon",
        "Finetuning horizon",
    )
    print(f"Wrote {grouped_csv}")
    print(f"Wrote {selected_json}")
    print(f"Wrote {summary_md}")
    if wrote_lr_plot:
        print(f"Wrote {lr_plot}")
    if wrote_horizon_plot:
        print(f"Wrote {horizon_plot}")


if __name__ == "__main__":
    main()
