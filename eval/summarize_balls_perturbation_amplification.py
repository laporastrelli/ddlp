#!/usr/bin/env python3
"""Summarize BALLS_INTERACTION perturbation-amplification results."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


DEFAULT_EVAL_DIR = Path("outputs/matrix_a_g/balls/perturbation_amplification")
DEFAULT_CELLS = ["A", "B", "G_v4_warmstart"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    parser.add_argument(
        "--main-mode",
        default="position_velocity",
        choices=["position_velocity", "position_only", "norm_matched_random"],
    )
    parser.add_argument(
        "--plot-modes",
        nargs="+",
        default=["position_velocity", "position_only"],
        choices=["position_velocity", "position_only", "norm_matched_random"],
        help=(
            "Perturbation modes for which to save the full diagnostic plot "
            "family. The main mode keeps the unsuffixed legacy filenames."
        ),
    )
    parser.add_argument(
        "--perturbation-source",
        default="gt_residual",
        choices=["gt_residual", "posterior_residual"],
    )
    parser.add_argument("--comparison-name", default="A_B_G")
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _read_json(path: Path) -> dict[str, object]:
    with path.open() as handle:
        return json.load(handle)


def _display_token(value: object) -> str:
    """Make machine-readable mode/source names friendlier in plot titles."""
    return str(value).replace("_", "-")


def _filename_token(value: object) -> str:
    return "".join(
        char if char.isalnum() or char in {"_", "-"} else "_"
        for char in str(value)
    )


def _to_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def _finite_mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def _finite_std(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.std(ddof=0)) if arr.size else math.nan


def _ratio(numerator: float, denominator: float, eps: float = 1.0e-12) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return math.nan
    return float(numerator / max(float(denominator), eps))


def _aggregate(rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], list[str]]:
    metric_keys = [
        key
        for key in rows[0].keys()
        if key not in {"cell", "perturbation_source", "anchor", "mode"}
        and key not in {"episode_row", "episode_index", "num_steps"}
    ]
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        source = row.get("perturbation_source", "gt_residual")
        groups[(row["cell"], source, row["anchor"], row["mode"])].append(row)

    out = []
    for key, group in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1], int(item[0][2]), item[0][3])):
        cell, source, anchor, mode = key
        agg = {
            "cell": cell,
            "perturbation_source": source,
            "anchor": int(anchor),
            "mode": mode,
            "num_episodes": len(group),
            "num_steps_mean": _finite_mean([_to_float(row["num_steps"]) for row in group]),
        }
        for metric in metric_keys:
            values = [_to_float(row[metric]) for row in group]
            agg[f"{metric}_mean"] = _finite_mean(values)
            agg[f"{metric}_std"] = _finite_std(values)
        agg["aggregate_avoidable_position_error_ratio"] = _ratio(
            agg.get("learned_position_mse_mean", math.nan),
            agg.get("sim_position_mse_mean", math.nan),
        )
        agg["aggregate_avoidable_velocity_error_ratio"] = _ratio(
            agg.get("learned_velocity_mse_mean", math.nan),
            agg.get("sim_velocity_mse_mean", math.nan),
        )
        agg["aggregate_avoidable_frame_error_ratio"] = _ratio(
            agg.get("learned_frame_mse_mean", math.nan),
            agg.get("sim_frame_mse_mean", math.nan),
        )
        out.append(agg)
    return out, metric_keys


def _anchors(rows: list[dict[str, object]]) -> list[int]:
    return sorted({int(row["anchor"]) for row in rows})


def _lookup(
    rows: list[dict[str, object]],
    *,
    cell: str,
    perturbation_source: str,
    mode: str,
) -> dict[int, dict[str, object]]:
    return {
        int(row["anchor"]): row
        for row in rows
        if row["cell"] == cell
        and row.get("perturbation_source", "gt_residual") == perturbation_source
        and row["mode"] == mode
    }


def _series(
    rows: list[dict[str, object]],
    *,
    anchors: list[int],
    cell: str,
    perturbation_source: str,
    mode: str,
    metric: str,
) -> list[float]:
    data = _lookup(
        rows,
        cell=cell,
        perturbation_source=perturbation_source,
        mode=mode,
    )
    return [_to_float(data.get(anchor, {}).get(metric)) for anchor in anchors]


def _plot_error_curves(
    *,
    eval_dir: Path,
    comparison_name: str,
    cells: list[str],
    rows: list[dict[str, object]],
    perturbation_source: str,
    mode: str,
    metric_kind: str,
) -> Path:
    anchors = _anchors(rows)
    if metric_kind == "frame":
        learned_metric = "learned_frame_mse_mean"
        sim_metric = "sim_frame_mse_mean"
        ylabel = "normalized frame MSE"
        filename = f"{comparison_name}_perturbation_amplification_frame_mse.png"
        title = "Perturbation amplification in frame space"
    elif metric_kind == "position":
        learned_metric = "learned_position_mse_mean"
        sim_metric = "sim_position_mse_mean"
        ylabel = "position MSE (px^2)"
        filename = f"{comparison_name}_perturbation_amplification_position_mse.png"
        title = "Perturbation amplification in object-position space"
    else:
        raise ValueError(metric_kind)

    fig, axis = plt.subplots(figsize=(8.5, 5.0))
    for cell in cells:
        learned = _series(
            rows,
            anchors=anchors,
            cell=cell,
            perturbation_source=perturbation_source,
            mode=mode,
            metric=learned_metric,
        )
        sim = _series(
            rows,
            anchors=anchors,
            cell=cell,
            perturbation_source=perturbation_source,
            mode=mode,
            metric=sim_metric,
        )
        axis.plot(anchors, learned, marker="o", linestyle="-", label=f"{cell} learned")
        axis.plot(anchors, sim, marker="s", linestyle="--", label=f"{cell} perturbed sim")
    axis.set_xlabel("anchor timestep h")
    axis.set_ylabel(ylabel)
    axis.set_title(
        f"{title} "
        f"({_display_token(perturbation_source)}, {_display_token(mode)})"
    )
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    out = eval_dir / filename
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _plot_ratio_curves(
    *,
    eval_dir: Path,
    comparison_name: str,
    cells: list[str],
    rows: list[dict[str, object]],
    perturbation_source: str,
    mode: str,
) -> Path:
    anchors = _anchors(rows)
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.0), sharex=True)
    specs = [
        ("aggregate_avoidable_position_error_ratio", "position error ratio"),
        ("aggregate_avoidable_frame_error_ratio", "frame error ratio"),
    ]
    for axis, (metric, ylabel) in zip(axes, specs):
        for cell in cells:
            values = _series(
                rows,
                anchors=anchors,
                cell=cell,
                perturbation_source=perturbation_source,
                mode=mode,
                metric=metric,
            )
            axis.plot(anchors, values, marker="o", label=cell)
        axis.axhline(1.0, color="black", linewidth=1.0, alpha=0.4)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=9)
    axes[-1].set_xlabel("anchor timestep h")
    fig.suptitle(
        f"Learned-prior error / perturbed-simulator error "
        f"({_display_token(perturbation_source)}, {_display_token(mode)})"
    )
    fig.tight_layout()
    out = eval_dir / f"{comparison_name}_avoidable_error_ratio.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _plot_anchor_heatmap(
    *,
    eval_dir: Path,
    comparison_name: str,
    cells: list[str],
    rows: list[dict[str, object]],
    perturbation_source: str,
    mode: str,
) -> Path:
    anchors = _anchors(rows)
    matrix = []
    for cell in cells:
        matrix.append(
            _series(
                rows,
                anchors=anchors,
                cell=cell,
                perturbation_source=perturbation_source,
                mode=mode,
                metric="sim_frame_mse_mean",
            )
        )
    values = np.asarray(matrix, dtype=np.float64)
    fig, axis = plt.subplots(figsize=(8.0, 3.4))
    image = axis.imshow(values, aspect="auto", interpolation="nearest")
    axis.set_xticks(np.arange(len(anchors)))
    axis.set_xticklabels([str(anchor) for anchor in anchors])
    axis.set_yticks(np.arange(len(cells)))
    axis.set_yticklabels(cells)
    axis.set_xlabel("anchor timestep h")
    axis.set_title(
        f"Perturbed-simulator frame MSE heatmap "
        f"({_display_token(perturbation_source)}, {_display_token(mode)})"
    )
    fig.colorbar(image, ax=axis, label="normalized frame MSE")
    fig.tight_layout()
    out = eval_dir / f"{comparison_name}_anchor_sensitivity_heatmap.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _plot_oracle_error(
    *,
    eval_dir: Path,
    comparison_name: str,
    cells: list[str],
    rows: list[dict[str, object]],
    perturbation_source: str,
) -> Path:
    anchors = _anchors(rows)
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.0), sharex=True)
    specs = [
        ("sim_position_mse_mean", "oracle position MSE (px^2)"),
        ("sim_frame_mse_mean", "oracle frame MSE"),
    ]
    for axis, (metric, ylabel) in zip(axes, specs):
        for cell in cells:
            values = _series(
                rows,
                anchors=anchors,
                cell=cell,
                perturbation_source=perturbation_source,
                mode="oracle_replay",
                metric=metric,
            )
            axis.plot(anchors, values, marker="o", label=cell)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=9)
    axes[-1].set_xlabel("anchor timestep h")
    fig.suptitle(
        f"Oracle replay error control ({_display_token(perturbation_source)})"
    )
    fig.tight_layout()
    out = eval_dir / f"{comparison_name}_oracle_replay_error.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _position_mse_per_timestep(
    predicted: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if predicted.shape != target.shape:
        raise ValueError(
            f"Position array shape mismatch: {predicted.shape} != {target.shape}"
        )
    if predicted.ndim != 4 or predicted.shape[-1] != 2:
        raise ValueError(
            "Expected positions shaped [episodes, timesteps, objects, 2], "
            f"got {predicted.shape}"
        )
    squared_distance = np.sum(np.square(predicted - target), axis=-1)
    return np.mean(squared_distance, axis=(0, 2))


def _plot_position_mse_over_common_window(
    *,
    eval_dir: Path,
    inputs_dir: Path,
    comparison_name: str,
    cells: list[str],
    perturbation_source: str,
    mode: str,
    anchors: list[int],
) -> list[Path]:
    outputs = []
    for cell in cells:
        residual_path = inputs_dir / f"{cell}_residuals.npz"
        if not residual_path.is_file():
            raise FileNotFoundError(residual_path)
        with np.load(residual_path, allow_pickle=False) as residuals:
            learned_all = residuals["pred_q_px_xy"]
            gt_all = residuals["gt_q_px_xy"]

            curves = []
            common_steps = None
            for anchor in anchors:
                states_path = (
                    eval_dir
                    / f"model={cell}"
                    / f"source={perturbation_source}"
                    / f"anchor_{anchor:03d}"
                    / mode
                    / "simulated_states.npz"
                )
                if not states_path.is_file():
                    raise FileNotFoundError(states_path)
                with np.load(states_path, allow_pickle=False) as states:
                    episode_rows = states["episode_rows"].astype(np.int64)
                    simulated = states["positions"].astype(np.float64, copy=False)

                num_steps = int(simulated.shape[1])
                if common_steps is None:
                    common_steps = num_steps
                elif num_steps != common_steps:
                    raise ValueError(
                        "Relative-time plots require the same comparison window "
                        f"for every anchor, but {cell}/{mode} has {common_steps} "
                        f"and {num_steps} states. Rerun with --comparison-steps."
                    )
                stop = anchor + num_steps
                if stop > gt_all.shape[1]:
                    raise ValueError(
                        f"Anchor {anchor} plus {num_steps} states exceeds the "
                        f"saved horizon {gt_all.shape[1]} for {cell}"
                    )
                gt = gt_all[episode_rows, anchor:stop]
                learned = learned_all[episode_rows, anchor:stop]
                curves.append(
                    (
                        anchor,
                        _position_mse_per_timestep(learned, gt),
                        _position_mse_per_timestep(simulated, gt),
                    )
                )

        fig, axis = plt.subplots(figsize=(9.2, 5.4))
        colors = plt.get_cmap("tab10")(np.linspace(0.0, 0.8, len(curves)))
        for color, (_, learned_mse, simulated_mse) in zip(colors, curves):
            relative_time = np.arange(learned_mse.size)
            axis.plot(relative_time, learned_mse, color=color, linewidth=2.0)
            axis.plot(
                relative_time,
                simulated_mse,
                color=color,
                linestyle="--",
                linewidth=2.0,
            )

        anchor_handles = [
            Line2D([0], [0], color=color, linewidth=2.5, label=f"h = {anchor}")
            for color, (anchor, _, _) in zip(colors, curves)
        ]
        source_handles = [
            Line2D(
                [0],
                [0],
                color="black",
                linewidth=2.0,
                linestyle="-",
                label=f"{cell} learned rollout",
            ),
            Line2D(
                [0],
                [0],
                color="black",
                linewidth=2.0,
                linestyle="--",
                label="perturbed GT simulator",
            ),
        ]
        anchor_legend = axis.legend(
            handles=anchor_handles,
            title="anchor",
            loc="upper left",
            fontsize=8.5,
            ncol=min(3, len(anchor_handles)),
        )
        axis.add_artist(anchor_legend)
        axis.legend(handles=source_handles, loc="upper right", fontsize=8.5)
        axis.set_xlabel("relative timestep after anchor")
        axis.set_ylabel("position MSE (px^2)")
        axis.set_title(
            "Position MSE over the common rollout window "
            f"({_display_token(perturbation_source)}, {_display_token(mode)})"
        )
        axis.grid(True, alpha=0.3)
        fig.tight_layout()

        cell_suffix = "" if len(cells) == 1 else f"_{_filename_token(cell)}"
        out = eval_dir / (
            f"{comparison_name}{cell_suffix}_position_mse_over_common_window.png"
        )
        fig.savefig(out, dpi=160)
        plt.close(fig)
        outputs.append(out)
    return outputs


def _fmt(value: object, digits: int = 4) -> str:
    value = _to_float(value)
    if not np.isfinite(value):
        return "nan"
    return f"{value:.{digits}f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _summary_rows(
    aggregated: list[dict[str, object]],
    *,
    cells: list[str],
    perturbation_source: str,
    mode: str,
) -> list[list[str]]:
    rows = []
    for cell in cells:
        selected = [
            row
            for row in aggregated
            if row["cell"] == cell and row["mode"] == mode
            and row.get("perturbation_source", "gt_residual") == perturbation_source
        ]
        rows.append(
            [
                cell,
                _fmt(_finite_mean([_to_float(row["learned_position_mse_mean"]) for row in selected]), 3),
                _fmt(_finite_mean([_to_float(row["sim_position_mse_mean"]) for row in selected]), 3),
                _fmt(_finite_mean([_to_float(row["aggregate_avoidable_position_error_ratio"]) for row in selected]), 3),
                _fmt(_finite_mean([_to_float(row["learned_frame_mse_mean"]) for row in selected]), 6),
                _fmt(_finite_mean([_to_float(row["sim_frame_mse_mean"]) for row in selected]), 6),
                _fmt(_finite_mean([_to_float(row["aggregate_avoidable_frame_error_ratio"]) for row in selected]), 3),
                _fmt(_finite_mean([_to_float(row["sim_overlap_mismatch_rate_mean"]) for row in selected]), 4),
            ]
        )
    return rows


def main() -> None:
    args = parse_args()
    eval_dir = args.eval_dir.resolve()
    raw_path = eval_dir / "perturbation_amplification_metrics_raw.csv"
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    raw_rows = _read_csv(raw_path)
    if not raw_rows:
        raise ValueError(f"No metric rows in {raw_path}")
    raw_rows = [row for row in raw_rows if row["cell"] in set(args.cells)]
    raw_rows = [
        row
        for row in raw_rows
        if row.get("perturbation_source", "gt_residual") == args.perturbation_source
    ]
    if not raw_rows:
        raise ValueError(
            f"No rows found for cells={args.cells} and "
            f"perturbation_source={args.perturbation_source}"
        )
    aggregated, metric_keys = _aggregate(raw_rows)
    aggregate_path = eval_dir / "perturbation_amplification_metrics.csv"
    _write_csv(aggregate_path, aggregated)

    run_metadata_path = eval_dir / "perturbation_amplification_run_metadata.json"
    if not run_metadata_path.is_file():
        raise FileNotFoundError(run_metadata_path)
    run_metadata = _read_json(run_metadata_path)
    inputs_dir = Path(str(run_metadata["inputs_dir"])).resolve()

    plot_modes = list(dict.fromkeys([args.main_mode, *args.plot_modes]))
    available_modes = {row["mode"] for row in raw_rows}
    missing_modes = [mode for mode in plot_modes if mode not in available_modes]
    if missing_modes:
        raise ValueError(
            f"Requested plot modes are absent from the evaluation: {missing_modes}. "
            f"Available modes: {sorted(available_modes)}"
        )

    plots = []
    anchors = _anchors(aggregated)
    for mode in plot_modes:
        mode_comparison_name = (
            args.comparison_name
            if mode == args.main_mode
            else f"{args.comparison_name}_{mode}"
        )
        plots.extend(
            [
                _plot_error_curves(
                    eval_dir=eval_dir,
                    comparison_name=mode_comparison_name,
                    cells=args.cells,
                    rows=aggregated,
                    perturbation_source=args.perturbation_source,
                    mode=mode,
                    metric_kind="frame",
                ),
                _plot_error_curves(
                    eval_dir=eval_dir,
                    comparison_name=mode_comparison_name,
                    cells=args.cells,
                    rows=aggregated,
                    perturbation_source=args.perturbation_source,
                    mode=mode,
                    metric_kind="position",
                ),
                _plot_anchor_heatmap(
                    eval_dir=eval_dir,
                    comparison_name=mode_comparison_name,
                    cells=args.cells,
                    rows=aggregated,
                    perturbation_source=args.perturbation_source,
                    mode=mode,
                ),
                _plot_ratio_curves(
                    eval_dir=eval_dir,
                    comparison_name=mode_comparison_name,
                    cells=args.cells,
                    rows=aggregated,
                    perturbation_source=args.perturbation_source,
                    mode=mode,
                ),
            ]
        )
        plots.extend(
            _plot_position_mse_over_common_window(
                eval_dir=eval_dir,
                inputs_dir=inputs_dir,
                comparison_name=mode_comparison_name,
                cells=args.cells,
                perturbation_source=args.perturbation_source,
                mode=mode,
                anchors=anchors,
            )
        )
    plots.append(
        _plot_oracle_error(
            eval_dir=eval_dir,
            comparison_name=args.comparison_name,
            cells=args.cells,
            rows=aggregated,
            perturbation_source=args.perturbation_source,
        )
    )

    summary = {
        "eval_dir": str(eval_dir),
        "raw_metrics": str(raw_path),
        "aggregated_metrics": str(aggregate_path),
        "cells": args.cells,
        "perturbation_source": args.perturbation_source,
        "main_mode": args.main_mode,
        "plot_modes": plot_modes,
        "inputs_dir": str(inputs_dir),
        "metric_keys": metric_keys,
        "plots": [str(path) for path in plots],
    }
    _write_json(eval_dir / "perturbation_amplification_summary.json", summary)

    md = []
    md.append("# Perturbation-Amplification Baseline\n")
    md.append(
        f"The main comparison uses `{args.main_mode}` with "
        f"`{args.perturbation_source}`. For `posterior_residual`, the "
        "learned-prior position and finite-difference velocity residuals are "
        "measured against the posterior-inferred trajectory, then applied to "
        "the corresponding GT simulator object and rolled forward over a "
        "common-length comparison window.\n"
    )
    md.append(
        "Diagnostic plots were generated for: "
        + ", ".join(f"`{mode}`" for mode in plot_modes)
        + ".\n"
    )
    md.append(
        "All anchors use the same number of states; see `num_steps_mean` in "
        "the aggregated CSV. Position and velocity MSE use mean squared "
        "Euclidean distance.\n"
    )
    md.append("## Main Aggregate\n")
    md.append(
        _markdown_table(
            [
                "cell",
                "learned pos MSE",
                "sim pos MSE",
                "pos ratio",
                "learned frame MSE",
                "sim frame MSE",
                "frame ratio",
                "sim overlap mismatch",
            ],
            _summary_rows(
                aggregated,
                cells=args.cells,
                perturbation_source=args.perturbation_source,
                mode=args.main_mode,
            ),
        )
    )
    md.append("\n## Interpretation\n")
    md.append(
        "- Ratio near 1 means the learned-prior error is close to the error "
        "growth induced by injecting its residual into the true simulator.\n"
        "- Ratio much larger than 1 suggests avoidable learned-transition, "
        "slot, or rendering drift beyond simulator sensitivity.\n"
        "- Oracle replay is hard-gated to exactly zero before perturbation "
        "results are accepted.\n"
    )
    md.append("\n## Plots\n")
    for path in plots:
        md.append(f"- [{path.name}]({path.name})")
    md.append(f"\nAggregated CSV: [{aggregate_path.name}]({aggregate_path.name})")
    summary_md = eval_dir / "perturbation_amplification_summary.md"
    summary_md.write_text("\n".join(md) + "\n")

    print(f"Wrote {aggregate_path}")
    print(f"Wrote {summary_md}")
    for plot in plots:
        print(f"Wrote {plot}")


if __name__ == "__main__":
    main()
