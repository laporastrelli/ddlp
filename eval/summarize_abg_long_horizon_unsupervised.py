#!/usr/bin/env python3
"""Summarize A/B/G long-horizon target-free rollout evaluations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    f"/tmp/matplotlib-{os.environ.get('USER', 'ddlp')}",
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


DEFAULT_EVAL_DIR = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls/"
    "rollout_eval_long_horizon_960"
)

PHYSICS_METRICS = [
    "free_flight_acceleration_norm",
    "free_flight_momentum_step_drift",
    "free_flight_kinetic_step_drift",
    "kinetic_energy",
]

FRAME_UNSUP_METRICS = [
    "missing_component_rate",
    "visible_component_count",
    "extra_component_rate",
]

DISPLAY_LABELS = {
    "foreground_area_px": "foreground area px",
    "foreground_contrast": "foreground contrast",
    "visible_component_count": "visible components",
    "missing_component_rate": "missing component rate",
    "extra_component_rate": "extra component rate",
    "mean_component_aspect_ratio": "component aspect ratio",
    "component_area_cv": "component area CV",
    "edge_energy": "edge energy",
    "mean_speed": "mean speed",
    "kinetic_energy": "kinetic energy",
    "free_flight_acceleration_norm": "free flight acceleration",
    "free_flight_momentum_step_drift": "free flight momentum drift",
    "free_flight_kinetic_step_drift": "free flight kinetic drift",
    "overlap_rate": "overlap rate",
    "out_of_bounds_rate": "out-of-bounds rate",
}

SCORE_METRICS = [
    ("free_flight_acceleration_norm", "physics", 1.0),
    ("free_flight_momentum_step_drift", "physics", 1.0),
    ("free_flight_kinetic_step_drift", "physics", 1.0),
    ("overlap_rate", "physics", 0.75),
    ("out_of_bounds_rate", "physics", 0.75),
    ("nonfinite_episode_rate", "summary", 2.0),
    ("missing_component_rate", "frame_unsup", 0.75),
    ("extra_component_rate", "frame_unsup", 0.5),
    ("component_count_error", "frame_unsup", 0.5),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--cells", nargs="+", default=["A", "B", "G_v4_warmstart"])
    parser.add_argument("--comparison-name", default="A_B_G_long_horizon_960")
    parser.add_argument(
        "--cell-dir",
        action="append",
        default=[],
        metavar="CELL=DIR",
        help=(
            "Read one cell's metric files from DIR instead of "
            "<eval-dir>/<CELL>."
        ),
    )
    parser.add_argument(
        "--cell-label",
        action="append",
        default=[],
        metavar="CELL=LABEL",
        help="Display LABEL for CELL in plot legends, titles, and report tables.",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        default=["0:100", "100:240", "240:480", "480:960"],
        help="Timestep windows, inclusive start and exclusive end.",
    )
    parser.add_argument(
        "--no-ag-subset",
        action="store_true",
        help="Do not generate the additional A-vs-G-only curve plots.",
    )
    parser.add_argument(
        "--oob-filter-cell",
        default=None,
        metavar="CELL",
        help=(
            "Also create paired-cohort plots after removing every episode that "
            "goes out of bounds for CELL. The same episode IDs are removed from "
            "all compared cells."
        ),
    )
    parser.add_argument("--oob-penetration-margin-px", type=float, default=0.5)
    return parser.parse_args()


def _parse_cell_labels(entries, cells):
    labels = {cell: cell for cell in cells}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"--cell-label must have form CELL=LABEL, got {entry!r}")
        cell, label = entry.split("=", 1)
        cell = cell.strip()
        label = label.strip()
        if cell not in labels:
            raise ValueError(
                f"--cell-label specified {cell!r}, but --cells are {cells}"
            )
        if not label:
            raise ValueError(f"--cell-label for {cell!r} must be non-empty")
        labels[cell] = label
    return labels


def _parse_cell_dirs(entries, cells, eval_dir):
    cell_dirs = {cell: eval_dir / cell for cell in cells}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"--cell-dir must have form CELL=DIR, got {entry!r}"
            )
        cell, directory = entry.split("=", 1)
        cell = cell.strip()
        if cell not in cell_dirs:
            raise ValueError(
                f"--cell-dir specified {cell!r}, but --cells are {cells}"
            )
        cell_dirs[cell] = Path(directory).expanduser().resolve()
    return cell_dirs


def _safe_name(value):
    out = []
    for char in str(value):
        out.append(char if char.isalnum() or char in "._-" else "_")
    return "".join(out).strip("_") or "long_horizon"


def _read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _read_csv(path):
    if not Path(path).is_file() or Path(path).stat().st_size == 0:
        return []
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _write_csv(path, rows):
    rows = list(rows)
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


def _to_float(value):
    try:
        return float(value)
    except Exception:
        return math.nan


def _fmt(value, digits=4):
    value = _to_float(value)
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def _nested(payload, *keys):
    current = payload
    for key in keys:
        if not isinstance(current, dict):
            return math.nan
        current = current.get(key)
    return _to_float(current)


def _parse_windows(entries):
    windows = []
    for entry in entries:
        if ":" not in entry:
            raise ValueError(f"window must have form START:END, got {entry!r}")
        start, end = entry.split(":", 1)
        start = int(start)
        end = int(end)
        if end <= start:
            raise ValueError(f"window end must exceed start, got {entry!r}")
        windows.append((start, end, f"{start}-{end}"))
    return windows


def _series(rows, metric):
    timesteps = []
    values = []
    for row in rows:
        timesteps.append(int(float(row["timestep"])))
        values.append(_to_float(row.get(metric)))
    return np.asarray(timesteps), np.asarray(values, dtype=np.float64)


def _window_mean(rows, metric, start, end):
    timesteps, values = _series(rows, metric)
    if timesteps.size == 0:
        return math.nan
    mask = (timesteps >= int(start)) & (timesteps < int(end))
    if not mask.any():
        return math.nan
    selected = values[mask]
    if not np.isfinite(selected).any():
        return math.nan
    return float(np.nanmean(selected))


def _plot_curves(
    eval_dir,
    comparison_name,
    cells,
    cell_labels,
    row_sets,
    filename,
    metrics,
    title,
):
    available = [
        metric
        for metric in metrics
        if any(metric in (rows[0] if rows else {}) for rows in row_sets.values())
    ]
    if not available:
        return None
    fig, axes = plt.subplots(
        len(available),
        1,
        figsize=(9, max(2.5, 2.35 * len(available))),
        sharex=True,
    )
    if len(available) == 1:
        axes = [axes]
    for axis, metric in zip(axes, available):
        for cell in cells:
            rows = row_sets.get(cell, [])
            if not rows:
                continue
            timesteps, values = _series(rows, metric)
            axis.plot(timesteps, values, label=cell_labels[cell])
        axis.set_ylabel(DISPLAY_LABELS.get(metric, metric.replace("_", " ")), fontsize=10)
        axis.tick_params(axis="both", labelsize=9)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=9)
    axes[-1].set_xlabel("timestep", fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    out = eval_dir / f"{comparison_name}_{filename}"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _plot_windowed(
    eval_dir,
    comparison_name,
    cells,
    cell_labels,
    window_rows,
    metric_names,
    title="Windowed long-horizon target-free metrics",
):
    rows_by_metric = {metric: [] for metric in metric_names}
    for row in window_rows:
        metric = row["metric"]
        if metric in rows_by_metric:
            rows_by_metric[metric].append(row)
    available = [metric for metric, rows in rows_by_metric.items() if rows]
    if not available:
        return None
    fig, axes = plt.subplots(
        len(available),
        1,
        figsize=(10, max(2.6, 2.5 * len(available))),
        sharex=False,
    )
    if len(available) == 1:
        axes = [axes]
    for axis, metric in zip(axes, available):
        metric_rows = rows_by_metric[metric]
        windows = list(dict.fromkeys(row["window"] for row in metric_rows))
        x = np.arange(len(windows))
        width = 0.8 / max(1, len(cells))
        for idx, cell in enumerate(cells):
            values = []
            for window in windows:
                match = next(
                    (
                        row
                        for row in metric_rows
                        if row["cell"] == cell and row["window"] == window
                    ),
                    None,
                )
                values.append(_to_float(match["value"]) if match else math.nan)
            axis.bar(
                x + idx * width,
                values,
                width=width,
                label=cell_labels[cell],
            )
        axis.set_xticks(x + width * (len(cells) - 1) / 2)
        axis.set_xticklabels(windows, rotation=0)
        axis.set_ylabel(DISPLAY_LABELS.get(metric, metric.replace("_", " ")), fontsize=10)
        axis.grid(True, axis="y", alpha=0.3)
        axis.legend(fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    out = eval_dir / f"{comparison_name}_windowed_metrics.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _split_label(split):
    split = str(split).strip().lower()
    if split in {"valid", "val", "validation"}:
        return "validation"
    if split == "train":
        return "training"
    return split or "dataset"


def _gather_active_slots(values, active_slot_ids):
    values = np.asarray(values)
    active_slot_ids = np.asarray(active_slot_ids, dtype=np.int64)
    if values.ndim != 4 or values.shape[-1] != 2:
        raise ValueError(f"expected all positions [E,T,K,2], got {values.shape}")
    if active_slot_ids.ndim != 2 or active_slot_ids.shape[0] != values.shape[0]:
        raise ValueError(
            "active_slot_ids must have shape [E,A] aligned with positions; got "
            f"{active_slot_ids.shape} and {values.shape}"
        )
    return np.stack(
        [
            values[episode][:, active_slot_ids[episode]]
            for episode in range(values.shape[0])
        ],
        axis=0,
    )


def _oob_episode_ids(
    positions,
    episode_indices,
    *,
    radius_px,
    image_size,
    penetration_margin_px,
):
    positions = np.asarray(positions, dtype=np.float32)
    episode_indices = np.asarray(episode_indices, dtype=np.int64)
    lo = float(radius_px) - float(penetration_margin_px)
    hi = (
        float(image_size)
        - 1.0
        - float(radius_px)
        + float(penetration_margin_px)
    )
    oob = (
        (positions[..., 0] < lo)
        | (positions[..., 0] > hi)
        | (positions[..., 1] < lo)
        | (positions[..., 1] > hi)
    )
    return episode_indices[oob.any(axis=(1, 2))]


def _paired_keep_indices(episode_indices, removed_ids, expected_ids):
    episode_indices = np.asarray(episode_indices, dtype=np.int64)
    if len(np.unique(episode_indices)) != len(episode_indices):
        raise ValueError("episode_indices must be unique for paired filtering")
    if set(episode_indices.tolist()) != set(expected_ids):
        raise ValueError(
            "Compared long-horizon outputs do not contain the same episode-ID cohort"
        )
    return np.flatnonzero(
        ~np.isin(episode_indices, np.asarray(removed_ids, dtype=np.int64))
    )


def _frame_rows_from_episode_arrays(payload, keep, cond_steps):
    episode_indices = np.asarray(payload["episode_indices"], dtype=np.int64)
    metric_names = [key for key in payload.files if key != "episode_indices"]
    if not metric_names:
        return []
    arrays = {
        metric: np.asarray(payload[metric])[keep]
        for metric in metric_names
    }
    horizon = int(next(iter(arrays.values())).shape[1])
    rows = []
    for timestep in range(horizon):
        row = {
            "timestep": int(timestep),
            "phase": (
                "conditioning" if timestep < int(cond_steps) else "prediction"
            ),
        }
        for metric, values in arrays.items():
            if values.shape != (len(episode_indices[keep]), horizon):
                raise ValueError(
                    f"frame metric {metric!r} has unexpected shape {values.shape}"
                )
            selected = values[:, timestep]
            row[metric] = (
                float(np.nanmean(selected))
                if np.isfinite(selected).any()
                else math.nan
            )
        rows.append(row)
    return rows


def _recompute_oob_filtered_rows(
    *,
    eval_dir,
    comparison_name,
    cells,
    summaries,
    filter_cell,
    penetration_margin_px,
):
    if filter_cell not in cells:
        raise ValueError(
            f"--oob-filter-cell {filter_cell!r} must be one of --cells {cells}"
        )
    lite_paths = {
        cell: eval_dir / cell / "rollout_lite_arrays.npz"
        for cell in cells
    }
    frame_paths = {
        cell: eval_dir / cell / "frame_unsupervised_episode_metrics.npz"
        for cell in cells
    }
    missing = [
        str(path)
        for path in list(lite_paths.values()) + list(frame_paths.values())
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Paired long-horizon OOB filtering requires lite trajectories and "
            "per-episode visual metric arrays for every cell:\n  "
            + "\n  ".join(missing)
            + "\nRe-run long-horizon evaluation with --save-lite-arrays and "
            "--save-episode-diagnostics."
        )

    metadata = summaries[filter_cell]["metadata"]
    with np.load(lite_paths[filter_cell], allow_pickle=False) as anchor:
        expected_ids = np.asarray(anchor["episode_indices"], dtype=np.int64)
        anchor_active = _gather_active_slots(
            anchor["pred_q_all_px_xy"],
            anchor["active_slot_ids"],
        )
        removed_ids = _oob_episode_ids(
            anchor_active,
            expected_ids,
            radius_px=float(metadata.get("radius_px", 4.0)),
            image_size=int(metadata["image_size"]),
            penetration_margin_px=float(penetration_margin_px),
        )

    total = int(expected_ids.shape[0])
    retained = total - int(removed_ids.shape[0])
    if retained <= 0:
        raise ValueError(f"OOB filter removed all {total} episodes")

    from eval.metrics.physics_unsupervised import (
        compute_unsupervised_physics_metrics,
    )

    physics_rows = {}
    frame_rows = {}
    filtered_root = eval_dir / f"{comparison_name}_oob_filtered_metrics"
    for cell in cells:
        with np.load(lite_paths[cell], allow_pickle=False) as payload:
            episode_indices = np.asarray(payload["episode_indices"], dtype=np.int64)
            keep = _paired_keep_indices(
                episode_indices,
                removed_ids,
                expected_ids.tolist(),
            )
            active_q = _gather_active_slots(
                payload["pred_q_all_px_xy"][keep],
                payload["active_slot_ids"][keep],
            )
        physics_rows[cell], _ = compute_unsupervised_physics_metrics(
            active_q,
            radius_px=float(summaries[cell]["metadata"].get("radius_px", 4.0)),
            image_size=int(summaries[cell]["metadata"]["image_size"]),
            contact_margin_px=float(
                summaries[cell]["metadata"].get("contact_margin_px", 1.0)
            ),
            penetration_margin_px=float(penetration_margin_px),
        )
        with np.load(frame_paths[cell], allow_pickle=False) as frame_payload:
            frame_indices = np.asarray(
                frame_payload["episode_indices"],
                dtype=np.int64,
            )
            frame_keep = _paired_keep_indices(
                frame_indices,
                removed_ids,
                expected_ids.tolist(),
            )
            frame_rows[cell] = _frame_rows_from_episode_arrays(
                frame_payload,
                frame_keep,
                summaries[cell]["metadata"]["cond_steps"],
            )
        cell_out = filtered_root / cell
        _write_csv(
            cell_out / "physics_unsupervised_metrics_per_timestep.csv",
            physics_rows[cell],
        )
        _write_csv(
            cell_out / "frame_unsupervised_metrics_per_timestep.csv",
            frame_rows[cell],
        )

    manifest = {
        "filter": "paired_out_of_bounds_episode_exclusion",
        "filter_cell": filter_cell,
        "criterion": {
            "radius_px": float(metadata.get("radius_px", 4.0)),
            "image_size": int(metadata["image_size"]),
            "penetration_margin_px": float(penetration_margin_px),
            "description": (
                "Remove an episode if any selected object center from the filter "
                "cell leaves the radius-adjusted image bounds at any timestep."
            ),
        },
        "split": metadata["split"],
        "total_samples": total,
        "retained_samples": retained,
        "removed_samples": int(removed_ids.shape[0]),
        "removed_episode_ids": [int(value) for value in removed_ids],
        "paired_across_cells": list(cells),
    }
    manifest_path = eval_dir / f"{comparison_name}_oob_filtered_manifest.json"
    _write_json(manifest_path, manifest)
    return physics_rows, frame_rows, manifest, manifest_path


def _build_window_rows(cells, windows, physics_rows, frame_rows):
    window_rows = []
    for cell in cells:
        for start, end, label in windows:
            for metric in PHYSICS_METRICS:
                window_rows.append(
                    {
                        "cell": cell,
                        "family": "physics",
                        "window": label,
                        "metric": metric,
                        "value": _window_mean(
                            physics_rows[cell],
                            metric,
                            start,
                            end,
                        ),
                    }
                )
            for metric in FRAME_UNSUP_METRICS:
                if frame_rows[cell] and metric in frame_rows[cell][0]:
                    window_rows.append(
                        {
                            "cell": cell,
                            "family": "frame_unsupervised",
                            "window": label,
                            "metric": metric,
                            "value": _window_mean(
                                frame_rows[cell],
                                metric,
                                start,
                                end,
                            ),
                        }
                    )
    return window_rows


def _markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _score(cell, summary, physics_rows, frame_rows):
    raw = {}
    for metric, family, _weight in SCORE_METRICS:
        if family == "summary":
            raw[metric] = _nested(summary, "physics_unsupervised", metric)
        elif family == "physics":
            raw[metric] = _window_mean(physics_rows, metric, 480, 960)
        elif family == "frame_unsup":
            raw[metric] = _window_mean(frame_rows, metric, 480, 960)
    return raw


def _rank(cells, raw_scores):
    refs = {}
    for metric, _family, _weight in SCORE_METRICS:
        values = [
            raw_scores[cell].get(metric, math.nan)
            for cell in cells
            if math.isfinite(_to_float(raw_scores[cell].get(metric)))
        ]
        refs[metric] = float(np.nanmedian(values)) if values else math.nan
    rows = []
    for cell in cells:
        total = 0.0
        total_weight = 0.0
        for metric, _family, weight in SCORE_METRICS:
            value = _to_float(raw_scores[cell].get(metric))
            ref = _to_float(refs.get(metric))
            if not math.isfinite(value):
                continue
            if not math.isfinite(ref) or abs(ref) < 1.0e-12:
                ref = 1.0
            total += float(weight) * (value / ref)
            total_weight += float(weight)
        score = total / total_weight if total_weight > 0 else math.nan
        rows.append({"cell": cell, "long_horizon_score": score})
    rows.sort(key=lambda row: _to_float(row["long_horizon_score"]))
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx
    return rows


def _subset_comparison_name(comparison_name, subset_name):
    if comparison_name.startswith("A_B_G_"):
        return f"{subset_name}{comparison_name[len('A_B_G'):]}"
    return f"{comparison_name}_{subset_name}"


def main():
    args = parse_args()
    eval_dir = args.eval_dir.resolve()
    comparison_name = _safe_name(args.comparison_name)
    cell_labels = _parse_cell_labels(args.cell_label, args.cells)
    comparison_title = " vs ".join(cell_labels[cell] for cell in args.cells)
    cell_dirs = _parse_cell_dirs(args.cell_dir, args.cells, eval_dir)
    windows = _parse_windows(args.windows)

    summaries = {}
    physics_rows = {}
    frame_rows = {}
    missing = []
    for cell in args.cells:
        cell_dir = cell_dirs[cell]
        summary_path = cell_dir / "rollout_eval_summary.json"
        if not summary_path.is_file():
            missing.append(f"{cell}: {summary_path}")
            continue
        summaries[cell] = _read_json(summary_path)
        physics_rows[cell] = _read_csv(cell_dir / "physics_unsupervised_metrics_per_timestep.csv")
        frame_rows[cell] = _read_csv(cell_dir / "frame_unsupervised_metrics_per_timestep.csv")
    if missing:
        raise FileNotFoundError(
            "Missing long-horizon rollout summaries:\n" + "\n".join(missing)
        )

    plots = []
    for plot in [
        _plot_curves(
            eval_dir,
            comparison_name,
            args.cells,
            cell_labels,
            physics_rows,
            "physics_metrics.png",
            PHYSICS_METRICS,
            "Long-horizon target-free physics metrics",
        ),
        _plot_curves(
            eval_dir,
            comparison_name,
            args.cells,
            cell_labels,
            frame_rows,
            "visual_degradation_metrics.png",
            FRAME_UNSUP_METRICS,
            "Long-horizon target-free rendered-frame diagnostics",
        ),
    ]:
        if plot is not None:
            plots.append(plot)

    filtered_manifest = None
    filtered_manifest_path = None
    filtered_window_rows = []
    if args.oob_filter_cell:
        (
            filtered_physics_rows,
            filtered_frame_rows,
            filtered_manifest,
            filtered_manifest_path,
        ) = _recompute_oob_filtered_rows(
            eval_dir=eval_dir,
            comparison_name=comparison_name,
            cells=args.cells,
            summaries=summaries,
            filter_cell=args.oob_filter_cell,
            penetration_margin_px=args.oob_penetration_margin_px,
        )
        filtered_comparison_name = f"{comparison_name}_oob_filtered"
        sample_note = (
            f"# {_split_label(filtered_manifest['split'])} samples "
            f"{filtered_manifest['retained_samples']}/"
            f"{filtered_manifest['total_samples']}"
        )
        for plot in [
            _plot_curves(
                eval_dir,
                filtered_comparison_name,
                args.cells,
                cell_labels,
                filtered_physics_rows,
                "physics_metrics.png",
                PHYSICS_METRICS,
                f"Long-horizon target-free physics metrics ({sample_note})",
            ),
            _plot_curves(
                eval_dir,
                filtered_comparison_name,
                args.cells,
                cell_labels,
                filtered_frame_rows,
                "visual_degradation_metrics.png",
                FRAME_UNSUP_METRICS,
                (
                    "Long-horizon target-free rendered-frame diagnostics "
                    f"({sample_note})"
                ),
            ),
        ]:
            if plot is not None:
                plots.append(plot)

    ag_cells = (
        []
        if args.no_ag_subset
        else [cell for cell in ("A", "G_v4_warmstart") if cell in args.cells]
    )
    if len(ag_cells) == 2:
        ag_comparison_name = _subset_comparison_name(comparison_name, "A_G")
        for plot in [
            _plot_curves(
                eval_dir,
                ag_comparison_name,
                ag_cells,
                cell_labels,
                physics_rows,
                "physics_metrics.png",
                PHYSICS_METRICS,
                "A vs G long-horizon target-free physics metrics",
            ),
            _plot_curves(
                eval_dir,
                ag_comparison_name,
                ag_cells,
                cell_labels,
                frame_rows,
                "visual_degradation_metrics.png",
                FRAME_UNSUP_METRICS,
                "A vs G long-horizon target-free rendered-frame diagnostics",
            ),
        ]:
            if plot is not None:
                plots.append(plot)

    window_rows = _build_window_rows(
        args.cells,
        windows,
        physics_rows,
        frame_rows,
    )
    _write_csv(eval_dir / f"{comparison_name}_windowed_metrics.csv", window_rows)
    window_plot = _plot_windowed(
        eval_dir,
        comparison_name,
        args.cells,
        cell_labels,
        window_rows,
        [
            "free_flight_acceleration_norm",
            "free_flight_momentum_step_drift",
            "overlap_rate",
            "out_of_bounds_rate",
            "visible_component_count",
            "missing_component_rate",
            "mean_component_aspect_ratio",
        ],
    )
    if window_plot is not None:
        plots.append(window_plot)
    if filtered_manifest is not None:
        filtered_comparison_name = f"{comparison_name}_oob_filtered"
        filtered_window_rows = _build_window_rows(
            args.cells,
            windows,
            filtered_physics_rows,
            filtered_frame_rows,
        )
        _write_csv(
            eval_dir / f"{filtered_comparison_name}_windowed_metrics.csv",
            filtered_window_rows,
        )
        sample_note = (
            f"# {_split_label(filtered_manifest['split'])} samples "
            f"{filtered_manifest['retained_samples']}/"
            f"{filtered_manifest['total_samples']}"
        )
        filtered_window_plot = _plot_windowed(
            eval_dir,
            filtered_comparison_name,
            args.cells,
            cell_labels,
            filtered_window_rows,
            [
                "free_flight_acceleration_norm",
                "free_flight_momentum_step_drift",
                "overlap_rate",
                "out_of_bounds_rate",
                "visible_component_count",
                "missing_component_rate",
                "mean_component_aspect_ratio",
            ],
            title=(
                "Windowed long-horizon target-free metrics "
                f"({sample_note})"
            ),
        )
        if filtered_window_plot is not None:
            plots.append(filtered_window_plot)

    raw_scores = {
        cell: _score(cell, summaries[cell], physics_rows[cell], frame_rows[cell])
        for cell in args.cells
    }
    rank_rows = _rank(args.cells, raw_scores)
    _write_csv(eval_dir / f"{comparison_name}_target_free_rank.csv", rank_rows)
    _write_json(eval_dir / f"{comparison_name}_all_summaries.json", summaries)

    summary_rows = []
    ranked_by_cell = {row["cell"]: row for row in rank_rows}
    for cell in args.cells:
        s = summaries[cell]
        f = s.get("frame_unsupervised", {})
        p = s.get("physics_unsupervised", {})
        horizon = _nested(s, "metadata", "horizon")
        horizon_text = str(int(horizon)) if math.isfinite(horizon) else "nan"
        summary_rows.append(
            [
                cell_labels[cell],
                str(ranked_by_cell[cell]["rank"]),
                _fmt(ranked_by_cell[cell]["long_horizon_score"], 4),
                horizon_text,
                _fmt(p.get("free_flight_acceleration_norm"), 4),
                _fmt(p.get("free_flight_momentum_step_drift"), 4),
                _fmt(p.get("overlap_rate"), 4),
                _fmt(p.get("out_of_bounds_rate"), 4),
                _fmt(p.get("nonfinite_episode_rate"), 4),
                _fmt(f.get("visible_component_count_mean_prediction"), 3),
                _fmt(f.get("missing_component_rate_mean_prediction"), 4),
                _fmt(f.get("mean_component_aspect_ratio_mean_prediction"), 3),
            ]
        )

    md = [f"# {comparison_title} target-free long-horizon rollout evaluation\n"]
    md.append(
        "These metrics do not compare generated frames or positions against future "
        "ground truth beyond the conditioning clip. Lower rank score is better and "
        "uses late-horizon target-free physics and visual-degradation metrics.\n"
    )
    md.append("## Headline Metrics\n")
    md.append(
        _markdown_table(
            [
                "cell",
                "rank",
                "score",
                "horizon",
                "free accel",
                "mom drift",
                "overlap",
                "OOB",
                "nonfinite ep",
                "visible comps",
                "missing rate",
                "aspect",
            ],
            summary_rows,
        )
    )
    md.append("\n## Plots\n")
    for plot in plots:
        md.append(f"- [{plot.name}]({plot.name})")
    if filtered_manifest is not None:
        md.append("\n## Paired OOB Filter\n")
        md.append(
            f"Removed {filtered_manifest['removed_samples']} episode(s) selected "
            f"from `{filtered_manifest['filter_cell']}` and applied the same "
            f"episode IDs to every model. Retained "
            f"{filtered_manifest['retained_samples']}/"
            f"{filtered_manifest['total_samples']} "
            f"{_split_label(filtered_manifest['split'])} samples.\n"
        )
        md.append(
            f"- [{filtered_manifest_path.name}]({filtered_manifest_path.name})"
        )
    md.append("\n## Output Files\n")
    md.append(f"- `{comparison_name}_windowed_metrics.csv`")
    md.append(f"- `{comparison_name}_target_free_rank.csv`")
    md.append(f"- `{comparison_name}_all_summaries.json`")
    if filtered_manifest is not None:
        md.append(f"- `{comparison_name}_oob_filtered_windowed_metrics.csv`")
    report_path = eval_dir / f"{comparison_name}_summary.md"
    report_path.write_text("\n".join(md) + "\n")

    html = [
        "<!doctype html>",
        "<meta charset=\"utf-8\">",
        f"<title>{comparison_title}</title>",
        "<style>body{font-family:sans-serif;margin:24px;max-width:1200px}"
        "img{max-width:100%;display:block;margin:18px 0;border:1px solid #ddd}"
        "code{background:#f5f5f5;padding:2px 4px}</style>",
        f"<h1>{comparison_title}</h1>",
        f"<p>Summary: <a href=\"{report_path.name}\">{report_path.name}</a></p>",
    ]
    for plot in plots:
        html.append(f"<h2>{plot.name}</h2><img src=\"{plot.name}\" alt=\"{plot.name}\">")
    html_path = eval_dir / f"{comparison_name}_plots.html"
    html_path.write_text("\n".join(html) + "\n")

    print(f"Wrote {report_path}")
    print(f"Wrote {html_path}")
    for plot in plots:
        print(f"Wrote {plot}")


if __name__ == "__main__":
    main()
