#!/usr/bin/env python3
"""Summarize prior-rollout evaluation outputs."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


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
    parser.add_argument(
        "--cell-label",
        action="append",
        default=[],
        metavar="CELL=LABEL",
        help="Display LABEL for CELL in plot legends, titles, and report tables.",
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
    parser.add_argument(
        "--oob-filter-cells",
        nargs="+",
        default=None,
        metavar="CELL",
        help=(
            "Also create paired-cohort plots after removing the union of "
            "episodes that go out of bounds for any listed CELL. Cannot be "
            "combined with --oob-filter-cell."
        ),
    )
    parser.add_argument(
        "--oob-filter-input-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing CELL_residuals.npz for paired filtering. "
            "Defaults to <eval-dir>/perturbation_baseline_inputs."
        ),
    )
    parser.add_argument("--oob-penetration-margin-px", type=float, default=0.5)
    parser.add_argument(
        "--metric-device",
        default="cpu",
        help="Device used to recompute SSIM/LPIPS for the filtered cohort.",
    )
    parser.add_argument("--metric-batch-size", type=int, default=16)
    parser.add_argument(
        "--frame-mse-reference-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON containing mean_mse and an optional plot_label. "
            "Draws the value as a reference line on the frame-MSE panel."
        ),
    )
    return parser.parse_args()


def _read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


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


def _plot_curves(
    output_dir,
    cells,
    cell_dirs,
    cell_labels,
    filename,
    csv_name,
    metrics,
    ylabel,
    title,
    row_sets=None,
    metric_references=None,
):
    metric_references = {} if metric_references is None else metric_references
    fig, axes = plt.subplots(len(metrics), 1, figsize=(8, 3.0 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]
    for axis, metric in zip(axes, metrics):
        for cell in cells:
            rows = (
                row_sets[cell]
                if row_sets is not None
                else _read_csv(cell_dirs[cell] / csv_name)
            )
            axis.plot(
                _timesteps(rows),
                _to_float(rows, metric),
                label=cell_labels[cell],
            )
        for reference in metric_references.get(metric, []):
            axis.axhline(
                float(reference["value"]),
                color=reference.get("color", "#202020"),
                linestyle=reference.get("linestyle", "--"),
                linewidth=float(reference.get("linewidth", 1.5)),
                alpha=float(reference.get("alpha", 0.85)),
                label=reference["label"],
            )
        axis.set_ylabel(DISPLAY_LABELS.get(metric, metric.replace("_", " ")), fontsize=12)
        axis.tick_params(axis="both", labelsize=11)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=11)
    axes[-1].set_xlabel("timestep", fontsize=12)
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
    out = output_dir / filename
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
    if positions.ndim != 4 or positions.shape[-1] != 2:
        raise ValueError(
            f"expected active positions [E,T,N,2], got {positions.shape}"
        )
    if episode_indices.shape != (positions.shape[0],):
        raise ValueError(
            "episode_indices must align with active positions; got "
            f"{episode_indices.shape} and {positions.shape}"
        )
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
            "Compared residual bundles do not contain the same episode-ID cohort"
        )
    keep = ~np.isin(episode_indices, np.asarray(removed_ids, dtype=np.int64))
    return np.flatnonzero(keep)


def _recompute_oob_filtered_rows(
    *,
    eval_dir,
    comparison_name,
    cells,
    summaries,
    filter_cells,
    input_dir,
    penetration_margin_px,
    metric_device,
    metric_batch_size,
):
    filter_cells = list(filter_cells)
    if not filter_cells:
        raise ValueError("At least one OOB filter cell is required")
    unknown_filter_cells = [cell for cell in filter_cells if cell not in cells]
    if unknown_filter_cells:
        raise ValueError(
            "OOB filter cells must be included in --cells; got "
            f"{unknown_filter_cells} for --cells {cells}"
        )
    input_dir = Path(input_dir).resolve()
    residual_paths = {
        cell: input_dir / f"{cell}_residuals.npz"
        for cell in cells
    }
    missing = [str(path) for path in residual_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Paired OOB filtering requires residual bundles for every cell:\n  "
            + "\n  ".join(missing)
            + "\nRe-run supervised evaluation with --save-perturbation-inputs."
        )

    anchor_cell = filter_cells[0]
    metadata = summaries[anchor_cell]["metadata"]
    expected_ids = None
    removed_ids_by_filter_cell = {}
    criterion_by_filter_cell = {}
    removed_id_union = set()
    for filter_cell in filter_cells:
        filter_metadata = summaries[filter_cell]["metadata"]
        criterion_by_filter_cell[filter_cell] = {
            "radius_px": float(filter_metadata.get("radius_px", 4.0)),
            "image_size": int(filter_metadata["image_size"]),
        }
        with np.load(residual_paths[filter_cell], allow_pickle=False) as anchor:
            episode_ids = np.asarray(anchor["episode_indices"], dtype=np.int64)
            if expected_ids is None:
                expected_ids = episode_ids
            elif set(episode_ids.tolist()) != set(expected_ids.tolist()):
                raise ValueError(
                    "OOB filter residual bundles do not contain the same "
                    f"episode-ID cohort: {anchor_cell} vs {filter_cell}"
                )
            cell_removed_ids = _oob_episode_ids(
                anchor["pred_q_active_px_xy"],
                episode_ids,
                radius_px=float(filter_metadata.get("radius_px", 4.0)),
                image_size=int(filter_metadata["image_size"]),
                penetration_margin_px=float(penetration_margin_px),
            )
        cell_removed = sorted(int(value) for value in cell_removed_ids)
        removed_ids_by_filter_cell[filter_cell] = cell_removed
        removed_id_union.update(cell_removed)
    removed_ids = np.asarray(sorted(removed_id_union), dtype=np.int64)

    total = int(expected_ids.shape[0])
    retained = total - int(removed_ids.shape[0])
    if retained <= 0:
        raise ValueError(f"OOB filter removed all {total} episodes")

    from eval.metrics.frame_space import compute_frame_metrics
    from eval.metrics.physics_unsupervised import (
        compute_unsupervised_physics_metrics,
    )
    from eval.metrics.supervised_state import compute_supervised_state_metrics

    frame_rows = {}
    state_rows = {}
    physics_rows = {}
    filtered_root = eval_dir / f"{comparison_name}_oob_filtered_metrics"
    for cell in cells:
        with np.load(residual_paths[cell], allow_pickle=False) as payload:
            keep = _paired_keep_indices(
                payload["episode_indices"],
                removed_ids,
                expected_ids.tolist(),
            )
            active_q = np.asarray(
                payload["pred_q_active_px_xy"][keep],
                dtype=np.float32,
            )
            gt_q = np.asarray(payload["gt_q_px_xy"][keep], dtype=np.float32)
            pred_frames = (
                np.transpose(
                    payload["pred_frames_hwc_uint8"][keep],
                    (0, 1, 4, 2, 3),
                ).astype(np.float32)
                / 255.0
            )
            gt_frames = (
                np.transpose(
                    payload["gt_frames_from_loader_hwc_uint8"][keep],
                    (0, 1, 4, 2, 3),
                ).astype(np.float32)
                / 255.0
            )

        cond_steps = int(summaries[cell]["metadata"]["cond_steps"])
        frame_rows[cell], _ = compute_frame_metrics(
            pred_frames,
            gt_frames,
            cond_steps=cond_steps,
            device=metric_device,
            metric_batch_size=int(metric_batch_size),
            compute_perceptual=True,
        )
        state_rows[cell], _ = compute_supervised_state_metrics(
            active_q,
            gt_q,
            cond_steps=cond_steps,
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
        cell_out = filtered_root / cell
        _write_csv(cell_out / "frame_metrics_per_timestep.csv", frame_rows[cell])
        _write_csv(
            cell_out / "supervised_state_metrics_per_timestep.csv",
            state_rows[cell],
        )
        _write_csv(
            cell_out / "physics_unsupervised_metrics_per_timestep.csv",
            physics_rows[cell],
        )
        del active_q, gt_q, pred_frames, gt_frames
        gc.collect()

    manifest = {
        "filter": (
            "paired_out_of_bounds_episode_exclusion"
            if len(filter_cells) == 1
            else "paired_union_out_of_bounds_episode_exclusion"
        ),
        "filter_cells": filter_cells,
        "filter_cell": filter_cells[0] if len(filter_cells) == 1 else None,
        "removed_episode_ids_by_filter_cell": removed_ids_by_filter_cell,
        "criterion_by_filter_cell": criterion_by_filter_cell,
        "criterion": {
            "penetration_margin_px": float(penetration_margin_px),
            "description": (
                "Remove an episode if any selected object center from any filter "
                "cell leaves that cell's radius-adjusted image bounds at any "
                "timestep."
            ),
        },
        "split": metadata["split"],
        "total_samples": total,
        "retained_samples": retained,
        "removed_samples": int(removed_ids.shape[0]),
        "removed_episode_ids": [int(value) for value in removed_ids],
        "paired_across_cells": list(cells),
        "residual_input_dir": str(input_dir),
    }
    manifest_path = eval_dir / f"{comparison_name}_oob_filtered_manifest.json"
    with manifest_path.open("w") as handle:
        json.dump(manifest, handle, indent=2)
    return frame_rows, state_rows, physics_rows, manifest, manifest_path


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
    if args.oob_filter_cell and args.oob_filter_cells:
        raise ValueError(
            "--oob-filter-cell and --oob-filter-cells cannot be combined"
        )
    oob_filter_cells = (
        list(args.oob_filter_cells)
        if args.oob_filter_cells
        else ([args.oob_filter_cell] if args.oob_filter_cell else [])
    )
    eval_dir = args.eval_dir.resolve()
    if args.comparison_name:
        comparison_name = _safe_name(args.comparison_name)
    elif args.cells == ["A", "B"]:
        comparison_name = "A_vs_B"
    else:
        comparison_name = _safe_name("_vs_".join(args.cells))
    cell_labels = _parse_cell_labels(args.cell_label, args.cells)
    comparison_title = " vs ".join(cell_labels[cell] for cell in args.cells)
    cell_dirs = _parse_cell_dirs(args.cell_dir, args.cells, eval_dir)
    frame_metric_references = {}
    frame_mse_reference = None
    if args.frame_mse_reference_json is not None:
        reference_path = args.frame_mse_reference_json.expanduser().resolve()
        frame_mse_reference = _read_json(reference_path)
        mean_mse = float(frame_mse_reference["mean_mse"])
        if not math.isfinite(mean_mse) or mean_mse < 0:
            raise ValueError(
                f"Invalid mean_mse in {reference_path}: {mean_mse}"
            )
        frame_mse_reference["source_path"] = str(reference_path)
        frame_metric_references = {
            "mse": [
                {
                    "value": mean_mse,
                    "label": frame_mse_reference.get(
                        "plot_label",
                        f"Frame-MSE reference ({mean_mse:.4f})",
                    ),
                }
            ]
        }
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
            cell_labels,
            f"{comparison_name}_frame_metrics.png",
            "frame_metrics_per_timestep.csv",
            ["mse", "psnr", "ssim", "lpips"],
            "frame metric",
            "Supervised frame-space rollout metrics",
            metric_references=frame_metric_references,
        ),
        _plot_curves(
            eval_dir,
            args.cells,
            cell_dirs,
            cell_labels,
            f"{comparison_name}_position_metrics.png",
            "supervised_state_metrics_per_timestep.csv",
            ["position_de", "position_mse", "running_ade", "velocity_mse"],
            "state metric",
            "Supervised object-state rollout metrics",
        ),
        _plot_curves(
            eval_dir,
            args.cells,
            cell_dirs,
            cell_labels,
            f"{comparison_name}_physics_metrics.png",
            "physics_unsupervised_metrics_per_timestep.csv",
            [
                "free_flight_acceleration_norm",
                "free_flight_momentum_step_drift",
                "free_flight_kinetic_step_drift",
            ],
            "physics metric",
            "Unsupervised physics-plausibility metrics",
        ),
    ]
    filtered_manifest = None
    filtered_manifest_path = None
    if oob_filter_cells:
        filter_input_dir = (
            args.oob_filter_input_dir
            if args.oob_filter_input_dir is not None
            else eval_dir / "perturbation_baseline_inputs"
        )
        (
            filtered_frame_rows,
            filtered_state_rows,
            filtered_physics_rows,
            filtered_manifest,
            filtered_manifest_path,
        ) = _recompute_oob_filtered_rows(
            eval_dir=eval_dir,
            comparison_name=comparison_name,
            cells=args.cells,
            summaries=summaries,
            filter_cells=oob_filter_cells,
            input_dir=filter_input_dir,
            penetration_margin_px=args.oob_penetration_margin_px,
            metric_device=args.metric_device,
            metric_batch_size=args.metric_batch_size,
        )
        sample_note = (
            f"# {_split_label(filtered_manifest['split'])} samples "
            f"{filtered_manifest['retained_samples']}/"
            f"{filtered_manifest['total_samples']}"
        )
        plots.extend(
            [
                _plot_curves(
                    eval_dir,
                    args.cells,
                    cell_dirs,
                    cell_labels,
                    f"{comparison_name}_oob_filtered_frame_metrics.png",
                    "frame_metrics_per_timestep.csv",
                    ["mse", "psnr", "ssim", "lpips"],
                    "frame metric",
                    f"Supervised frame-space rollout metrics ({sample_note})",
                    row_sets=filtered_frame_rows,
                    metric_references=frame_metric_references,
                ),
                _plot_curves(
                    eval_dir,
                    args.cells,
                    cell_dirs,
                    cell_labels,
                    f"{comparison_name}_oob_filtered_position_metrics.png",
                    "supervised_state_metrics_per_timestep.csv",
                    ["position_de", "position_mse", "running_ade", "velocity_mse"],
                    "state metric",
                    f"Supervised object-state rollout metrics ({sample_note})",
                    row_sets=filtered_state_rows,
                ),
                _plot_curves(
                    eval_dir,
                    args.cells,
                    cell_dirs,
                    cell_labels,
                    f"{comparison_name}_oob_filtered_physics_metrics.png",
                    "physics_unsupervised_metrics_per_timestep.csv",
                    [
                        "free_flight_acceleration_norm",
                        "free_flight_momentum_step_drift",
                        "free_flight_kinetic_step_drift",
                    ],
                    "physics metric",
                    f"Unsupervised physics-plausibility metrics ({sample_note})",
                    row_sets=filtered_physics_rows,
                ),
            ]
        )

    rows = []
    for cell in args.cells:
        s = summaries[cell]
        rows.append(
            [
                cell_labels[cell],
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
                cell_labels[cell],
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
    if frame_mse_reference is not None:
        md.append("\n## Frame-MSE Reference\n")
        md.append(
            f"The empirical dynamic-object no-overlap reference is "
            f"`{float(frame_mse_reference['mean_mse']):.6f}` normalized RGB "
            "MSE. It is shown as a dashed line on the frame-MSE panel.\n"
        )
        md.append(
            f"- [{Path(frame_mse_reference['source_path']).name}]"
            f"({frame_mse_reference['source_path']})"
        )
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
