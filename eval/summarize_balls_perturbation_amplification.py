#!/usr/bin/env python3
"""Summarize BALLS_INTERACTION perturbation-amplification results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics.perturbation_correlations import (
    direct_frame_rmse,
    direct_position_rmse,
    error_curve_correlations,
    frame_error_curves,
    position_error_curves,
)


DEFAULT_EVAL_DIR = Path("outputs/matrix_a_g/balls/perturbation_amplification")
DEFAULT_CELLS = ["A", "B", "G_v4_warmstart"]
PRIMARY_MODES = ["position_only", "momentum_only", "position_velocity"]
STATE_SUBSETS = ["all", "free_flight", "collision_conditioned"]
PLOT_MODE_CHOICES = [
    "position_velocity",
    "position_only",
    "momentum_only",
    "norm_matched_random",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    parser.add_argument(
        "--main-mode",
        default="position_velocity",
        choices=PLOT_MODE_CHOICES,
    )
    parser.add_argument(
        "--plot-modes",
        nargs="+",
        default=PRIMARY_MODES,
        choices=PLOT_MODE_CHOICES,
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


def _aggregate(
    rows: list[dict[str, str]],
    *,
    state_subset: str | None = None,
) -> tuple[list[dict[str, object]], list[str]]:
    if state_subset is not None and state_subset not in STATE_SUBSETS:
        raise ValueError(f"Unknown state subset: {state_subset}")
    selected_rows = rows
    if state_subset not in {None, "all"}:
        selected_rows = [
            row for row in rows if row.get("state_stratum") == state_subset
        ]
    if not selected_rows:
        return [], []
    metric_keys = [
        key
        for key in selected_rows[0].keys()
        if key.startswith(("learned_", "sim_", "avoidable_"))
    ]
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in selected_rows:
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
        if state_subset is not None:
            agg["state_subset"] = state_subset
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


def _state_subset_mask(
    episode_rows: np.ndarray,
    *,
    cell: str,
    anchor: int,
    state_subset: str,
    strata_lookup: dict[tuple[str, int, int], str],
) -> np.ndarray:
    episode_rows = np.asarray(episode_rows, dtype=np.int64)
    if state_subset == "all":
        return np.ones(episode_rows.shape[0], dtype=bool)
    labels = []
    for episode_row in episode_rows:
        key = (cell, int(anchor), int(episode_row))
        if key not in strata_lookup:
            raise KeyError(
                "Missing anchor state stratum for "
                f"cell={cell}, anchor={anchor}, episode_row={episode_row}"
            )
        labels.append(strata_lookup[key])
    return np.asarray(labels) == state_subset


def _nan_correlation_bundle() -> dict[str, float | int]:
    return {
        "episode_score_correlation": math.nan,
        "episode_score_valid_count": 0,
        "mean_within_episode_temporal_correlation": math.nan,
        "within_episode_valid_count": 0,
        "population_mean_curve_correlation": math.nan,
        "num_episodes": 0,
        "num_steps": 0,
    }


def _prefixed(
    prefix: str,
    values: dict[str, object],
) -> dict[str, object]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def _compute_correlations(
    *,
    eval_dir: Path,
    inputs_dir: Path,
    cells: list[str],
    perturbation_source: str,
    modes: list[str],
    anchors: list[int],
    state_subsets: list[str],
    strata_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    strata_lookup = {
        (row["cell"], int(row["anchor"]), int(row["episode_row"])): row[
            "state_stratum"
        ]
        for row in strata_rows
    }
    output = []
    for cell in cells:
        residual_path = inputs_dir / f"{cell}_residuals.npz"
        if not residual_path.is_file():
            raise FileNotFoundError(residual_path)
        with np.load(residual_path, allow_pickle=False) as residuals:
            learned_positions_all = residuals["pred_q_px_xy"]
            gt_positions_all = residuals["gt_q_px_xy"]
            learned_frames_all = residuals["pred_frames_hwc_uint8"]
            gt_frames_all = residuals["gt_frames_hwc_uint8"]

            for mode in modes:
                for anchor in anchors:
                    mode_dir = (
                        eval_dir
                        / f"model={cell}"
                        / f"source={perturbation_source}"
                        / f"anchor_{anchor:03d}"
                        / mode
                    )
                    states_path = mode_dir / "simulated_states.npz"
                    frames_path = mode_dir / "simulated_frames.npz"
                    if not states_path.is_file():
                        raise FileNotFoundError(states_path)
                    if not frames_path.is_file():
                        raise FileNotFoundError(
                            f"{frames_path} is required for frame correlations"
                        )
                    with np.load(states_path, allow_pickle=False) as states:
                        episode_rows = states["episode_rows"].astype(np.int64)
                        simulated_positions = states["positions"].astype(
                            np.float64,
                            copy=False,
                        )
                    with np.load(frames_path, allow_pickle=False) as frames:
                        frame_episode_rows = frames["episode_rows"].astype(
                            np.int64
                        )
                        if not np.array_equal(
                            episode_rows,
                            frame_episode_rows,
                        ):
                            raise ValueError(
                                "State/frame episode rows differ for "
                                f"{cell}/{mode}/anchor={anchor}"
                            )
                        simulated_frames = frames["frames"]

                    num_steps = int(simulated_positions.shape[1])
                    stop = int(anchor) + num_steps
                    learned_positions = learned_positions_all[
                        episode_rows,
                        anchor:stop,
                    ]
                    gt_positions = gt_positions_all[
                        episode_rows,
                        anchor:stop,
                    ]
                    learned_frames = learned_frames_all[
                        episode_rows,
                        anchor:stop,
                    ]
                    gt_frames = gt_frames_all[
                        episode_rows,
                        anchor:stop,
                    ]

                    for state_subset in state_subsets:
                        mask = _state_subset_mask(
                            episode_rows,
                            cell=cell,
                            anchor=anchor,
                            state_subset=state_subset,
                            strata_lookup=strata_lookup,
                        )
                        row = {
                            "cell": cell,
                            "perturbation_source": perturbation_source,
                            "mode": mode,
                            "state_subset": state_subset,
                            "anchor": int(anchor),
                            "num_episodes": int(mask.sum()),
                            "num_steps": num_steps,
                        }
                        if not mask.any():
                            row.update(
                                _prefixed(
                                    "position",
                                    _nan_correlation_bundle(),
                                )
                            )
                            row["position_direct_learned_simulator_rmse_px"] = (
                                math.nan
                            )
                            row.update(
                                _prefixed(
                                    "frame",
                                    _nan_correlation_bundle(),
                                )
                            )
                            row[
                                "frame_direct_learned_simulator_rmse_normalized"
                            ] = math.nan
                            output.append(row)
                            continue

                        learned_position_subset = learned_positions[mask]
                        simulated_position_subset = simulated_positions[mask]
                        gt_position_subset = gt_positions[mask]
                        position_bundle = error_curve_correlations(
                            position_error_curves(
                                learned_position_subset,
                                gt_position_subset,
                            ),
                            position_error_curves(
                                simulated_position_subset,
                                gt_position_subset,
                            ),
                        )
                        row.update(_prefixed("position", position_bundle))
                        row[
                            "position_direct_learned_simulator_rmse_px"
                        ] = direct_position_rmse(
                            learned_position_subset,
                            simulated_position_subset,
                        )

                        learned_frame_subset = learned_frames[mask]
                        simulated_frame_subset = simulated_frames[mask]
                        gt_frame_subset = gt_frames[mask]
                        frame_bundle = error_curve_correlations(
                            frame_error_curves(
                                learned_frame_subset,
                                gt_frame_subset,
                            ),
                            frame_error_curves(
                                simulated_frame_subset,
                                gt_frame_subset,
                            ),
                        )
                        row.update(_prefixed("frame", frame_bundle))
                        row[
                            "frame_direct_learned_simulator_rmse_normalized"
                        ] = direct_frame_rmse(
                            learned_frame_subset,
                            simulated_frame_subset,
                        )
                        output.append(row)
    return output


def _plot_correlations(
    *,
    output_dir: Path,
    comparison_name: str,
    cells: list[str],
    rows: list[dict[str, object]],
    mode: str,
    state_subset: str,
    metric_kind: str,
) -> Path:
    selected = [
        row
        for row in rows
        if row["mode"] == mode and row["state_subset"] == state_subset
    ]
    anchors = _anchors(selected)
    specs = [
        ("episode_score_correlation", "episode score"),
        (
            "mean_within_episode_temporal_correlation",
            "within episode",
        ),
        ("population_mean_curve_correlation", "population mean"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), sharey=True)
    for axis, (suffix, title) in zip(axes, specs):
        for cell in cells:
            lookup = {
                int(row["anchor"]): row
                for row in selected
                if row["cell"] == cell
            }
            values = [
                _to_float(
                    lookup.get(anchor, {}).get(f"{metric_kind}_{suffix}")
                )
                for anchor in anchors
            ]
            axis.plot(anchors, values, marker="o", label=cell)
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.3)
        axis.set_title(title)
        axis.set_xlabel("anchor timestep h")
        axis.set_ylim(-1.05, 1.05)
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Pearson correlation")
    axes[-1].legend(fontsize=8)
    fig.suptitle(
        f"{metric_kind.capitalize()} error correlations "
        f"({_display_token(mode)}, {_display_token(state_subset)})"
    )
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / (
        f"{comparison_name}_{_filename_token(mode)}_"
        f"{metric_kind}_correlations.png"
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _write_correlation_markdown(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    lines = ["# Perturbation-Amplification Correlations\n"]
    for state_subset in STATE_SUBSETS:
        lines.append(f"## {_display_token(state_subset).title()}\n")
        for mode in PRIMARY_MODES:
            selected = [
                row
                for row in rows
                if row["state_subset"] == state_subset and row["mode"] == mode
            ]
            if not selected:
                continue
            lines.append(f"### {_display_token(mode).title()}\n")
            table_rows = []
            for row in sorted(
                selected,
                key=lambda item: (item["cell"], int(item["anchor"])),
            ):
                table_rows.append(
                    [
                        str(row["cell"]),
                        str(row["anchor"]),
                        str(row["num_episodes"]),
                        _fmt(row["position_episode_score_correlation"], 3),
                        _fmt(
                            row[
                                "position_mean_within_episode_temporal_correlation"
                            ],
                            3,
                        ),
                        _fmt(
                            row[
                                "position_population_mean_curve_correlation"
                            ],
                            4,
                        ),
                        _fmt(
                            row[
                                "position_direct_learned_simulator_rmse_px"
                            ],
                            2,
                        ),
                        (
                            f"{row['position_episode_score_valid_count']}/"
                            f"{row['position_within_episode_valid_count']}"
                        ),
                        _fmt(row["frame_episode_score_correlation"], 3),
                        _fmt(
                            row[
                                "frame_mean_within_episode_temporal_correlation"
                            ],
                            3,
                        ),
                        _fmt(
                            row["frame_population_mean_curve_correlation"],
                            4,
                        ),
                        _fmt(
                            row[
                                "frame_direct_learned_simulator_rmse_normalized"
                            ],
                            4,
                        ),
                        (
                            f"{row['frame_episode_score_valid_count']}/"
                            f"{row['frame_within_episode_valid_count']}"
                        ),
                    ]
                )
            lines.append(
                _markdown_table(
                    [
                        "cell",
                        "anchor",
                        "episodes",
                        "pos episode",
                        "pos within",
                        "pos population",
                        "pos direct RMSE",
                        "pos valid episode/within",
                        "frame episode",
                        "frame within",
                        "frame population",
                        "frame direct RMSE",
                        "frame valid episode/within",
                    ],
                    table_rows,
                )
            )
            lines.append("")
    path.write_text("\n".join(lines) + "\n")


def _write_strata_summary(
    path: Path,
    rows: list[dict[str, str]],
) -> None:
    groups: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["cell"], int(row["anchor"]))].append(row)
    table_rows = []
    for (cell, anchor), group in sorted(groups.items()):
        num_episodes = len(group)
        collision_count = sum(
            row["state_stratum"] == "collision_conditioned" for row in group
        )
        table_rows.append(
            [
                cell,
                str(anchor),
                str(num_episodes),
                str(num_episodes - collision_count),
                str(collision_count),
                _fmt(collision_count / max(1, num_episodes), 3),
                _fmt(
                    _finite_mean(
                        [
                            _to_float(row["affected_object_count"])
                            for row in group
                        ]
                    ),
                    3,
                ),
                _fmt(
                    _finite_mean(
                        [
                            _to_float(row["event_proxy_agree"])
                            for row in group
                        ]
                    ),
                    3,
                ),
            ]
        )
    path.write_text(
        "# Anchor State Strata\n\n"
        + _markdown_table(
            [
                "cell",
                "anchor",
                "episodes",
                "free flight",
                "collision conditioned",
                "conditioned fraction",
                "mean affected objects",
                "event/proxy agreement",
            ],
            table_rows,
        )
        + "\n"
    )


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
    stratified = []
    for state_subset in STATE_SUBSETS:
        subset_rows, _ = _aggregate(
            raw_rows,
            state_subset=state_subset,
        )
        stratified.extend(subset_rows)
    stratified_path = (
        eval_dir / "perturbation_amplification_metrics_stratified.csv"
    )
    _write_csv(stratified_path, stratified)

    run_metadata_path = eval_dir / "perturbation_amplification_run_metadata.json"
    if not run_metadata_path.is_file():
        raise FileNotFoundError(run_metadata_path)
    run_metadata = _read_json(run_metadata_path)
    inputs_dir = Path(str(run_metadata["inputs_dir"])).resolve()
    strata_path = eval_dir / "anchor_state_strata.csv"
    if not strata_path.is_file():
        raise FileNotFoundError(
            f"{strata_path} is required for state-stratified summaries"
        )
    strata_rows = _read_csv(strata_path)
    strata_summary_path = eval_dir / "anchor_state_strata_summary.md"
    _write_strata_summary(strata_summary_path, strata_rows)

    plot_modes = list(dict.fromkeys([args.main_mode, *args.plot_modes]))
    available_modes = {row["mode"] for row in raw_rows}
    missing_modes = [mode for mode in plot_modes if mode not in available_modes]
    if missing_modes:
        raise ValueError(
            f"Requested plot modes are absent from the evaluation: {missing_modes}. "
            f"Available modes: {sorted(available_modes)}"
        )
    correlation_modes = [
        mode for mode in PRIMARY_MODES if mode in available_modes
    ]
    missing_correlation_modes = [
        mode for mode in PRIMARY_MODES if mode not in correlation_modes
    ]
    if missing_correlation_modes:
        raise ValueError(
            "The stratified correlation analysis requires modes "
            f"{PRIMARY_MODES}; missing {missing_correlation_modes}"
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

    correlations = _compute_correlations(
        eval_dir=eval_dir,
        inputs_dir=inputs_dir,
        cells=args.cells,
        perturbation_source=args.perturbation_source,
        modes=correlation_modes,
        anchors=anchors,
        state_subsets=STATE_SUBSETS,
        strata_rows=strata_rows,
    )
    correlations_path = (
        eval_dir / "perturbation_amplification_correlations.csv"
    )
    correlations_md_path = (
        eval_dir / "perturbation_amplification_correlations.md"
    )
    _write_csv(correlations_path, correlations)
    _write_correlation_markdown(correlations_md_path, correlations)

    stratified_plots = []
    stratified_dir = eval_dir / "stratified"
    for state_subset in STATE_SUBSETS:
        subset_dir = stratified_dir / f"state_subset={state_subset}"
        subset_plots_dir = subset_dir / "plots"
        subset_plots_dir.mkdir(parents=True, exist_ok=True)
        subset_aggregated = [
            row
            for row in stratified
            if row.get("state_subset") == state_subset
        ]
        subset_correlations = [
            row
            for row in correlations
            if row["state_subset"] == state_subset
        ]
        _write_csv(subset_dir / "metrics.csv", subset_aggregated)
        _write_csv(subset_dir / "correlations.csv", subset_correlations)
        for mode in plot_modes:
            if not any(row["mode"] == mode for row in subset_aggregated):
                continue
            mode_name = (
                f"{args.comparison_name}_{_filename_token(mode)}"
            )
            stratified_plots.extend(
                [
                    _plot_error_curves(
                        eval_dir=subset_plots_dir,
                        comparison_name=mode_name,
                        cells=args.cells,
                        rows=subset_aggregated,
                        perturbation_source=args.perturbation_source,
                        mode=mode,
                        metric_kind="frame",
                    ),
                    _plot_error_curves(
                        eval_dir=subset_plots_dir,
                        comparison_name=mode_name,
                        cells=args.cells,
                        rows=subset_aggregated,
                        perturbation_source=args.perturbation_source,
                        mode=mode,
                        metric_kind="position",
                    ),
                    _plot_anchor_heatmap(
                        eval_dir=subset_plots_dir,
                        comparison_name=mode_name,
                        cells=args.cells,
                        rows=subset_aggregated,
                        perturbation_source=args.perturbation_source,
                        mode=mode,
                    ),
                    _plot_ratio_curves(
                        eval_dir=subset_plots_dir,
                        comparison_name=mode_name,
                        cells=args.cells,
                        rows=subset_aggregated,
                        perturbation_source=args.perturbation_source,
                        mode=mode,
                    ),
                ]
            )
            if mode in correlation_modes:
                stratified_plots.extend(
                    [
                        _plot_correlations(
                            output_dir=subset_plots_dir,
                            comparison_name=args.comparison_name,
                            cells=args.cells,
                            rows=correlations,
                            mode=mode,
                            state_subset=state_subset,
                            metric_kind="position",
                        ),
                        _plot_correlations(
                            output_dir=subset_plots_dir,
                            comparison_name=args.comparison_name,
                            cells=args.cells,
                            rows=correlations,
                            mode=mode,
                            state_subset=state_subset,
                            metric_kind="frame",
                        ),
                    ]
                )

    summary = {
        "eval_dir": str(eval_dir),
        "raw_metrics": str(raw_path),
        "aggregated_metrics": str(aggregate_path),
        "stratified_metrics": str(stratified_path),
        "anchor_state_strata": str(strata_path),
        "anchor_state_strata_summary": str(strata_summary_path),
        "correlations": str(correlations_path),
        "correlations_markdown": str(correlations_md_path),
        "cells": args.cells,
        "perturbation_source": args.perturbation_source,
        "main_mode": args.main_mode,
        "plot_modes": plot_modes,
        "inputs_dir": str(inputs_dir),
        "metric_keys": metric_keys,
        "plots": [str(path) for path in plots],
        "stratified_plots": [str(path) for path in stratified_plots],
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
    md.append(
        "Results are also reported for `all`, `free_flight`, and "
        "`collision_conditioned` episode-anchor subsets. Learned and "
        "simulator metrics use the same episode mask within each subset.\n"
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
    md.append(
        f"\nStratified CSV: "
        f"[{stratified_path.name}]({stratified_path.name})"
    )
    md.append(
        f"\nCorrelations: "
        f"[{correlations_md_path.name}]({correlations_md_path.name})"
    )
    md.append(
        f"\nState strata: "
        f"[{strata_summary_path.name}]({strata_summary_path.name})"
    )
    summary_md = eval_dir / "perturbation_amplification_summary.md"
    summary_md.write_text("\n".join(md) + "\n")

    print(f"Wrote {aggregate_path}")
    print(f"Wrote {stratified_path}")
    print(f"Wrote {correlations_path}")
    print(f"Wrote {correlations_md_path}")
    print(f"Wrote {strata_summary_path}")
    print(f"Wrote {summary_md}")
    for plot in plots:
        print(f"Wrote {plot}")
    for plot in stratified_plots:
        print(f"Wrote {plot}")


if __name__ == "__main__":
    main()
