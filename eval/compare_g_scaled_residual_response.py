#!/usr/bin/env python3
"""Compare paired residual-scaling responses for free-collision and native-delta G."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics.paired_error_amplification import (  # noqa: E402
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_ORDER,
    STATE_SUBSET_LABELS,
    STATE_SUBSETS,
    align_episode_axis,
    bootstrap_weights,
    interval,
    load_npz,
    read_csv,
    read_json,
    seed_for,
    state_subset_masks,
    validate_matching_strata,
    write_csv,
    write_json,
)
from eval.metrics.perturbation_correlations import (  # noqa: E402
    frame_error_curves,
    position_error_curves,
)
from eval.metrics.residual_scaling import (  # noqa: E402
    local_log_scaling_exponent,
    persistent_saturation_time,
    scale_token,
)


DEFAULT_FREE_ROOT = Path(
    "outputs/matrix_a_g/balls/G_v4_warmstart_first_step_residual_scaling"
)
DEFAULT_NATIVE_ROOT = Path(
    "outputs/matrix_a_g/balls/"
    "G_v4_warmstart_position_only_native_delta_prior_first_step_residual_scaling"
)
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/matrix_a_g/balls/"
    "G_v4_warmstart_vs_native_delta_error_amplification"
)
CELLS = {
    "free_collision": "G_v4_warmstart",
    "native_delta": "G_v4_warmstart_position_only_native_delta_prior",
}
SOURCE_ORDER = ("simulator", "direct_first_step", "direct_every_step")
SOURCE_LABELS = {
    "simulator": "Perturbed simulator",
    "direct_first_step": "Direct prior, first step",
    "direct_every_step": "Direct prior, every step",
}
SCALE_LABELS = {
    0.0: "0",
    1.0 / 32.0: "1/32",
    1.0 / 16.0: "1/16",
    1.0 / 8.0: "1/8",
    1.0 / 4.0: "1/4",
    1.0 / 2.0: "1/2",
    3.0 / 4.0: "3/4",
    1.0: "1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--free-collision-root", type=Path, default=DEFAULT_FREE_ROOT)
    parser.add_argument("--native-delta-root", type=Path, default=DEFAULT_NATIVE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--episode-manifest",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "paired_episode_manifest.json",
    )
    parser.add_argument("--mode", default="position_velocity", choices=["position_velocity"])
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--saturation-derangements", type=int, default=3)
    parser.add_argument("--saturation-persistence", type=int, default=5)
    return parser.parse_args()


def _roots(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "free_collision": args.free_collision_root.resolve(),
        "native_delta": args.native_delta_root.resolve(),
    }


def _align_scale_episode_axis(
    values: np.ndarray,
    source_episode_ids: np.ndarray,
    target_episode_ids: np.ndarray,
) -> np.ndarray:
    transposed = np.moveaxis(np.asarray(values), 1, 0)
    aligned = align_episode_axis(
        transposed, source_episode_ids, target_episode_ids
    )
    return np.moveaxis(aligned, 0, 1)


def _validate_simulator_metadata(
    roots: dict[str, Path],
    mode: str,
) -> tuple[np.ndarray, int, int, dict[str, Path]]:
    metadata = {
        model: read_json(root / "simulator/perturbation_amplification_run_metadata.json")
        for model, root in roots.items()
    }
    reference = metadata["free_collision"]
    scales = np.asarray(reference["residual_scales"], dtype=np.float64)
    anchors = [int(value) for value in reference["anchors"]]
    if anchors != [10]:
        raise ValueError(f"Expected scaling anchor 10, got {anchors}")
    comparison_steps = int(reference["comparison_steps"])
    for model in MODEL_ORDER:
        current = metadata[model]
        if list(current["cells"]) != [CELLS[model]]:
            raise ValueError(f"Unexpected simulator cell for {model}")
        if current["perturbation_source"] != "posterior_residual":
            raise ValueError("Expected posterior-residual scaling")
        if mode not in current["modes"]:
            raise ValueError(f"Mode {mode!r} is missing for {model}")
        np.testing.assert_allclose(
            np.asarray(current["residual_scales"], dtype=np.float64),
            scales,
            rtol=0.0,
            atol=0.0,
        )
        if int(current["comparison_steps"]) != comparison_steps:
            raise ValueError("Scaling comparison windows differ")
    residual_paths = {
        model: Path(str(metadata[model]["inputs_dir"])).resolve()
        / f"{CELLS[model]}_residuals.npz"
        for model in MODEL_ORDER
    }
    return scales, anchors[0], comparison_steps, residual_paths


def _load_residual_targets(
    path: Path,
    episode_ids: np.ndarray,
    *,
    anchor: int,
    comparison_steps: int,
) -> dict[str, np.ndarray]:
    residuals = load_npz(
        path,
        keys=(
            "episode_indices",
            "gt_q_px_xy",
            "gt_frames_hwc_uint8",
        ),
    )
    window = slice(anchor, anchor + comparison_steps)
    return {
        "position": align_episode_axis(
            residuals["gt_q_px_xy"], residuals["episode_indices"], episode_ids
        )[:, window],
        "frame": align_episode_axis(
            residuals["gt_frames_hwc_uint8"],
            residuals["episode_indices"],
            episode_ids,
        )[:, window],
    }


def _load_simulator_curves(
    *,
    root: Path,
    cell: str,
    episode_ids: np.ndarray,
    scales: np.ndarray,
    anchor: int,
    mode: str,
    gt: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    position_curves = []
    frame_curves = []
    base = (
        root
        / "simulator"
        / f"model={cell}"
        / "source=posterior_residual"
        / f"anchor_{anchor:03d}"
        / mode
    )
    for scale in scales:
        scale_dir = base / f"scale={scale_token(float(scale))}"
        states = load_npz(
            scale_dir / "simulated_states.npz",
            keys=("episode_indices", "positions"),
        )
        positions = align_episode_axis(
            states["positions"], states["episode_indices"], episode_ids
        )
        frames = load_npz(
            scale_dir / "simulated_frames.npz",
            keys=("episode_indices", "frames"),
        )
        rendered = align_episode_axis(
            frames["frames"], frames["episode_indices"], episode_ids
        )
        position_curves.append(position_error_curves(positions, gt["position"]))
        frame_curves.append(frame_error_curves(rendered, gt["frame"]))
    return {
        "position": np.stack(position_curves, axis=0),
        "frame": np.stack(frame_curves, axis=0),
    }


def _load_direct_curves(
    path: Path,
    episode_ids: np.ndarray,
    scales: np.ndarray,
    *,
    anchor: int,
    comparison_steps: int,
) -> dict[str, np.ndarray]:
    bundle = load_npz(
        path,
        keys=(
            "scales",
            "episode_indices",
            "anchor",
            "comparison_steps",
            "positions_px_xy",
            "position_mse_curves",
            "frame_mse_curves",
        ),
    )
    np.testing.assert_allclose(bundle["scales"], scales, rtol=0.0, atol=0.0)
    if int(bundle["anchor"]) != int(anchor):
        raise ValueError(f"Direct intervention anchor mismatch in {path}")
    if int(bundle["comparison_steps"]) != int(comparison_steps):
        raise ValueError(f"Direct intervention window mismatch in {path}")
    return {
        "position_state": _align_scale_episode_axis(
            bundle["positions_px_xy"], bundle["episode_indices"], episode_ids
        ),
        "position": _align_scale_episode_axis(
            bundle["position_mse_curves"], bundle["episode_indices"], episode_ids
        ),
        "frame": _align_scale_episode_axis(
            bundle["frame_mse_curves"], bundle["episode_indices"], episode_ids
        ),
    }


def _position_saturation_ceiling(gt: np.ndarray, derangements: int) -> np.ndarray:
    count = min(int(derangements), max(0, gt.shape[0] - 1))
    if count <= 0:
        raise ValueError("At least two episodes are required for saturation")
    curves = [
        position_error_curves(np.roll(gt, shift, axis=0), gt)
        for shift in range(1, count + 1)
    ]
    return np.mean(np.stack(curves), axis=(0, 1))


def _frame_saturation_ceiling(gt: np.ndarray, derangements: int) -> np.ndarray:
    count = min(int(derangements), max(0, gt.shape[0] - 1))
    if count <= 0:
        raise ValueError("At least two episodes are required for saturation")
    curves = [
        frame_error_curves(np.roll(gt, shift, axis=0), gt)
        for shift in range(1, count + 1)
    ]
    return np.mean(np.stack(curves), axis=(0, 1))


def _t90_values(
    curves: np.ndarray,
    ceiling: np.ndarray,
    persistence: int,
) -> np.ndarray:
    values = np.asarray(
        [
            persistent_saturation_time(
                curve,
                ceiling,
                persistence=persistence,
            )
            for curve in curves
        ],
        dtype=np.float64,
    )
    values[values < 0] = np.nan
    return values


def _summary_values(
    curves: np.ndarray,
    ceiling: np.ndarray,
    persistence: int,
) -> dict[str, np.ndarray]:
    return {
        "mean_over_time": np.mean(curves, axis=-1),
        "auc": np.trapz(curves, axis=-1),
        "final": curves[..., -1],
        "persistent_t90": _t90_values(curves, ceiling, persistence),
    }


def _paired_summary_contrast(
    reference: np.ndarray,
    candidate: np.ndarray,
    statistic: str,
) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    finite = np.isfinite(reference) & np.isfinite(candidate)
    if not finite.any():
        return {
            "difference": math.nan,
            "difference_ci95_lower": math.nan,
            "difference_ci95_upper": math.nan,
            "ratio": math.nan,
            "ratio_ci95_lower": math.nan,
            "ratio_ci95_upper": math.nan,
            "log2_ratio": math.nan,
            "log2_ratio_ci95_lower": math.nan,
            "log2_ratio_ci95_upper": math.nan,
        }
    reference = reference[finite]
    candidate = candidate[finite]
    difference = candidate - reference
    difference_lower, difference_upper = interval(difference)
    if statistic == "persistent_t90":
        return {
            "difference": float(np.nanmean(difference)),
            "difference_ci95_lower": difference_lower,
            "difference_ci95_upper": difference_upper,
            "ratio": math.nan,
            "ratio_ci95_lower": math.nan,
            "ratio_ci95_upper": math.nan,
            "log2_ratio": math.nan,
            "log2_ratio_ci95_lower": math.nan,
            "log2_ratio_ci95_upper": math.nan,
        }
    ratio = candidate / np.maximum(reference, 1.0e-12)
    ratio_lower, ratio_upper = interval(ratio)
    log_ratio = np.log2(np.maximum(ratio, 1.0e-12))
    log_lower, log_upper = interval(log_ratio)
    return {
        "difference": float(np.mean(candidate) - np.mean(reference)),
        "difference_ci95_lower": difference_lower,
        "difference_ci95_upper": difference_upper,
        "ratio": float(np.mean(candidate) / max(np.mean(reference), 1.0e-12)),
        "ratio_ci95_lower": ratio_lower,
        "ratio_ci95_upper": ratio_upper,
        "log2_ratio": float(
            np.log2(
                max(np.mean(candidate) / max(np.mean(reference), 1.0e-12), 1.0e-12)
            )
        ),
        "log2_ratio_ci95_lower": log_lower,
        "log2_ratio_ci95_upper": log_upper,
    }


def _compute_statistics(
    *,
    model_curves: dict[str, dict[str, dict[str, np.ndarray]]],
    masks: dict[str, np.ndarray],
    scales: np.ndarray,
    ceilings: dict[str, np.ndarray],
    bootstrap_samples: int,
    bootstrap_seed: int,
    persistence: int,
    mode: str,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict[tuple[str, str, str, str], np.ndarray],
]:
    curve_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    contrast_rows: list[dict[str, object]] = []
    curve_contrast_rows: list[dict[str, object]] = []
    means: dict[tuple[str, str, str, str], np.ndarray] = {}
    for subset in STATE_SUBSETS:
        mask = masks[subset]
        if not mask.any():
            continue
        for source in SOURCE_ORDER:
            for metric in ("position", "frame"):
                selected = {
                    model: model_curves[model][source][metric][:, mask]
                    for model in MODEL_ORDER
                }
                condition_means = {
                    model: np.mean(values, axis=1)
                    for model, values in selected.items()
                }
                for model in MODEL_ORDER:
                    means[(model, subset, source, metric)] = condition_means[model]
                for scale_index, scale in enumerate(scales):
                    weights = bootstrap_weights(
                        int(mask.sum()),
                        samples=bootstrap_samples,
                        seed=seed_for(
                            bootstrap_seed,
                            subset,
                            source,
                            metric,
                            float(scale),
                        ),
                    )
                    draws = {
                        model: weights @ selected[model][scale_index]
                        for model in MODEL_ORDER
                    }
                    for model in MODEL_ORDER:
                        mean_curve = condition_means[model][scale_index]
                        lower = np.quantile(draws[model], 0.025, axis=0)
                        upper = np.quantile(draws[model], 0.975, axis=0)
                        for timestep in range(mean_curve.size):
                            curve_rows.append(
                                {
                                    "model": model,
                                    "model_label": MODEL_LABELS[model],
                                    "mode": mode,
                                    "state_subset": subset,
                                    "source": source,
                                    "metric": metric,
                                    "residual_scale": float(scale),
                                    "relative_timestep": timestep,
                                    "num_episodes": int(mask.sum()),
                                    "mean": float(mean_curve[timestep]),
                                    "ci95_lower": float(lower[timestep]),
                                    "ci95_upper": float(upper[timestep]),
                                }
                            )
                    reference_mean = condition_means["free_collision"][scale_index]
                    candidate_mean = condition_means["native_delta"][scale_index]
                    both_zero = (
                        np.maximum(np.abs(reference_mean), np.abs(candidate_mean))
                        <= 1.0e-12
                    )
                    ratio = candidate_mean / np.maximum(reference_mean, 1.0e-12)
                    log_ratio = np.log2(np.maximum(ratio, 1.0e-12))
                    log_ratio[both_zero] = np.nan
                    reference_draws = draws["free_collision"]
                    candidate_draws = draws["native_delta"]
                    draw_ratio = candidate_draws / np.maximum(
                        reference_draws, 1.0e-12
                    )
                    draw_log_ratio = np.log2(np.maximum(draw_ratio, 1.0e-12))
                    for timestep in range(reference_mean.size):
                        finite_draws = draw_log_ratio[:, timestep]
                        if both_zero[timestep]:
                            log_lower = log_upper = math.nan
                        else:
                            log_lower, log_upper = interval(finite_draws)
                        curve_contrast_rows.append(
                            {
                                "mode": mode,
                                "state_subset": subset,
                                "source": source,
                                "metric": metric,
                                "residual_scale": float(scale),
                                "relative_timestep": timestep,
                                "num_episodes": int(mask.sum()),
                                "reference_mean": float(reference_mean[timestep]),
                                "candidate_mean": float(candidate_mean[timestep]),
                                "difference": float(
                                    candidate_mean[timestep] - reference_mean[timestep]
                                ),
                                "log2_ratio": float(log_ratio[timestep]),
                                "log2_ratio_ci95_lower": log_lower,
                                "log2_ratio_ci95_upper": log_upper,
                            }
                        )

                    summary_draws = {
                        model: _summary_values(
                            draws[model], ceilings[metric], persistence
                        )
                        for model in MODEL_ORDER
                    }
                    summary_means = {
                        model: _summary_values(
                            condition_means[model][scale_index][None],
                            ceilings[metric],
                            persistence,
                        )
                        for model in MODEL_ORDER
                    }
                    for statistic in (
                        "mean_over_time",
                        "auc",
                        "final",
                        "persistent_t90",
                    ):
                        for model in MODEL_ORDER:
                            values = summary_draws[model][statistic]
                            lower_value, upper_value = interval(values)
                            estimate = float(summary_means[model][statistic][0])
                            summary_rows.append(
                                {
                                    "model": model,
                                    "model_label": MODEL_LABELS[model],
                                    "mode": mode,
                                    "state_subset": subset,
                                    "source": source,
                                    "metric": metric,
                                    "residual_scale": float(scale),
                                    "statistic": statistic,
                                    "num_episodes": int(mask.sum()),
                                    "value": estimate,
                                    "ci95_lower": lower_value,
                                    "ci95_upper": upper_value,
                                }
                            )
                        contrast_rows.append(
                            {
                                "mode": mode,
                                "state_subset": subset,
                                "source": source,
                                "metric": metric,
                                "residual_scale": float(scale),
                                "statistic": statistic,
                                "num_episodes": int(mask.sum()),
                                "reference_value": float(
                                    summary_means["free_collision"][statistic][0]
                                ),
                                "candidate_value": float(
                                    summary_means["native_delta"][statistic][0]
                                ),
                                **_paired_summary_contrast(
                                    summary_draws["free_collision"][statistic],
                                    summary_draws["native_delta"][statistic],
                                    statistic,
                                ),
                            }
                        )
    return curve_rows, summary_rows, contrast_rows, curve_contrast_rows, means


def _add_normalized_response(
    rows: list[dict[str, object]],
) -> None:
    lookup = {
        (
            str(row["model"]),
            str(row["state_subset"]),
            str(row["source"]),
            str(row["metric"]),
            str(row["statistic"]),
            float(row["residual_scale"]),
        ): row
        for row in rows
    }
    for row in rows:
        denominator = lookup[
            (
                str(row["model"]),
                str(row["state_subset"]),
                str(row["source"]),
                str(row["metric"]),
                str(row["statistic"]),
                1.0,
            )
        ]["value"]
        if str(row["statistic"]) == "persistent_t90" or not np.isfinite(
            float(denominator)
        ) or float(denominator) == 0.0:
            row["normalized_by_alpha_1"] = math.nan
        else:
            row["normalized_by_alpha_1"] = float(row["value"]) / float(
                denominator
            )


def _compute_local_exponents(
    means: dict[tuple[str, str, str, str], np.ndarray],
    scales: np.ndarray,
) -> list[dict[str, object]]:
    rows = []
    for (model, subset, source, metric), values in means.items():
        centers, exponent = local_log_scaling_exponent(scales, values)
        for scale_index, center in enumerate(centers):
            for timestep in range(exponent.shape[1]):
                rows.append(
                    {
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "state_subset": subset,
                        "source": source,
                        "metric": metric,
                        "scale_geometric_center": float(center),
                        "relative_timestep": timestep,
                        "local_scaling_exponent": float(
                            exponent[scale_index, timestep]
                        ),
                    }
                )
    return rows


def _summary_lookup(
    rows: list[dict[str, object]],
) -> dict[tuple[str, str, str, str, float, str], dict[str, object]]:
    return {
        (
            str(row["model"]),
            str(row["state_subset"]),
            str(row["source"]),
            str(row["metric"]),
            float(row["residual_scale"]),
            str(row["statistic"]),
        ): row
        for row in rows
    }


def _plot_auc_profiles(
    path: Path,
    rows: list[dict[str, object]],
    scales: np.ndarray,
    *,
    sources: tuple[str, ...],
    title: str,
) -> None:
    lookup = _summary_lookup(rows)
    columns = len(sources)
    fig, axes = plt.subplots(
        2,
        columns,
        figsize=(6.25 * columns, 8.5),
        squeeze=False,
        constrained_layout=True,
    )
    x = np.arange(scales.size)
    for row_index, metric in enumerate(("position", "frame")):
        for column, source in enumerate(sources):
            axis = axes[row_index, column]
            for model in MODEL_ORDER:
                selected = [
                    lookup[(model, "all", source, metric, float(scale), "auc")]
                    for scale in scales
                ]
                denominator = max(float(selected[-1]["value"]), 1.0e-12)
                values = np.asarray(
                    [row["value"] for row in selected], dtype=float
                ) / denominator
                lower = np.asarray(
                    [row["ci95_lower"] for row in selected], dtype=float
                ) / denominator
                upper = np.asarray(
                    [row["ci95_upper"] for row in selected], dtype=float
                ) / denominator
                axis.plot(
                    x,
                    values,
                    color=MODEL_COLORS[model],
                    marker="o",
                    linewidth=2,
                    label=MODEL_LABELS[model],
                )
                axis.fill_between(
                    x,
                    lower,
                    upper,
                    color=MODEL_COLORS[model],
                    alpha=0.12,
                )
            axis.set_xticks(x)
            axis.set_xticklabels([SCALE_LABELS[float(scale)] for scale in scales])
            axis.set_xlabel("Residual scale α")
            axis.set_ylabel(
                "Position AUC / AUC at α=1"
                if metric == "position"
                else "Frame AUC / AUC at α=1"
            )
            axis.set_yscale("log")
            axis.set_title(SOURCE_LABELS[source])
            axis.grid(alpha=0.25)
        axes[row_index, 0].legend(fontsize=8)
    fig.suptitle(title, fontsize=15, y=1.01)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _curve_contrast_matrix(
    rows: list[dict[str, object]],
    *,
    subset: str,
    source: str,
    metric: str,
    scales: np.ndarray,
) -> np.ndarray:
    lookup = {
        (float(row["residual_scale"]), int(row["relative_timestep"])): float(
            row["log2_ratio"]
        )
        for row in rows
        if row["state_subset"] == subset
        and row["source"] == source
        and row["metric"] == metric
    }
    timesteps = sorted({key[1] for key in lookup})
    return np.asarray(
        [[lookup[(float(scale), timestep)] for timestep in timesteps] for scale in scales]
    )


def _plot_ratio_heatmaps(
    path: Path,
    rows: list[dict[str, object]],
    scales: np.ndarray,
    *,
    sources: tuple[str, ...],
    title: str,
) -> None:
    matrices = [
        _curve_contrast_matrix(
            rows,
            subset="all",
            source=source,
            metric=metric,
            scales=scales,
        )
        for metric in ("position", "frame")
        for source in sources
    ]
    finite_arrays = [matrix[np.isfinite(matrix)] for matrix in matrices]
    finite = np.concatenate([values for values in finite_arrays if values.size])
    limit = max(0.25, float(np.nanpercentile(np.abs(finite), 98)))
    fig, axes = plt.subplots(
        2,
        len(sources),
        figsize=(6 * len(sources), 8),
        squeeze=False,
        constrained_layout=True,
    )
    image = None
    for row_index, metric in enumerate(("position", "frame")):
        for column, source in enumerate(sources):
            matrix = _curve_contrast_matrix(
                rows,
                subset="all",
                source=source,
                metric=metric,
                scales=scales,
            )
            axis = axes[row_index, column]
            image = axis.imshow(
                matrix,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                extent=[0, matrix.shape[1] - 1, -0.5, len(scales) - 0.5],
            )
            axis.set_yticks(np.arange(len(scales)))
            axis.set_yticklabels([SCALE_LABELS[float(scale)] for scale in scales])
            axis.set_xlabel("Relative rollout timestep")
            axis.set_ylabel(f"{metric.capitalize()} residual scale α")
            axis.set_title(SOURCE_LABELS[source])
    if image is not None:
        fig.colorbar(
            image,
            ax=axes,
            label="log₂(native-delta / free-collision)",
            shrink=0.85,
        )
    fig.suptitle(title, fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_compact_summary(
    path: Path,
    contrasts: list[dict[str, object]],
) -> None:
    selected_scales = (1.0 / 8.0, 1.0 / 2.0, 1.0)
    scale_markers = {1.0 / 8.0: "o", 1.0 / 2.0: "s", 1.0: "D"}
    lookup = {
        (
            str(row["source"]),
            str(row["metric"]),
            float(row["residual_scale"]),
            str(row["statistic"]),
        ): row
        for row in contrasts
        if row["state_subset"] == "all"
    }
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    x = np.arange(len(SOURCE_ORDER))
    for row_index, metric in enumerate(("position", "frame")):
        for column, statistic in enumerate(("auc", "final", "persistent_t90")):
            axis = axes[row_index, column]
            for scale in selected_scales:
                selected = [
                    lookup[(source, metric, scale, statistic)]
                    for source in SOURCE_ORDER
                ]
                if statistic == "persistent_t90":
                    values = np.asarray([row["difference"] for row in selected])
                    lower = np.asarray(
                        [row["difference_ci95_lower"] for row in selected]
                    )
                    upper = np.asarray(
                        [row["difference_ci95_upper"] for row in selected]
                    )
                    ylabel = "Native-delta minus free-collision (steps)"
                else:
                    values = np.asarray([row["log2_ratio"] for row in selected])
                    lower = np.asarray(
                        [row["log2_ratio_ci95_lower"] for row in selected]
                    )
                    upper = np.asarray(
                        [row["log2_ratio_ci95_upper"] for row in selected]
                    )
                    ylabel = "log₂(native-delta / free-collision)"
                axis.errorbar(
                    x,
                    values,
                    yerr=np.vstack((values - lower, upper - values)),
                    marker=scale_markers[scale],
                    linewidth=1.5,
                    capsize=3,
                    label=f"α={SCALE_LABELS[scale]}",
                )
            axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
            axis.set_xticks(x)
            axis.set_xticklabels(
                [SOURCE_LABELS[source].replace(", ", "\n") for source in SOURCE_ORDER],
                fontsize=8,
            )
            axis.set_ylabel(ylabel)
            axis.set_title(f"{metric.capitalize()} {statistic.replace('_', ' ')}")
            axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Scaled residual response checkpoint summary", fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_summary(
    path: Path,
    *,
    episode_ids: np.ndarray,
    scales: np.ndarray,
    mode: str,
    gt_position_max_abs_difference: float,
) -> None:
    lines = [
        "# Paired Scaled Residual-Response Comparison",
        "",
        f"- Simulator perturbation mode: `{mode}`",
        f"- Paired episodes: `{len(episode_ids)}`",
        "- Residual scales: `"
        + ", ".join(SCALE_LABELS[float(scale)] for scale in scales)
        + "`",
        "- First forecast anchor: `10` (zero-based)",
        "- Evaluated states: `90`",
        "- Maximum paired GT position export difference: "
        f"`{gt_position_max_abs_difference:.9g}` px",
        "",
        "Simulator, direct first-step, and direct every-step responses are "
        "compared on identical episode and GT-event masks. Heatmaps report "
        "log2 native-delta/free-collision; positive values indicate larger "
        "native-delta error.",
    ]
    path.write_text("\n".join(lines) + "\n")


def _write_combined_summary(output_root: Path) -> None:
    lines = [
        "# G Prior Error-Amplification Comparison",
        "",
        "This directory compares the free-collision and position-only "
        "native-delta checkpoints using `position_velocity` simulator "
        "perturbations for both models.",
        "",
        "## Paired Population",
        "",
        "All primary outputs use 197 shared validation episodes, excluding "
        "episodes `116`, `194`, and `195` before aggregation.",
        "",
        "## Stratified Analysis",
        "",
        "See `stratified/stratified_comparison_summary.md` and the paired "
        "anchor/subset figures.",
        "",
        "## Scaled Injection",
        "",
        "See `scaled/scaled_comparison_summary.md`. The direct first-step and "
        "every-step interventions are each plotted once because they are "
        "independent of the simulator perturbation-mode label.",
    ]
    (output_root / "comparison_summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    roots = _roots(args)
    output_root = args.output_root.resolve()
    output_dir = output_root / "scaled"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_json(args.episode_manifest.resolve())
    episode_ids = np.asarray(manifest["paired_episode_ids"], dtype=np.int64)
    if episode_ids.size != 197:
        raise ValueError(f"Expected 197 paired episodes, got {episode_ids.size}")
    (
        scales,
        anchor,
        comparison_steps,
        residual_paths,
    ) = _validate_simulator_metadata(roots, args.mode)
    if comparison_steps != 90:
        raise ValueError(f"Expected 90 scaling states, got {comparison_steps}")

    targets = {
        model: _load_residual_targets(
            residual_paths[model],
            episode_ids,
            anchor=anchor,
            comparison_steps=comparison_steps,
        )
        for model in MODEL_ORDER
    }
    gt_position_max_abs_difference = float(
        np.max(
            np.abs(
                targets["free_collision"]["position"]
                - targets["native_delta"]["position"]
            )
        )
    )
    if gt_position_max_abs_difference > 2.0e-6:
        raise ValueError(
            "Paired GT positions differ by more than the export tolerance: "
            f"{gt_position_max_abs_difference:.9g} px"
        )
    if not np.array_equal(
        targets["free_collision"]["frame"], targets["native_delta"]["frame"]
    ):
        raise ValueError("Paired GT frames differ between residual bundles")

    strata = {
        model: read_csv(root / "simulator/anchor_state_strata.csv")
        for model, root in roots.items()
    }
    validate_matching_strata(
        strata["free_collision"],
        strata["native_delta"],
        episode_ids,
        reference_cell=CELLS["free_collision"],
        candidate_cell=CELLS["native_delta"],
        anchors=[anchor],
    )
    masks = state_subset_masks(
        strata["native_delta"],
        episode_ids,
        cell=CELLS["native_delta"],
        anchor=anchor,
    )

    model_curves = {}
    for model in MODEL_ORDER:
        root = roots[model]
        model_curves[model] = {
            "simulator": _load_simulator_curves(
                root=root,
                cell=CELLS[model],
                episode_ids=episode_ids,
                scales=scales,
                anchor=anchor,
                mode=args.mode,
                gt=targets[model],
            ),
            "direct_first_step": _load_direct_curves(
                root / "direct_g_intervention/direct_g_scaled_rollouts.npz",
                episode_ids,
                scales,
                anchor=anchor,
                comparison_steps=comparison_steps,
            ),
            "direct_every_step": _load_direct_curves(
                root
                / "direct_g_every_step_intervention/direct_g_scaled_rollouts.npz",
                episode_ids,
                scales,
                anchor=anchor,
                comparison_steps=comparison_steps,
            ),
        }

    reproducibility_controls = {}
    for model in MODEL_ORDER:
        simulator = model_curves[model]["simulator"]
        if not np.array_equal(simulator["position"][0], np.zeros_like(simulator["position"][0])):
            raise RuntimeError(f"{model} simulator alpha=0 position error is nonzero")
        if not np.array_equal(simulator["frame"][0], np.zeros_like(simulator["frame"][0])):
            raise RuntimeError(f"{model} simulator alpha=0 frame error is nonzero")
        first = model_curves[model]["direct_first_step"]
        every = model_curves[model]["direct_every_step"]
        initial_position_state_max_abs_difference_px = float(
            np.max(
                np.abs(
                    first["position_state"][-1, :, 0]
                    - every["position_state"][-1, :, 0]
                )
            )
        )
        initial_position_mse_max_abs_difference = float(
            np.max(
                np.abs(
                    first["position"][-1, :, 0]
                    - every["position"][-1, :, 0]
                )
            )
        )
        initial_frame_max_abs_difference = float(
            np.max(np.abs(first["frame"][-1, :, 0] - every["frame"][-1, :, 0]))
        )
        if initial_position_state_max_abs_difference_px > 2.0e-2:
            raise RuntimeError(
                f"{model} alpha=1 initial position mismatch: "
                f"{initial_position_state_max_abs_difference_px:.9g} px"
            )
        if initial_frame_max_abs_difference > 1.0e-4:
            raise RuntimeError(
                f"{model} alpha=1 initial frame-error mismatch: "
                f"{initial_frame_max_abs_difference:.9g}"
            )
        reproducibility_controls[model] = {
            "alpha_1_initial_position_state_max_abs_difference_px": (
                initial_position_state_max_abs_difference_px
            ),
            "alpha_1_initial_position_mse_curve_max_abs_difference": (
                initial_position_mse_max_abs_difference
            ),
            "alpha_1_initial_frame_mse_curve_max_abs_difference": (
                initial_frame_max_abs_difference
            ),
            "alpha_1_full_position_mse_curve_rmse": float(
                np.sqrt(np.mean((first["position"][-1] - every["position"][-1]) ** 2))
            ),
            "alpha_1_full_frame_mse_curve_rmse": float(
                np.sqrt(np.mean((first["frame"][-1] - every["frame"][-1]) ** 2))
            ),
        }

    ceilings = {
        "position": _position_saturation_ceiling(
            targets["free_collision"]["position"], args.saturation_derangements
        ),
        "frame": _frame_saturation_ceiling(
            targets["free_collision"]["frame"], args.saturation_derangements
        ),
    }
    curves, summaries, contrasts, curve_contrasts, means = _compute_statistics(
        model_curves=model_curves,
        masks=masks,
        scales=scales,
        ceilings=ceilings,
        bootstrap_samples=int(args.bootstrap_samples),
        bootstrap_seed=int(args.bootstrap_seed),
        persistence=int(args.saturation_persistence),
        mode=args.mode,
    )
    _add_normalized_response(summaries)
    exponents = _compute_local_exponents(means, scales)
    write_csv(output_dir / "paired_response_curves.csv", curves)
    write_csv(output_dir / "paired_response_summary.csv", summaries)
    write_csv(output_dir / "paired_bootstrap_contrasts.csv", contrasts)
    write_csv(output_dir / "paired_curve_contrasts.csv", curve_contrasts)
    write_csv(output_dir / "paired_local_scaling_exponents.csv", exponents)
    write_json(
        output_dir / "reproducibility_controls.json",
        {
            "simulator_alpha_0_exact_zero_required": True,
            "direct_alpha_1_initial_state_tolerance": {
                "position_state_px": 2.0e-2,
                "frame_mse_curve": 1.0e-4,
            },
            "independent_direct_rollout_controls": reproducibility_controls,
        },
    )

    _plot_auc_profiles(
        output_dir / "simulator_auc_vs_alpha_position_velocity.png",
        summaries,
        scales,
        sources=("simulator",),
        title="Simulator response under position-velocity injection",
    )
    _plot_auc_profiles(
        output_dir / "direct_intervention_auc_vs_alpha.png",
        summaries,
        scales,
        sources=("direct_first_step", "direct_every_step"),
        title="Direct prior response to posterior correction",
    )
    _plot_ratio_heatmaps(
        output_dir / "simulator_checkpoint_ratio_heatmap_position_velocity.png",
        curve_contrasts,
        scales,
        sources=("simulator",),
        title="Simulator checkpoint contrast: position-velocity injection",
    )
    _plot_ratio_heatmaps(
        output_dir / "direct_intervention_checkpoint_ratio_heatmap.png",
        curve_contrasts,
        scales,
        sources=("direct_first_step", "direct_every_step"),
        title="Direct intervention checkpoint contrast",
    )
    _plot_compact_summary(
        output_dir / "scaled_response_summary.png",
        contrasts,
    )
    _write_summary(
        output_dir / "scaled_comparison_summary.md",
        episode_ids=episode_ids,
        scales=scales,
        mode=args.mode,
        gt_position_max_abs_difference=gt_position_max_abs_difference,
    )
    _write_combined_summary(output_root)
    print(f"Wrote paired scaled comparison to {output_dir}")


if __name__ == "__main__":
    main()
