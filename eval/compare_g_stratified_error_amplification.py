#!/usr/bin/env python3
"""Compare stratified posterior-residual amplification for two G priors."""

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
    bootstrap_scalar_mean,
    bootstrap_weights,
    interval,
    load_npz,
    paired_episode_ids,
    paired_scalar_contrast,
    read_csv,
    read_json,
    seed_for,
    state_subset_masks,
    validate_matching_strata,
    write_csv,
    write_json,
)
from eval.metrics.perturbation_correlations import (  # noqa: E402
    error_curve_correlations,
    frame_error_curves,
    position_error_curves,
)


DEFAULT_FREE_ROOT = Path(
    "outputs/matrix_a_g/balls/"
    "perturbation_amplification_g_v4_warmstart_posterior_residual_stratified"
)
DEFAULT_NATIVE_ROOT = Path(
    "outputs/matrix_a_g/balls/"
    "perturbation_amplification_G_v4_warmstart_position_only_native_delta_prior_"
    "posterior_residual_stratified"
)
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/matrix_a_g/balls/"
    "G_v4_warmstart_vs_native_delta_error_amplification"
)
CELLS = {
    "free_collision": "G_v4_warmstart",
    "native_delta": "G_v4_warmstart_position_only_native_delta_prior",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--free-collision-root", type=Path, default=DEFAULT_FREE_ROOT)
    parser.add_argument("--native-delta-root", type=Path, default=DEFAULT_NATIVE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mode", default="position_velocity", choices=["position_velocity"])
    parser.add_argument("--exclude-episode-ids", default="116,194,195")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    return parser.parse_args()


def _parse_episode_ids(value: str) -> set[int]:
    return {
        int(piece.strip())
        for piece in str(value).split(",")
        if piece.strip()
    }


def _model_roots(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "free_collision": args.free_collision_root.resolve(),
        "native_delta": args.native_delta_root.resolve(),
    }


def _validate_run_metadata(
    roots: dict[str, Path],
    mode: str,
) -> tuple[list[int], int, dict[str, Path]]:
    metadata = {
        model: read_json(root / "perturbation_amplification_run_metadata.json")
        for model, root in roots.items()
    }
    anchors = [int(value) for value in metadata["free_collision"]["anchors"]]
    comparison_steps = int(metadata["free_collision"]["comparison_steps"])
    for model in MODEL_ORDER:
        current = metadata[model]
        if list(current["cells"]) != [CELLS[model]]:
            raise ValueError(f"Unexpected cell metadata for {model}: {current['cells']}")
        if [int(value) for value in current["anchors"]] != anchors:
            raise ValueError("Stratified anchor grids differ")
        if int(current["comparison_steps"]) != comparison_steps:
            raise ValueError("Stratified comparison windows differ")
        if current["perturbation_source"] != "posterior_residual":
            raise ValueError("Expected posterior-residual evaluations")
        if mode not in current["modes"]:
            raise ValueError(f"Mode {mode!r} is missing for {model}")
    residual_paths = {
        model: Path(str(metadata[model]["inputs_dir"])).resolve()
        / f"{CELLS[model]}_residuals.npz"
        for model in MODEL_ORDER
    }
    return anchors, comparison_steps, residual_paths


def _raw_episode_ids(root: Path) -> np.ndarray:
    rows = read_csv(root / "perturbation_amplification_metrics_raw.csv")
    return np.asarray(
        sorted({int(row["episode_index"]) for row in rows}),
        dtype=np.int64,
    )


def _assert_exact_oracle(root: Path, episode_ids: np.ndarray) -> None:
    selected = set(np.asarray(episode_ids, dtype=np.int64).tolist())
    rows = read_csv(root / "perturbation_amplification_metrics_raw.csv")
    oracle_rows = [
        row
        for row in rows
        if row["mode"] == "oracle_replay"
        and int(row["episode_index"]) in selected
    ]
    if not oracle_rows:
        raise ValueError(f"No oracle rows found in {root}")
    fields = (
        "sim_position_mse",
        "sim_velocity_mse",
        "sim_frame_mse",
        "sim_overlap_mismatch_rate",
    )
    failures = [
        (int(row["episode_index"]), int(row["anchor"]), field, row[field])
        for row in oracle_rows
        for field in fields
        if float(row[field]) != 0.0
    ]
    if failures:
        raise RuntimeError(f"Nonzero oracle replay errors: {failures[:5]}")


def _load_model_curves(
    *,
    model: str,
    root: Path,
    residual_path: Path,
    episode_ids: np.ndarray,
    anchors: list[int],
    comparison_steps: int,
    mode: str,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, np.ndarray]]]:
    cell = CELLS[model]
    residuals = load_npz(
        residual_path,
        keys=(
            "episode_indices",
            "pred_q_px_xy",
            "posterior_q_px_xy",
            "pred_v_px_xy",
            "posterior_v_px_xy",
            "gt_q_px_xy",
            "pred_frames_hwc_uint8",
            "gt_frames_hwc_uint8",
        ),
    )
    residual_episode_ids = residuals["episode_indices"]
    aligned = {
        key: align_episode_axis(values, residual_episode_ids, episode_ids)
        for key, values in residuals.items()
        if key != "episode_indices"
    }
    curves: dict[int, dict[str, np.ndarray]] = {}
    residual_magnitudes: dict[int, dict[str, np.ndarray]] = {}
    for anchor in anchors:
        window = slice(anchor, anchor + comparison_steps)
        learned_positions = aligned["pred_q_px_xy"][:, window]
        gt_positions = aligned["gt_q_px_xy"][:, window]
        learned_frames = aligned["pred_frames_hwc_uint8"][:, window]
        gt_frames = aligned["gt_frames_hwc_uint8"][:, window]
        mode_dir = (
            root
            / f"model={cell}"
            / "source=posterior_residual"
            / f"anchor_{anchor:03d}"
            / mode
        )
        states = load_npz(
            mode_dir / "simulated_states.npz",
            keys=("episode_indices", "positions"),
        )
        simulator_positions = align_episode_axis(
            states["positions"], states["episode_indices"], episode_ids
        )
        frames = load_npz(
            mode_dir / "simulated_frames.npz",
            keys=("episode_indices", "frames"),
        )
        simulator_frames = align_episode_axis(
            frames["frames"], frames["episode_indices"], episode_ids
        )
        expected_position_shape = gt_positions.shape
        expected_frame_shape = gt_frames.shape
        if simulator_positions.shape != expected_position_shape:
            raise ValueError(
                f"{model} anchor {anchor} simulator positions "
                f"{simulator_positions.shape} != {expected_position_shape}"
            )
        if simulator_frames.shape != expected_frame_shape:
            raise ValueError(
                f"{model} anchor {anchor} simulator frames "
                f"{simulator_frames.shape} != {expected_frame_shape}"
            )
        curves[anchor] = {
            "learned_position": position_error_curves(
                learned_positions, gt_positions
            ),
            "simulator_position": position_error_curves(
                simulator_positions, gt_positions
            ),
            "learned_frame": frame_error_curves(learned_frames, gt_frames),
            "simulator_frame": frame_error_curves(simulator_frames, gt_frames),
            "direct_position": position_error_curves(
                learned_positions, simulator_positions
            ),
            "direct_frame": frame_error_curves(
                learned_frames, simulator_frames
            ),
        }
        delta_q = (
            aligned["pred_q_px_xy"][:, anchor]
            - aligned["posterior_q_px_xy"][:, anchor]
        )
        delta_v = (
            aligned["pred_v_px_xy"][:, anchor]
            - aligned["posterior_v_px_xy"][:, anchor]
        )
        residual_magnitudes[anchor] = {
            "position_squared": np.mean(np.sum(delta_q**2, axis=-1), axis=-1),
            "velocity_squared": np.mean(np.sum(delta_v**2, axis=-1), axis=-1),
        }
    return curves, residual_magnitudes


def _ratio_interval(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float, float, np.ndarray]:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    weights = bootstrap_weights(numerator.size, samples=samples, seed=seed)
    draws = (weights @ numerator) / np.maximum(weights @ denominator, 1.0e-12)
    lower, upper = interval(draws)
    return (
        float(numerator.mean() / max(denominator.mean(), 1.0e-12)),
        lower,
        upper,
        draws,
    )


def _direct_rmse(error_curves: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(error_curves, dtype=np.float64))))


def _build_statistics(
    *,
    model_curves: dict[str, dict[int, dict[str, np.ndarray]]],
    residual_magnitudes: dict[str, dict[int, dict[str, np.ndarray]]],
    masks: dict[int, dict[str, np.ndarray]],
    anchors: list[int],
    mode: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    metric_rows: list[dict[str, object]] = []
    correlation_rows: list[dict[str, object]] = []
    contrast_rows: list[dict[str, object]] = []
    residual_rows: list[dict[str, object]] = []
    for anchor in anchors:
        for subset in STATE_SUBSETS:
            mask = masks[anchor][subset]
            if not mask.any():
                continue
            model_scores: dict[str, dict[str, np.ndarray]] = {}
            avoidable_draws: dict[str, dict[str, np.ndarray]] = {}
            for model in MODEL_ORDER:
                curves = model_curves[model][anchor]
                scores = {
                    key: values[mask].mean(axis=1)
                    for key, values in curves.items()
                }
                model_scores[model] = scores
                row: dict[str, object] = {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "mode": mode,
                    "state_subset": subset,
                    "anchor": anchor,
                    "num_episodes": int(mask.sum()),
                }
                for metric in (
                    "learned_position",
                    "simulator_position",
                    "learned_frame",
                    "simulator_frame",
                ):
                    stats = bootstrap_scalar_mean(
                        scores[metric],
                        samples=bootstrap_samples,
                        seed=seed_for(
                            bootstrap_seed, model, anchor, subset, metric
                        ),
                    )
                    for name, value in stats.items():
                        row[f"{metric}_{name}"] = value
                avoidable_draws[model] = {}
                for metric in ("position", "frame"):
                    ratio, lower, upper, draws = _ratio_interval(
                        scores[f"learned_{metric}"],
                        scores[f"simulator_{metric}"],
                        samples=bootstrap_samples,
                        seed=seed_for(
                            bootstrap_seed,
                            model,
                            anchor,
                            subset,
                            "avoidable",
                            metric,
                        ),
                    )
                    row[f"avoidable_{metric}_error_ratio"] = ratio
                    row[f"avoidable_{metric}_error_ratio_ci95_lower"] = lower
                    row[f"avoidable_{metric}_error_ratio_ci95_upper"] = upper
                    avoidable_draws[model][metric] = draws
                row["direct_position_rmse_px"] = _direct_rmse(
                    curves["direct_position"][mask]
                )
                row["direct_frame_rmse_normalized"] = _direct_rmse(
                    curves["direct_frame"][mask]
                )
                metric_rows.append(row)

                for metric in ("position", "frame"):
                    correlations = error_curve_correlations(
                        curves[f"learned_{metric}"][mask],
                        curves[f"simulator_{metric}"][mask],
                    )
                    correlation_rows.append(
                        {
                            "model": model,
                            "model_label": MODEL_LABELS[model],
                            "mode": mode,
                            "state_subset": subset,
                            "anchor": anchor,
                            "metric": metric,
                            **correlations,
                            "direct_learned_simulator_rmse": row[
                                f"direct_{metric}_rmse_"
                                + ("px" if metric == "position" else "normalized")
                            ],
                        }
                    )

            for metric in (
                "learned_position",
                "simulator_position",
                "learned_frame",
                "simulator_frame",
            ):
                contrast_rows.append(
                    {
                        "mode": mode,
                        "state_subset": subset,
                        "anchor": anchor,
                        "metric": metric,
                        "num_episodes": int(mask.sum()),
                        **paired_scalar_contrast(
                            model_scores["free_collision"][metric],
                            model_scores["native_delta"][metric],
                            samples=bootstrap_samples,
                            seed=seed_for(
                                bootstrap_seed, anchor, subset, metric, "contrast"
                            ),
                        ),
                    }
                )
            for metric in ("position", "frame"):
                reference = avoidable_draws["free_collision"][metric]
                candidate = avoidable_draws["native_delta"][metric]
                ratio_draws = candidate / np.maximum(reference, 1.0e-12)
                lower, upper = interval(ratio_draws)
                reference_ratio = next(
                    float(row[f"avoidable_{metric}_error_ratio"])
                    for row in metric_rows
                    if row["model"] == "free_collision"
                    and row["anchor"] == anchor
                    and row["state_subset"] == subset
                )
                candidate_ratio = next(
                    float(row[f"avoidable_{metric}_error_ratio"])
                    for row in metric_rows
                    if row["model"] == "native_delta"
                    and row["anchor"] == anchor
                    and row["state_subset"] == subset
                )
                ratio = candidate_ratio / max(reference_ratio, 1.0e-12)
                contrast_rows.append(
                    {
                        "mode": mode,
                        "state_subset": subset,
                        "anchor": anchor,
                        "metric": f"avoidable_{metric}_error_ratio",
                        "num_episodes": int(mask.sum()),
                        "reference_mean": reference_ratio,
                        "candidate_mean": candidate_ratio,
                        "difference": candidate_ratio - reference_ratio,
                        "difference_ci95_lower": math.nan,
                        "difference_ci95_upper": math.nan,
                        "ratio": ratio,
                        "ratio_ci95_lower": lower,
                        "ratio_ci95_upper": upper,
                        "log2_ratio": float(np.log2(max(ratio, 1.0e-12))),
                        "log2_ratio_ci95_lower": float(
                            np.log2(max(lower, 1.0e-12))
                        ),
                        "log2_ratio_ci95_upper": float(
                            np.log2(max(upper, 1.0e-12))
                        ),
                    }
                )

        for model in MODEL_ORDER:
            for metric, key in (
                ("position", "position_squared"),
                ("velocity", "velocity_squared"),
            ):
                squared = residual_magnitudes[model][anchor][key]
                weights = bootstrap_weights(
                    squared.size,
                    samples=bootstrap_samples,
                    seed=seed_for(
                        bootstrap_seed, model, anchor, "residual", metric
                    ),
                )
                draws = np.sqrt(np.maximum(weights @ squared, 0.0))
                lower, upper = interval(draws)
                residual_rows.append(
                    {
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "anchor": anchor,
                        "residual": metric,
                        "rmse": float(np.sqrt(np.mean(squared))),
                        "ci95_lower": lower,
                        "ci95_upper": upper,
                        "num_episodes": int(squared.size),
                    }
                )
    return metric_rows, correlation_rows, contrast_rows, residual_rows


def _metric_lookup(
    rows: list[dict[str, object]],
) -> dict[tuple[str, str, int], dict[str, object]]:
    return {
        (str(row["model"]), str(row["state_subset"]), int(row["anchor"])): row
        for row in rows
    }


def _plot_stratified_response(
    path: Path,
    rows: list[dict[str, object]],
    anchors: list[int],
    mode: str,
) -> None:
    lookup = _metric_lookup(rows)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for column, subset in enumerate(STATE_SUBSETS):
        for row_index, metric in enumerate(("position", "frame")):
            axis = axes[row_index, column]
            for model in MODEL_ORDER:
                for source, linestyle in (("learned", "-"), ("simulator", "--")):
                    values = np.asarray(
                        [
                            lookup[(model, subset, anchor)][
                                f"{source}_{metric}_mean"
                            ]
                            for anchor in anchors
                        ],
                        dtype=np.float64,
                    )
                    lower = np.asarray(
                        [
                            lookup[(model, subset, anchor)][
                                f"{source}_{metric}_ci95_lower"
                            ]
                            for anchor in anchors
                        ],
                        dtype=np.float64,
                    )
                    upper = np.asarray(
                        [
                            lookup[(model, subset, anchor)][
                                f"{source}_{metric}_ci95_upper"
                            ]
                            for anchor in anchors
                        ],
                        dtype=np.float64,
                    )
                    label = (
                        f"{MODEL_LABELS[model]}, {source}"
                        if row_index == 0 and column == 0
                        else None
                    )
                    axis.plot(
                        anchors,
                        values,
                        color=MODEL_COLORS[model],
                        linestyle=linestyle,
                        marker="o",
                        linewidth=2,
                        label=label,
                    )
                    axis.fill_between(
                        anchors,
                        lower,
                        upper,
                        color=MODEL_COLORS[model],
                        alpha=0.1,
                    )
            axis.set_yscale("log")
            axis.grid(alpha=0.25)
            axis.set_xticks(anchors)
            axis.set_xlabel("Anchor frame")
            if row_index == 0:
                axis.set_title(STATE_SUBSET_LABELS[subset])
            axis.set_ylabel(
                "Position MSE (px²)" if metric == "position" else "Frame MSE"
            )
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle(
        "Position-velocity posterior-residual amplification",
        fontsize=15,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_log_ratio_heatmaps(
    path: Path,
    contrasts: list[dict[str, object]],
    anchors: list[int],
) -> None:
    lookup = {
        (str(row["state_subset"]), int(row["anchor"]), str(row["metric"])): float(
            row["log2_ratio"]
        )
        for row in contrasts
    }
    metric_groups = {
        "position": (
            "learned_position",
            "simulator_position",
            "avoidable_position_error_ratio",
        ),
        "frame": (
            "learned_frame",
            "simulator_frame",
            "avoidable_frame_error_ratio",
        ),
    }
    matrices = []
    for metric_names in metric_groups.values():
        for subset in STATE_SUBSETS:
            matrices.append(
                np.asarray(
                    [
                        [lookup[(subset, anchor, metric)] for anchor in anchors]
                        for metric in metric_names
                    ]
                )
            )
    finite = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrices])
    limit = max(0.25, float(np.nanpercentile(np.abs(finite), 98)))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    image = None
    for row_index, (metric_kind, metric_names) in enumerate(metric_groups.items()):
        for column, subset in enumerate(STATE_SUBSETS):
            matrix = np.asarray(
                [
                    [lookup[(subset, anchor, metric)] for anchor in anchors]
                    for metric in metric_names
                ]
            )
            axis = axes[row_index, column]
            image = axis.imshow(
                matrix,
                aspect="auto",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            axis.set_xticks(np.arange(len(anchors)))
            axis.set_xticklabels(anchors)
            axis.set_yticks(np.arange(3))
            axis.set_yticklabels(("Learned", "Simulator", "Avoidable ratio"))
            axis.set_xlabel("Anchor frame")
            if row_index == 0:
                axis.set_title(STATE_SUBSET_LABELS[subset])
            axis.set_ylabel(metric_kind.capitalize())
            for y in range(matrix.shape[0]):
                for x in range(matrix.shape[1]):
                    axis.text(
                        x,
                        y,
                        f"{matrix[y, x]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
    if image is not None:
        fig.colorbar(
            image,
            ax=axes,
            label="log₂(native-delta / free-collision)",
            shrink=0.85,
        )
    fig.suptitle("Checkpoint contrast under position-velocity injection", fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_correlations(
    output_dir: Path,
    rows: list[dict[str, object]],
    anchors: list[int],
) -> list[Path]:
    paths = []
    correlation_fields = (
        ("episode_score_correlation", "Episode score"),
        ("mean_within_episode_temporal_correlation", "Within episode"),
        ("population_mean_curve_correlation", "Population mean"),
    )
    for subset in STATE_SUBSETS:
        lookup = {
            (str(row["model"]), str(row["metric"]), int(row["anchor"])): row
            for row in rows
            if row["state_subset"] == subset
        }
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
        for row_index, metric in enumerate(("position", "frame")):
            for column, (field, label) in enumerate(correlation_fields):
                axis = axes[row_index, column]
                for model in MODEL_ORDER:
                    values = [
                        float(lookup[(model, metric, anchor)][field])
                        for anchor in anchors
                    ]
                    axis.plot(
                        anchors,
                        values,
                        color=MODEL_COLORS[model],
                        marker="o",
                        linewidth=2,
                        label=MODEL_LABELS[model] if row_index == 0 and column == 0 else None,
                    )
                axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
                axis.set_ylim(-1.05, 1.05)
                axis.set_xticks(anchors)
                axis.grid(alpha=0.25)
                axis.set_xlabel("Anchor frame")
                if row_index == 0:
                    axis.set_title(label)
                axis.set_ylabel(f"{metric.capitalize()} correlation")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(
            "Learned-simulator error correlations: "
            + STATE_SUBSET_LABELS[subset],
            fontsize=15,
        )
        path = output_dir / f"stratified_correlation_comparison_{subset}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
        if subset == "all":
            alias = output_dir / "stratified_correlation_comparison.png"
            alias.write_bytes(path.read_bytes())
            paths.append(alias)
    return paths


def _plot_residual_magnitudes(
    path: Path,
    rows: list[dict[str, object]],
    anchors: list[int],
) -> None:
    lookup = {
        (str(row["model"]), str(row["residual"]), int(row["anchor"])): row
        for row in rows
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for axis, (residual, ylabel) in zip(
        axes,
        (
            ("position", "Residual position RMSE (px)"),
            ("velocity", "Residual velocity RMSE (px/frame)"),
        ),
    ):
        for model in MODEL_ORDER:
            values = np.asarray(
                [lookup[(model, residual, anchor)]["rmse"] for anchor in anchors],
                dtype=np.float64,
            )
            lower = np.asarray(
                [lookup[(model, residual, anchor)]["ci95_lower"] for anchor in anchors]
            )
            upper = np.asarray(
                [lookup[(model, residual, anchor)]["ci95_upper"] for anchor in anchors]
            )
            axis.plot(
                anchors,
                values,
                color=MODEL_COLORS[model],
                marker="o",
                linewidth=2,
                label=MODEL_LABELS[model],
            )
            axis.fill_between(
                anchors,
                lower,
                upper,
                color=MODEL_COLORS[model],
                alpha=0.12,
            )
        axis.set_xticks(anchors)
        axis.set_xlabel("Anchor frame")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Prior-posterior residual magnitude", fontsize=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_summary(
    path: Path,
    *,
    episode_ids: np.ndarray,
    excluded: set[int],
    anchors: list[int],
    mode: str,
    metrics_path: Path,
    contrasts_path: Path,
) -> None:
    lines = [
        "# Paired Stratified Error-Amplification Comparison",
        "",
        f"- Perturbation mode: `{mode}`",
        f"- Paired episodes: `{len(episode_ids)}`",
        "- Excluded episode IDs: `" + ", ".join(map(str, sorted(excluded))) + "`",
        "- Anchors: `" + ", ".join(map(str, anchors)) + "`",
        "- Comparison states per anchor: `70`",
        "- State subsets: `all`, `free_flight`, `collision_conditioned`",
        "",
        "The free-collision and native-delta metrics are recomputed on identical "
        "episode and GT-event masks. Positive checkpoint log ratios mean that "
        "native-delta has the larger value.",
        "",
        f"Detailed paired metrics: `{metrics_path.name}`",
        f"Paired contrasts: `{contrasts_path.name}`",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    roots = _model_roots(args)
    output_root = args.output_root.resolve()
    output_dir = output_root / "stratified"
    output_dir.mkdir(parents=True, exist_ok=True)
    excluded = _parse_episode_ids(args.exclude_episode_ids)
    anchors, comparison_steps, residual_paths = _validate_run_metadata(
        roots, args.mode
    )
    if comparison_steps != 70:
        raise ValueError(f"Expected 70 comparison states, got {comparison_steps}")

    residual_ids = []
    for model in MODEL_ORDER:
        residual = load_npz(
            residual_paths[model],
            keys=("episode_indices",),
        )
        residual_ids.append(residual["episode_indices"])
    episode_ids = paired_episode_ids(
        [
            _raw_episode_ids(roots["free_collision"]),
            _raw_episode_ids(roots["native_delta"]),
            *residual_ids,
        ],
        excluded=excluded,
    )
    for root in roots.values():
        _assert_exact_oracle(root, episode_ids)

    strata = {
        model: read_csv(root / "anchor_state_strata.csv")
        for model, root in roots.items()
    }
    validate_matching_strata(
        strata["free_collision"],
        strata["native_delta"],
        episode_ids,
        reference_cell=CELLS["free_collision"],
        candidate_cell=CELLS["native_delta"],
        anchors=anchors,
    )
    masks = {
        anchor: state_subset_masks(
            strata["native_delta"],
            episode_ids,
            cell=CELLS["native_delta"],
            anchor=anchor,
        )
        for anchor in anchors
    }
    model_curves = {}
    residual_magnitudes = {}
    for model in MODEL_ORDER:
        model_curves[model], residual_magnitudes[model] = _load_model_curves(
            model=model,
            root=roots[model],
            residual_path=residual_paths[model],
            episode_ids=episode_ids,
            anchors=anchors,
            comparison_steps=comparison_steps,
            mode=args.mode,
        )

    metrics, correlations, contrasts, residuals = _build_statistics(
        model_curves=model_curves,
        residual_magnitudes=residual_magnitudes,
        masks=masks,
        anchors=anchors,
        mode=args.mode,
        bootstrap_samples=int(args.bootstrap_samples),
        bootstrap_seed=int(args.bootstrap_seed),
    )
    metrics_path = output_dir / "paired_metrics.csv"
    correlations_path = output_dir / "paired_correlations.csv"
    contrasts_path = output_dir / "paired_bootstrap_contrasts.csv"
    residuals_path = output_dir / "paired_residual_magnitudes.csv"
    write_csv(metrics_path, metrics)
    write_csv(correlations_path, correlations)
    write_csv(contrasts_path, contrasts)
    write_csv(residuals_path, residuals)

    manifest_path = output_root / "paired_episode_manifest.json"
    write_json(
        manifest_path,
        {
            "comparison": "G_v4_warmstart_vs_position_only_native_delta_prior",
            "primary_episode_policy": "intersection_minus_union_of_known_exclusions",
            "paired_episode_ids": episode_ids.tolist(),
            "num_paired_episodes": int(episode_ids.size),
            "excluded_episode_ids": sorted(excluded),
            "mode": args.mode,
            "anchors": anchors,
            "comparison_steps": comparison_steps,
            "models": {
                model: {
                    "cell": CELLS[model],
                    "root": str(roots[model]),
                    "residual_input": str(residual_paths[model]),
                }
                for model in MODEL_ORDER
            },
        },
    )
    _plot_stratified_response(
        output_dir / "stratified_response_position_velocity.png",
        metrics,
        anchors,
        args.mode,
    )
    _plot_log_ratio_heatmaps(
        output_dir / "stratified_checkpoint_log_ratio_heatmaps.png",
        contrasts,
        anchors,
    )
    _plot_correlations(output_dir, correlations, anchors)
    _plot_residual_magnitudes(
        output_dir / "posterior_residual_magnitude_by_anchor.png",
        residuals,
        anchors,
    )
    _write_summary(
        output_dir / "stratified_comparison_summary.md",
        episode_ids=episode_ids,
        excluded=excluded,
        anchors=anchors,
        mode=args.mode,
        metrics_path=metrics_path,
        contrasts_path=contrasts_path,
    )
    print(f"Wrote paired stratified comparison to {output_dir}")


if __name__ == "__main__":
    main()
