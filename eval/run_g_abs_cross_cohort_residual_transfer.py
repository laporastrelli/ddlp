#!/usr/bin/env python3
"""Evaluate cross-cohort first-step posterior-residual transfer for G-abs-pos."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.balls_interaction_simulator import (  # noqa: E402
    BallsInteractionSimulator,
    DEFAULT_GSWM_ROOT,
)
from eval.metrics.residual_scaling import bootstrap_mean_interval  # noqa: E402
from eval.metrics.cross_cohort_transfer import (  # noqa: E402
    local_frame_transfer,
    paired_donor_rows,
    stable_seed,
)


CELL = "G_v4_warmstart_position_only_native_delta_prior"
COHORTS = (
    "easy_structured",
    "structured_parallel_staggered",
    "structured_crossing_collision_free",
    "generated_not_delayed_le10",
    "controlled_medium_speed3_tilted",
    "controlled_parallel_staggered_50_70",
    "controlled_crossing_50_70",
    "generated_delayed_11_20",
)
COHORT_LABELS = {
    "easy_structured": "Synchronized parallel\nno collisions",
    "structured_parallel_staggered": "Staggered parallel\nno collisions",
    "structured_crossing_collision_free": "Crossing paths\nno collisions",
    "generated_not_delayed_le10": "Generated collision\nframes 1-10",
    "controlled_medium_speed3_tilted": (
        "Synchronized near-parallel\ncollision 50-70"
    ),
    "controlled_parallel_staggered_50_70": (
        "Staggered near-parallel\ncollision 50-70"
    ),
    "controlled_crossing_50_70": "Crossing paths\ncollision 50-70",
    "generated_delayed_11_20": "Generated collision\nframes 11-20",
}
MODE_LABELS = {
    "position_only": "Position-only",
    "momentum_only": "Velocity-only",
    "position_velocity": "Joint position-velocity",
}
MODE_OUTPUT_TOKENS = {
    "position_only": "position_only",
    "momentum_only": "velocity_only",
    "position_velocity": "joint_position_velocity",
}
MODES = tuple(MODE_LABELS)


def parse_args() -> argparse.Namespace:
    default_root = Path(
        "outputs/matrix_a_g/balls/"
        "G_v4_warmstart_position_only_native_delta_prior_"
        "first_step_residual_scaling_variable_difficulty"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--oob-manifest",
        type=Path,
        default=Path(
            "outputs/matrix_a_g/balls/rollout_eval_variable_difficulty/"
            "common_h100_augmented/paired_union_oob_filter_manifest.json"
        ),
    )
    parser.add_argument("--cohorts", nargs="+", default=list(COHORTS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--anchor", type=int, default=10)
    parser.add_argument("--local-frame-index", type=int, default=9)
    parser.add_argument("--comparison-steps", type=int, default=90)
    parser.add_argument("--pairing-seed", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=300)
    parser.add_argument(
        "--state-subset",
        choices=("all", "free_flight"),
        default="all",
        help=(
            "Anchor-state population. free_flight requires both donor and "
            "recipient incoming transitions to be event-free."
        ),
    )
    parser.add_argument(
        "--extra-exclude",
        action="append",
        default=[],
        metavar="COHORT=ID[,ID...]",
        help="Optional cohort-local exclusions in addition to the OOB manifest.",
    )
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--gswm-root", type=Path, default=DEFAULT_GSWM_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        return json.load(handle)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _parse_extra_exclusions(values: list[str]) -> dict[str, set[int]]:
    result: dict[str, set[int]] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected COHORT=ID[,ID...], got {value!r}")
        cohort, raw_ids = value.split("=", 1)
        if cohort not in COHORTS:
            raise ValueError(f"Unknown cohort in --extra-exclude: {cohort}")
        ids = {int(piece) for piece in raw_ids.split(",") if piece.strip()}
        result.setdefault(cohort, set()).update(ids)
    return result


def _state_subset_ids(
    experiment_root: Path,
    cohort: str,
    *,
    anchor: int,
    subset: str,
) -> set[int] | None:
    if subset == "all":
        return None
    path = experiment_root / cohort / "simulator" / "anchor_state_strata.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        rows = csv.DictReader(handle)
        return {
            int(row["episode_index"])
            for row in rows
            if row["cell"] == CELL
            and int(row["anchor"]) == int(anchor)
            and row["state_stratum"] == subset
        }


def _selected_rows(
    episode_ids: np.ndarray,
    *,
    excluded: set[int],
    subset_ids: set[int] | None,
    max_episodes: int | None,
) -> np.ndarray:
    rows = [
        index
        for index, episode_id in enumerate(episode_ids)
        if int(episode_id) not in excluded
        and (subset_ids is None or int(episode_id) in subset_ids)
    ]
    if max_episodes is not None:
        rows = rows[: int(max_episodes)]
    if not rows:
        raise ValueError("Episode selection is empty")
    return np.asarray(rows, dtype=np.int64)


def _load_donor(
    path: Path,
    *,
    anchor: int,
    local_frame_index: int,
    excluded: set[int],
    subset_ids: set[int] | None,
    max_episodes: int | None,
) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as bundle:
        episode_ids = bundle["episode_indices"].astype(np.int64)
        rows = _selected_rows(
            episode_ids,
            excluded=excluded,
            subset_ids=subset_ids,
            max_episodes=max_episodes,
        )
        return {
            "episode_ids": episode_ids[rows],
            "delta_q": bundle["delta_q_prior_minus_posterior_px_xy"][
                rows, anchor
            ].astype(np.float64),
            "delta_v": bundle["delta_v_prior_minus_posterior_px_xy"][
                rows, anchor
            ].astype(np.float64),
            "basis_velocity": bundle["posterior_v_px_xy"][
                rows, local_frame_index
            ].astype(np.float64),
            "fallback_velocity": bundle["gt_v_px_xy"][
                rows, local_frame_index
            ].astype(np.float64),
        }


def _load_recipient(
    path: Path,
    *,
    anchor: int,
    local_frame_index: int,
    comparison_steps: int,
    excluded: set[int],
    subset_ids: set[int] | None,
    max_episodes: int | None,
) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    sl = slice(anchor, anchor + comparison_steps)
    with np.load(path) as bundle:
        horizon = int(bundle["gt_q_px_xy"].shape[1])
        if sl.stop > horizon:
            raise ValueError(
                f"anchor={anchor} plus comparison_steps={comparison_steps} "
                f"exceeds horizon={horizon}"
            )
        episode_ids = bundle["episode_indices"].astype(np.int64)
        rows = _selected_rows(
            episode_ids,
            excluded=excluded,
            subset_ids=subset_ids,
            max_episodes=max_episodes,
        )
        keys = (
            "gt_q_px_xy",
            "gt_v_px_xy",
            "gt_sizes",
            "gt_masses",
            "gt_colors",
            "gt_shapes",
            "gt_layers",
            "gt_present",
            "gt_frames_hwc_uint8",
            "pred_q_px_xy",
            "pred_frames_hwc_uint8",
        )
        result = {
            key: bundle[key][rows, sl].copy()
            for key in keys
        }
        result.update(
            {
                "episode_ids": episode_ids[rows],
                "basis_velocity": bundle["posterior_v_px_xy"][
                    rows, local_frame_index
                ].astype(np.float64),
                "fallback_velocity": bundle["gt_v_px_xy"][
                    rows, local_frame_index
                ].astype(np.float64),
            }
        )
        return result


def _position_mse_curve(values: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.mean(np.sum((values - target) ** 2, axis=-1), axis=-1)


def _frame_mse_curve(values: np.ndarray, target: np.ndarray) -> np.ndarray:
    difference = (
        values.astype(np.float32) - target.astype(np.float32)
    ) / 255.0
    return np.mean(difference * difference, axis=(1, 2, 3), dtype=np.float64)


def _learned_curves(recipient: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "position": np.stack(
            [
                _position_mse_curve(predicted, target)
                for predicted, target in zip(
                    recipient["pred_q_px_xy"],
                    recipient["gt_q_px_xy"],
                )
            ]
        ),
        "frame": np.stack(
            [
                _frame_mse_curve(predicted, target)
                for predicted, target in zip(
                    recipient["pred_frames_hwc_uint8"],
                    recipient["gt_frames_hwc_uint8"],
                )
            ]
        ),
    }


def _assert_oracle_replay(
    simulator: BallsInteractionSimulator,
    recipient: dict[str, np.ndarray],
) -> None:
    for episode in range(recipient["episode_ids"].size):
        simulation = simulator.simulate_from_state(
            recipient["gt_q_px_xy"][episode, 0],
            recipient["gt_v_px_xy"][episode, 0],
            recipient["gt_sizes"][episode],
            recipient["gt_masses"][episode],
            recipient["gt_colors"][episode],
            recipient["gt_shapes"][episode],
            num_steps=recipient["gt_q_px_xy"].shape[1],
            layers=recipient["gt_layers"][episode],
            present=recipient["gt_present"][episode],
            render=True,
        )
        if not np.array_equal(simulation["positions"], recipient["gt_q_px_xy"][episode]):
            raise RuntimeError(
                "Oracle position replay failed for recipient episode "
                f"{int(recipient['episode_ids'][episode])}"
            )
        if not np.array_equal(simulation["velocities"], recipient["gt_v_px_xy"][episode]):
            raise RuntimeError(
                "Oracle velocity replay failed for recipient episode "
                f"{int(recipient['episode_ids'][episode])}"
            )
        if not np.array_equal(simulation["frames"], recipient["gt_frames_hwc_uint8"][episode]):
            raise RuntimeError(
                "Oracle frame replay failed for recipient episode "
                f"{int(recipient['episode_ids'][episode])}"
            )


def _simulate_transfer(
    *,
    simulator: BallsInteractionSimulator,
    recipient: dict[str, np.ndarray],
    donor: dict[str, np.ndarray],
    donor_rows: np.ndarray,
    mode: str,
    diagonal: bool,
) -> dict[str, np.ndarray]:
    position_curves = []
    frame_curves = []
    for recipient_row, donor_row in enumerate(donor_rows):
        donor_row = int(donor_row)
        if diagonal:
            delta_q = donor["delta_q"][donor_row]
            delta_v = donor["delta_v"][donor_row]
        else:
            delta_q = local_frame_transfer(
                donor["delta_q"][donor_row],
                donor["basis_velocity"][donor_row],
                recipient["basis_velocity"][recipient_row],
                donor_fallback=donor["fallback_velocity"][donor_row],
                recipient_fallback=recipient["fallback_velocity"][recipient_row],
            )
            delta_v = local_frame_transfer(
                donor["delta_v"][donor_row],
                donor["basis_velocity"][donor_row],
                recipient["basis_velocity"][recipient_row],
                donor_fallback=donor["fallback_velocity"][donor_row],
                recipient_fallback=recipient["fallback_velocity"][recipient_row],
            )
        q0 = recipient["gt_q_px_xy"][recipient_row, 0].astype(np.float64)
        v0 = recipient["gt_v_px_xy"][recipient_row, 0].astype(np.float64)
        if mode in {"position_only", "position_velocity"}:
            q0 = q0 + delta_q
        if mode in {"momentum_only", "position_velocity"}:
            v0 = v0 + delta_v
        simulation = simulator.simulate_from_state(
            q0,
            v0,
            recipient["gt_sizes"][recipient_row],
            recipient["gt_masses"][recipient_row],
            recipient["gt_colors"][recipient_row],
            recipient["gt_shapes"][recipient_row],
            num_steps=recipient["gt_q_px_xy"].shape[1],
            layers=recipient["gt_layers"][recipient_row],
            present=recipient["gt_present"][recipient_row],
            render=True,
        )
        position_curves.append(
            _position_mse_curve(
                simulation["positions"],
                recipient["gt_q_px_xy"][recipient_row],
            )
        )
        frame_curves.append(
            _frame_mse_curve(
                simulation["frames"],
                recipient["gt_frames_hwc_uint8"][recipient_row],
            )
        )
    return {
        "position": np.stack(position_curves),
        "frame": np.stack(frame_curves),
    }


def _curve_rows(
    *,
    mode: str,
    recipient: str,
    donor: str,
    source: str,
    curves: dict[str, np.ndarray],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> list[dict[str, object]]:
    rows = []
    for metric, values in curves.items():
        mean, lower, upper = bootstrap_mean_interval(
            values,
            samples=bootstrap_samples,
            seed=stable_seed(
                bootstrap_seed,
                mode,
                recipient,
                donor,
                source,
                metric,
            ),
        )
        for timestep in range(mean.size):
            rows.append(
                {
                    "mode": mode,
                    "recipient_cohort": recipient,
                    "donor_cohort": donor,
                    "source": source,
                    "metric": metric,
                    "relative_timestep": timestep,
                    "num_episodes": int(values.shape[0]),
                    "mean": float(mean[timestep]),
                    "ci95_lower": float(lower[timestep]),
                    "ci95_upper": float(upper[timestep]),
                }
            )
    return rows


def _curve_lookup(
    rows: list[dict[str, object]],
    *,
    mode: str,
    recipient: str,
    donor: str,
    source: str,
    metric: str,
) -> np.ndarray:
    selected = sorted(
        (
            int(row["relative_timestep"]),
            float(row["mean"]),
        )
        for row in rows
        if row["mode"] == mode
        and row["recipient_cohort"] == recipient
        and row["donor_cohort"] == donor
        and row["source"] == source
        and row["metric"] == metric
    )
    if not selected:
        raise ValueError(
            f"Missing curve mode={mode}, recipient={recipient}, donor={donor}, "
            f"source={source}, metric={metric}"
        )
    return np.asarray([value for _, value in selected], dtype=np.float64)


def _draw_metric_grid(
    *,
    figure: plt.Figure,
    axes: np.ndarray,
    rows: list[dict[str, object]],
    mode: str,
    metric: str,
    cohorts: list[str],
    colors: dict[str, object],
    add_titles: bool,
) -> None:
    for axis, recipient in zip(axes.flat, cohorts):
        prior = _curve_lookup(
            rows,
            mode=mode,
            recipient=recipient,
            donor=recipient,
            source="learned_prior",
            metric=metric,
        )
        time = np.arange(prior.size)
        axis.plot(
            time,
            prior,
            color="black",
            linewidth=2.8,
            label="Unattenuated learned prior",
            zorder=20,
        )
        for donor in cohorts:
            simulator = _curve_lookup(
                rows,
                mode=mode,
                recipient=recipient,
                donor=donor,
                source="simulator",
                metric=metric,
            )
            axis.plot(
                time,
                simulator,
                color=colors[donor],
                linestyle="--",
                linewidth=2.5 if donor == recipient else 1.35,
                alpha=1.0 if donor == recipient else 0.82,
                zorder=10 if donor == recipient else 5,
            )
        if add_titles:
            axis.set_title(COHORT_LABELS.get(recipient, recipient), fontsize=10)
        axis.grid(alpha=0.25)
        axis.set_xlabel("Relative timestep after first forecast")
    axes[0, 0].set_ylabel(
        "Frame MSE" if metric == "frame" else "Position MSE (px$^2$)"
    )
    axes[1, 0].set_ylabel(
        "Frame MSE" if metric == "frame" else "Position MSE (px$^2$)"
    )


def _legend_handles(
    cohorts: list[str],
    colors: dict[str, object],
) -> list[Line2D]:
    handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=2.8,
            label="Unattenuated learned prior",
        )
    ]
    handles.extend(
        Line2D(
            [0],
            [0],
            color=colors[cohort],
            linestyle="--",
            linewidth=2.0,
            label=f"Donor: {COHORT_LABELS[cohort].replace(chr(10), ' ')}",
        )
        for cohort in cohorts
    )
    return handles


def _plot_metric(
    *,
    rows: list[dict[str, object]],
    output_path: Path,
    mode: str,
    metric: str,
    cohorts: list[str],
    colors: dict[str, object],
    subset: str,
) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(20, 9), sharex=True, sharey=True)
    _draw_metric_grid(
        figure=figure,
        axes=axes,
        rows=rows,
        mode=mode,
        metric=metric,
        cohorts=cohorts,
        colors=colors,
        add_titles=True,
    )
    figure.legend(
        handles=_legend_handles(cohorts, colors),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=5,
        fontsize=8.5,
        frameon=False,
    )
    metric_label = "frame-MSE" if metric == "frame" else "position-MSE"
    figure.suptitle(
        f"Cross-cohort posterior-residual transfer: {MODE_LABELS[mode]} "
        f"{metric_label} response ({subset.replace('_', ' ')}, OOB filtered)",
        fontsize=15,
        y=0.995,
    )
    figure.subplots_adjust(
        left=0.055,
        right=0.99,
        bottom=0.08,
        top=0.82,
        wspace=0.08,
        hspace=0.34,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def _plot_combined(
    *,
    rows: list[dict[str, object]],
    output_path: Path,
    mode: str,
    cohorts: list[str],
    colors: dict[str, object],
    subset: str,
) -> None:
    figure, axes = plt.subplots(4, 4, figsize=(20, 16), sharex=True)
    _draw_metric_grid(
        figure=figure,
        axes=axes[:2],
        rows=rows,
        mode=mode,
        metric="frame",
        cohorts=cohorts,
        colors=colors,
        add_titles=True,
    )
    _draw_metric_grid(
        figure=figure,
        axes=axes[2:],
        rows=rows,
        mode=mode,
        metric="position",
        cohorts=cohorts,
        colors=colors,
        add_titles=False,
    )
    figure.text(0.012, 0.70, "Frame response", rotation=90, fontsize=13)
    figure.text(0.012, 0.27, "Position response", rotation=90, fontsize=13)
    figure.legend(
        handles=_legend_handles(cohorts, colors),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.972),
        ncol=5,
        fontsize=8.5,
        frameon=False,
    )
    figure.suptitle(
        f"Cross-cohort posterior-residual transfer: {MODE_LABELS[mode]} "
        f"({subset.replace('_', ' ')}, OOB filtered)",
        fontsize=15,
        y=0.997,
    )
    figure.subplots_adjust(
        left=0.06,
        right=0.99,
        bottom=0.05,
        top=0.88,
        wspace=0.12,
        hspace=0.38,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    experiment_root = args.experiment_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else experiment_root / "donor_recipient_transfer"
    )
    oob_manifest = _read_json(args.oob_manifest.expanduser().resolve())
    oob_by_cohort = {
        cohort: {int(value) for value in values}
        for cohort, values in oob_manifest.get(
            "removed_episode_ids_by_cohort", {}
        ).items()
    }
    extra_by_cohort = _parse_extra_exclusions(args.extra_exclude)
    cohorts = list(args.cohorts)
    unknown = sorted(set(cohorts) - set(COHORTS))
    if unknown:
        raise ValueError(f"Unknown cohorts: {unknown}")
    if len(cohorts) != 8:
        raise ValueError("The 2x4 comparison requires all eight cohorts")
    modes = list(args.modes)
    if not 0 <= int(args.local_frame_index) < int(args.anchor):
        raise ValueError("local-frame-index must precede the perturbation anchor")
    curves_path = output_dir / "donor_recipient_response_curves.csv"
    if curves_path.exists() and not args.overwrite:
        raise FileExistsError(f"{curves_path} exists; use --overwrite")

    residual_paths = {
        cohort: (
            experiment_root
            / cohort
            / "inputs"
            / f"{CELL}_residuals.npz"
        )
        for cohort in cohorts
    }
    subset_ids = {
        cohort: _state_subset_ids(
            experiment_root,
            cohort,
            anchor=int(args.anchor),
            subset=str(args.state_subset),
        )
        for cohort in cohorts
    }
    exclusions = {
        cohort: (
            set(oob_by_cohort.get(cohort, set()))
            | set(extra_by_cohort.get(cohort, set()))
        )
        for cohort in cohorts
    }

    print("Loading donor residual pools", flush=True)
    donors = {
        cohort: _load_donor(
            residual_paths[cohort],
            anchor=int(args.anchor),
            local_frame_index=int(args.local_frame_index),
            excluded=exclusions[cohort],
            subset_ids=subset_ids[cohort],
            max_episodes=args.max_episodes,
        )
        for cohort in cohorts
    }
    simulator = BallsInteractionSimulator(
        shape_dir=args.gswm_root.expanduser().resolve()
        / "scripts"
        / "dataset_balls"
        / "shapes"
    )
    rows: list[dict[str, object]] = []
    for recipient_cohort in cohorts:
        print(f"Loading recipient {recipient_cohort}", flush=True)
        recipient = _load_recipient(
            residual_paths[recipient_cohort],
            anchor=int(args.anchor),
            local_frame_index=int(args.local_frame_index),
            comparison_steps=int(args.comparison_steps),
            excluded=exclusions[recipient_cohort],
            subset_ids=subset_ids[recipient_cohort],
            max_episodes=args.max_episodes,
        )
        print(
            f"Oracle replay gate: recipient={recipient_cohort}, "
            f"episodes={recipient['episode_ids'].size}",
            flush=True,
        )
        _assert_oracle_replay(simulator, recipient)
        learned = _learned_curves(recipient)
        for mode in modes:
            rows.extend(
                _curve_rows(
                    mode=mode,
                    recipient=recipient_cohort,
                    donor=recipient_cohort,
                    source="learned_prior",
                    curves=learned,
                    bootstrap_samples=int(args.bootstrap_samples),
                    bootstrap_seed=int(args.pairing_seed),
                )
            )
            for donor_cohort in cohorts:
                donor = donors[donor_cohort]
                donor_rows = paired_donor_rows(
                    donor["episode_ids"],
                    recipient["episode_ids"],
                    donor_cohort=donor_cohort,
                    recipient_cohort=recipient_cohort,
                    seed=int(args.pairing_seed),
                )
                print(
                    f"Transfer mode={mode}, donor={donor_cohort}, "
                    f"recipient={recipient_cohort}, pairs={donor_rows.size}",
                    flush=True,
                )
                simulated = _simulate_transfer(
                    simulator=simulator,
                    recipient=recipient,
                    donor=donor,
                    donor_rows=donor_rows,
                    mode=mode,
                    diagonal=donor_cohort == recipient_cohort,
                )
                rows.extend(
                    _curve_rows(
                        mode=mode,
                        recipient=recipient_cohort,
                        donor=donor_cohort,
                        source="simulator",
                        curves=simulated,
                        bootstrap_samples=int(args.bootstrap_samples),
                        bootstrap_seed=int(args.pairing_seed),
                    )
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(curves_path, rows)

    palette = plt.cm.tab10(np.linspace(0.0, 0.9, len(cohorts)))
    colors = {cohort: palette[index] for index, cohort in enumerate(cohorts)}
    for mode in modes:
        output_token = MODE_OUTPUT_TOKENS[mode]
        for metric in ("frame", "position"):
            _plot_metric(
                rows=rows,
                output_path=(
                    output_dir
                    / f"donor_recipient_{output_token}_{metric}_response_oob_filtered.png"
                ),
                mode=mode,
                metric=metric,
                cohorts=cohorts,
                colors=colors,
                subset=str(args.state_subset),
            )
        _plot_combined(
            rows=rows,
            output_path=(
                output_dir
                / f"donor_recipient_{output_token}_response_oob_filtered.png"
            ),
            mode=mode,
            cohorts=cohorts,
            colors=colors,
            subset=str(args.state_subset),
        )

    metadata = {
        "cell": CELL,
        "experiment_root": str(experiment_root),
        "output_dir": str(output_dir),
        "oob_manifest": str(args.oob_manifest.expanduser().resolve()),
        "cohorts": cohorts,
        "modes": modes,
        "anchor_array_index": int(args.anchor),
        "local_frame_array_index": int(args.local_frame_index),
        "comparison_steps": int(args.comparison_steps),
        "residual_scale": 1.0,
        "state_subset": str(args.state_subset),
        "excluded_episode_ids_by_cohort": {
            cohort: sorted(exclusions[cohort]) for cohort in cohorts
        },
        "pairing_seed": int(args.pairing_seed),
        "pairing_strategy": (
            "same episode ID on the diagonal; deterministic shuffled donor "
            "episodes without replacement per block off diagonal"
        ),
        "object_correspondence": "fixed GT object order saved in residual bundles",
        "basis": "posterior finite-difference velocity at context index 9",
        "basis_fallback": "GT endpoint velocity at context index 9",
        "learned_prior_trace": "unattenuated original rollout only",
        "simulator_oracle_replay_required": True,
    }
    _write_json(output_dir / "donor_recipient_metadata.json", metadata)
    print(f"Wrote donor-recipient results to {output_dir}")


if __name__ == "__main__":
    main()
