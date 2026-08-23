#!/usr/bin/env python3
"""Plot Stage-1 and G-absolute-position finetuning rollout comparisons."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CELL = "G_v4_warmstart_position_only_native_delta_prior"
DATASETS = (
    "easy_structured",
    "controlled_medium_speed3_tilted",
    "structured_parallel_staggered",
    "controlled_parallel_staggered_50_70",
)
CROSSING_DATASETS = (
    "structured_crossing_collision_free",
    "controlled_crossing_50_70",
)
DATASET_LABELS = {
    "easy_structured": "Synchronized parallel\nno collisions",
    "controlled_medium_speed3_tilted": (
        "Synchronized near-parallel\ncollision 50-70"
    ),
    "structured_parallel_staggered": "Staggered parallel\nno collisions",
    "controlled_parallel_staggered_50_70": (
        "Staggered near-parallel\ncollision 50-70"
    ),
    "structured_crossing_collision_free": "Crossing paths\nno collisions",
    "controlled_crossing_50_70": "Crossing paths\ncollision 50-70",
}
STAGE1_CELLS = (
    "A",
    "B",
    "G_v4_warmstart",
    CELL,
)
LOSSES = (
    "latent_position",
    "native_delta_norm",
    "native_delta_squared_norm",
)
BEST_HORIZON_SERIES = "native_delta_norm_best_horizon"
SERIES_LABELS = {
    "A": "A Stage 1",
    "B": "B Stage 1",
    "G_v4_warmstart": "G Stage 1",
    CELL: "G absolute position Stage 1",
    "latent_position": "G abs. FT: position regression",
    "native_delta_norm": "G abs. FT: transition residual",
    "native_delta_squared_norm": "G abs. FT: squared residual",
}
COLORS = {
    "A": "#2673b8",
    "B": "#d55e00",
    "G_v4_warmstart": "#169c62",
    CELL: "#8b5fbf",
    "latent_position": "#c63c51",
    "native_delta_norm": "#008c95",
    "native_delta_squared_norm": "#b77900",
}
LINESTYLES = {
    "A": "-",
    "B": "-",
    "G_v4_warmstart": "-",
    CELL: "-",
    "latent_position": "--",
    "native_delta_norm": "-.",
    "native_delta_squared_norm": ":",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-eval-root",
        type=Path,
        default=Path(
            "outputs/matrix_a_g/balls/rollout_eval_variable_difficulty"
        ),
    )
    parser.add_argument(
        "--finetune-eval-root",
        type=Path,
        default=Path(
            "outputs/matrix_a_g/balls/"
            "rollout_eval_g_abs_variable_difficulty_stage2_best_h100"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/matrix_a_g/balls/rollout_eval_variable_difficulty/"
            "common_h100_augmented"
        ),
    )
    parser.add_argument(
        "--crossing-finetune-eval-root",
        type=Path,
        help=(
            "Optional H=5 crossing-path evaluation root. When supplied, add "
            "the two crossing cohorts using their native_delta_norm results."
        ),
    )
    parser.add_argument(
        "--multi-horizon-eval-root",
        type=Path,
        help=(
            "Optional root containing longer/hXXX and crossing/hXXX evaluation "
            "directories. Select one native_delta_norm horizon per dataset on "
            "validation position/frame MSE and add it to both test plots."
        ),
    )
    parser.add_argument(
        "--best-horizons",
        type=int,
        nargs="+",
        default=(5, 8, 10, 12, 15, 20),
    )
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--oob-penetration-margin-px", type=float, default=0.5)
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def _load_bundle(cell_dir: Path) -> dict:
    state = dict(
        np.load(cell_dir / "supervised_state_episode_metrics.npz", allow_pickle=False)
    )
    frame = dict(
        np.load(cell_dir / "supervised_frame_episode_metrics.npz", allow_pickle=False)
    )
    lite = dict(np.load(cell_dir / "rollout_lite_arrays.npz", allow_pickle=False))
    episode_ids = np.asarray(state["episode_indices"], dtype=np.int64)
    for payload in (frame, lite):
        if not np.array_equal(episode_ids, payload["episode_indices"]):
            raise ValueError(f"Episode ordering differs in {cell_dir}")
    return {
        "state": state,
        "frame": frame,
        "lite": lite,
        "episode_ids": episode_ids,
        "metadata": _read_json(cell_dir / "metadata.json"),
    }


def _stage1_cell_dir(root: Path, dataset: str, cell: str) -> Path:
    candidates = (
        root / "generated_h100" / dataset / cell,
        root / "common_h100_updated" / "evaluations" / "generated_h100" / dataset / cell,
        root / "generated_h960" / dataset / cell,
    )
    for candidate in candidates:
        if (candidate / "rollout_lite_arrays.npz").is_file():
            return candidate
    raise FileNotFoundError(
        f"No Stage-1 rollout bundle for {dataset}/{cell}: "
        + ", ".join(str(path) for path in candidates)
    )


def _selected_rows(root: Path) -> dict[tuple[str, str, int], dict]:
    with (root / "selected_checkpoints.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["dataset"], row["loss"], int(row["run_seed"])): row
        for row in rows
    }


def _finetuned_cell_dir(root: Path, row: dict) -> Path:
    return (
        root
        / "test"
        / row["dataset"]
        / row["loss"]
        / f"run_seed{row['run_seed']}"
        / f"selected_epoch{int(row['epoch']):03d}"
        / CELL
    )


def _validation_cell_dir(root: Path, dataset: str, seed: int) -> Path:
    return (
        root
        / "validation"
        / dataset
        / "native_delta_norm"
        / f"run_seed{seed}"
        / "best"
        / CELL
    )


def _validation_stage1_cell_dir(root: Path, dataset: str) -> Path:
    return root / "validation" / dataset / "stage1" / CELL


def _oob_ids(bundle: dict, margin: float, horizon: int) -> set[int]:
    q_all = np.asarray(bundle["lite"]["pred_q_all_px_xy"], dtype=np.float64)
    active_ids = np.asarray(bundle["lite"]["active_slot_ids"], dtype=np.int64)
    q = np.stack(
        [
            q_all[index, :horizon][:, active_ids[index], :]
            for index in range(len(q_all))
        ]
    )
    radius = float(bundle["metadata"].get("radius_px", 4.0))
    image_size = int(bundle["metadata"].get("image_size", 64))
    lo = radius - margin
    hi = image_size - 1.0 - radius + margin
    oob = (
        (q[..., 0] < lo)
        | (q[..., 0] > hi)
        | (q[..., 1] < lo)
        | (q[..., 1] > hi)
        | ~np.isfinite(q).all(axis=-1)
    )
    return set(map(int, bundle["episode_ids"][oob.any(axis=(1, 2))]))


def _filtered_values(
    bundle: dict,
    removed_ids: set[int],
    *,
    group: str,
    key: str,
    horizon: int,
) -> np.ndarray:
    keep = ~np.isin(bundle["episode_ids"], sorted(removed_ids))
    return np.asarray(bundle[group][key], dtype=np.float64)[keep, :horizon]


def _plot(
    curves: dict[tuple[str, str], np.ndarray],
    output: Path,
    *,
    datasets: list[str],
    series_by_dataset: dict[str, tuple[str, ...]],
    metric: str,
    ylabel: str,
    horizon: int,
    includes_crossing: bool,
    best_horizon_by_dataset: dict[str, int],
) -> None:
    if includes_crossing:
        rows, columns = 2, 3
        figsize = (17.25, 9.6)
    else:
        rows, columns = 1, len(datasets)
        figsize = (5.75 * len(datasets), 5.4)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=figsize,
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    flat_axes = axes.ravel()
    for index, (axis, dataset) in enumerate(zip(flat_axes, datasets)):
        for name in series_by_dataset[dataset]:
            is_best_horizon = name == BEST_HORIZON_SERIES
            label = (
                "G abs. FT: selected transition residual "
                f"(H={best_horizon_by_dataset[dataset]})"
                if is_best_horizon
                else SERIES_LABELS[name]
            )
            axis.plot(
                np.arange(horizon),
                curves[(dataset, name)],
                label=label,
                color="#222222" if is_best_horizon else COLORS[name],
                linestyle=(0, (6, 2)) if is_best_horizon else LINESTYLES[name],
                linewidth=(2.5 if is_best_horizon else 2.0 if name in LOSSES else 1.6),
            )
        axis.axvline(10, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(DATASET_LABELS[dataset], fontsize=10)
        if not includes_crossing or index >= columns:
            axis.set_xlabel("Timestep")
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel(ylabel)
    if includes_crossing:
        axes[1, 0].set_ylabel(ylabel)
    handles = []
    labels = []
    seen_labels = set()
    for axis in flat_axes[: len(datasets)]:
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        for handle, label in zip(axis_handles, axis_labels):
            if label not in seen_labels:
                handles.append(handle)
                labels.append(label)
                seen_labels.add(label)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Stage-1 and finetuned G absolute-position rollouts: "
        f"paired OOB-filtered {metric}"
        + (
            " (including jointly selected horizons)"
            if best_horizon_by_dataset
            else " (including H=5 crossing)"
            if includes_crossing
            else ""
        ),
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _mean_prediction_metric(
    bundle: dict,
    removed_ids: set[int],
    *,
    group: str,
    key: str,
    cond_steps: int,
    horizon: int,
) -> float:
    values = _filtered_values(
        bundle,
        removed_ids,
        group=group,
        key=key,
        horizon=horizon,
    )
    return float(np.nanmean(values[:, cond_steps:horizon]))


def _select_best_horizons(
    *,
    datasets: list[str],
    finetune_root: Path,
    crossing_finetune_root: Path,
    multi_horizon_root: Path,
    horizons: tuple[int, ...],
    cond_steps: int,
    rollout_horizon: int,
    oob_margin: float,
) -> tuple[dict[str, int], dict[str, dict[str, dict[str, float]]], dict[tuple[str, int], Path]]:
    horizon_roots: dict[tuple[str, int], Path] = {}
    selected = {}
    diagnostics = {}
    for dataset in datasets:
        for stage2_horizon in horizons:
            if stage2_horizon == 5:
                root = (
                    crossing_finetune_root
                    if dataset in CROSSING_DATASETS
                    else finetune_root
                )
            else:
                family = "crossing" if dataset in CROSSING_DATASETS else "longer"
                root = multi_horizon_root / family / f"h{stage2_horizon:03d}"
            if not (root / "selected_checkpoints.csv").is_file():
                raise FileNotFoundError(
                    f"Missing evaluated horizon H={stage2_horizon} for {dataset}: {root}"
                )
            horizon_roots[(dataset, stage2_horizon)] = root

        baseline_root = horizon_roots[(dataset, horizons[0])]
        baseline = _load_bundle(
            _validation_stage1_cell_dir(baseline_root, dataset)
        )
        candidates = {
            (stage2_horizon, seed): _load_bundle(
                _validation_cell_dir(
                    horizon_roots[(dataset, stage2_horizon)], dataset, seed
                )
            )
            for stage2_horizon in horizons
            for seed in range(3)
        }
        removed = _oob_ids(baseline, oob_margin, rollout_horizon)
        for bundle in candidates.values():
            removed.update(_oob_ids(bundle, oob_margin, rollout_horizon))

        baseline_position = _mean_prediction_metric(
            baseline,
            removed,
            group="state",
            key="position_mse",
            cond_steps=cond_steps,
            horizon=rollout_horizon,
        )
        baseline_frame = _mean_prediction_metric(
            baseline,
            removed,
            group="frame",
            key="mse",
            cond_steps=cond_steps,
            horizon=rollout_horizon,
        )
        dataset_diagnostics = {}
        for stage2_horizon in horizons:
            position = float(
                np.mean(
                    [
                        _mean_prediction_metric(
                            candidates[(stage2_horizon, seed)],
                            removed,
                            group="state",
                            key="position_mse",
                            cond_steps=cond_steps,
                            horizon=rollout_horizon,
                        )
                        for seed in range(3)
                    ]
                )
            )
            frame = float(
                np.mean(
                    [
                        _mean_prediction_metric(
                            candidates[(stage2_horizon, seed)],
                            removed,
                            group="frame",
                            key="mse",
                            cond_steps=cond_steps,
                            horizon=rollout_horizon,
                        )
                        for seed in range(3)
                    ]
                )
            )
            dataset_diagnostics[str(stage2_horizon)] = {
                "position_mse": position,
                "frame_mse": frame,
                "position_ratio_to_stage1": position / baseline_position,
                "frame_ratio_to_stage1": frame / baseline_frame,
                "joint_normalized_score": 0.5
                * (position / baseline_position + frame / baseline_frame),
            }
        selected[dataset] = min(
            horizons,
            key=lambda value: dataset_diagnostics[str(value)][
                "joint_normalized_score"
            ],
        )
        diagnostics[dataset] = dataset_diagnostics
    return selected, diagnostics, horizon_roots


def main() -> None:
    args = parse_args()
    stage1_root = args.stage1_eval_root.resolve()
    finetune_root = args.finetune_eval_root.resolve()
    crossing_finetune_root = (
        args.crossing_finetune_eval_root.resolve()
        if args.crossing_finetune_eval_root is not None
        else None
    )
    multi_horizon_root = (
        args.multi_horizon_eval_root.resolve()
        if args.multi_horizon_eval_root is not None
        else None
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base_manifest = _read_json(
        stage1_root / "common_h100_augmented" / "paired_union_oob_filter_manifest.json"
    )
    selected_by_root = {finetune_root: _selected_rows(finetune_root)}
    datasets = list(DATASETS)
    finetune_root_by_dataset = {
        dataset: finetune_root for dataset in DATASETS
    }
    losses_by_dataset = {dataset: LOSSES for dataset in DATASETS}
    if crossing_finetune_root is not None:
        datasets = [
            "easy_structured",
            "structured_parallel_staggered",
            "structured_crossing_collision_free",
            "controlled_medium_speed3_tilted",
            "controlled_parallel_staggered_50_70",
            "controlled_crossing_50_70",
        ]
        selected_by_root[crossing_finetune_root] = _selected_rows(
            crossing_finetune_root
        )
        for dataset in CROSSING_DATASETS:
            finetune_root_by_dataset[dataset] = crossing_finetune_root
            losses_by_dataset[dataset] = ("native_delta_norm",)
    best_horizon_by_dataset = {}
    horizon_selection_diagnostics = {}
    horizon_roots = {}
    if multi_horizon_root is not None:
        if crossing_finetune_root is None:
            raise ValueError(
                "--multi-horizon-eval-root requires "
                "--crossing-finetune-eval-root"
            )
        requested_horizons = tuple(dict.fromkeys(args.best_horizons))
        if 5 not in requested_horizons:
            raise ValueError("--best-horizons must include H=5")
        best_horizon_by_dataset, horizon_selection_diagnostics, horizon_roots = (
            _select_best_horizons(
                datasets=datasets,
                finetune_root=finetune_root,
                crossing_finetune_root=crossing_finetune_root,
                multi_horizon_root=multi_horizon_root,
                horizons=requested_horizons,
                cond_steps=args.cond_steps,
                rollout_horizon=args.horizon,
                oob_margin=args.oob_penetration_margin_px,
            )
        )
        for root in set(horizon_roots.values()):
            if root not in selected_by_root:
                selected_by_root[root] = _selected_rows(root)
    series_by_dataset = {
        dataset: (
            *STAGE1_CELLS,
            *losses_by_dataset[dataset],
            *((BEST_HORIZON_SERIES,) if best_horizon_by_dataset else ()),
        )
        for dataset in datasets
    }
    curves: dict[tuple[str, str, str], np.ndarray] = {}
    summary_rows = []
    removed_by_dataset = {}

    for dataset in datasets:
        dataset_finetune_root = finetune_root_by_dataset[dataset]
        selected = selected_by_root[dataset_finetune_root]
        dataset_losses = losses_by_dataset[dataset]
        stage1 = {
            cell: _load_bundle(_stage1_cell_dir(stage1_root, dataset, cell))
            for cell in STAGE1_CELLS
        }
        finetuned = {
            (loss, seed): _load_bundle(
                _finetuned_cell_dir(
                    dataset_finetune_root,
                    selected[(dataset, loss, seed)],
                )
            )
            for loss in dataset_losses
            for seed in range(3)
        }
        best_horizon_finetuned = {}
        if best_horizon_by_dataset:
            selected_horizon = best_horizon_by_dataset[dataset]
            selected_root = horizon_roots[(dataset, selected_horizon)]
            selected_rows = selected_by_root[selected_root]
            best_horizon_finetuned = {
                seed: _load_bundle(
                    _finetuned_cell_dir(
                        selected_root,
                        selected_rows[(dataset, "native_delta_norm", seed)],
                    )
                )
                for seed in range(3)
            }
        reference_ids = stage1[CELL]["episode_ids"]
        for name, bundle in (
            *stage1.items(),
            *finetuned.items(),
            *best_horizon_finetuned.items(),
        ):
            if not np.array_equal(reference_ids, bundle["episode_ids"]):
                raise ValueError(f"Episode IDs differ for {dataset}/{name}")

        removed = set(
            map(
                int,
                base_manifest["removed_episode_ids_by_cohort"].get(dataset, []),
            )
        )
        for bundle in finetuned.values():
            removed.update(
                _oob_ids(
                    bundle,
                    args.oob_penetration_margin_px,
                    args.horizon,
                )
            )
        for bundle in best_horizon_finetuned.values():
            removed.update(
                _oob_ids(
                    bundle,
                    args.oob_penetration_margin_px,
                    args.horizon,
                )
            )
        removed_by_dataset[dataset] = sorted(removed)

        for metric, group, key in (
            ("position_mse", "state", "position_mse"),
            ("frame_mse", "frame", "mse"),
        ):
            for cell, bundle in stage1.items():
                values = _filtered_values(
                    bundle,
                    removed,
                    group=group,
                    key=key,
                    horizon=args.horizon,
                )
                curves[(dataset, cell, metric)] = np.nanmean(values, axis=0)
            for loss in dataset_losses:
                seed_values = [
                    _filtered_values(
                        finetuned[(loss, seed)],
                        removed,
                        group=group,
                        key=key,
                        horizon=args.horizon,
                    )
                    for seed in range(3)
                ]
                curves[(dataset, loss, metric)] = np.nanmean(
                    np.stack(seed_values), axis=(0, 1)
                )
            if best_horizon_finetuned:
                seed_values = [
                    _filtered_values(
                        best_horizon_finetuned[seed],
                        removed,
                        group=group,
                        key=key,
                        horizon=args.horizon,
                    )
                    for seed in range(3)
                ]
                curves[(dataset, BEST_HORIZON_SERIES, metric)] = np.nanmean(
                    np.stack(seed_values), axis=(0, 1)
                )

        for name in series_by_dataset[dataset]:
            label = (
                "G abs. FT: selected transition residual "
                f"(H={best_horizon_by_dataset[dataset]})"
                if name == BEST_HORIZON_SERIES
                else SERIES_LABELS[name]
            )
            summary_rows.append(
                {
                    "dataset": dataset,
                    "series": name,
                    "label": label,
                    "episodes": int(len(reference_ids) - len(removed)),
                    "mean_position_mse_prediction": float(
                        np.nanmean(
                            curves[(dataset, name, "position_mse")][
                                args.cond_steps : args.horizon
                            ]
                        )
                    ),
                    "mean_frame_mse_prediction": float(
                        np.nanmean(
                            curves[(dataset, name, "frame_mse")][
                                args.cond_steps : args.horizon
                            ]
                        )
                    ),
                }
            )

    position_curves = {
        (dataset, name): curves[(dataset, name, "position_mse")]
        for dataset in datasets
        for name in series_by_dataset[dataset]
    }
    frame_curves = {
        (dataset, name): curves[(dataset, name, "frame_mse")]
        for dataset in datasets
        for name in series_by_dataset[dataset]
    }
    name_tag = (
        "_with_crossing_best_horizon"
        if best_horizon_by_dataset
        else "_with_crossing_h005"
        if crossing_finetune_root
        else ""
    )
    position_path = (
        output_dir
        / (
            "model_by_difficulty_stage1_and_finetuned"
            f"{name_tag}_position_metrics_oob_filtered.png"
        )
    )
    frame_path = (
        output_dir
        / (
            "model_by_difficulty_stage1_and_finetuned"
            f"{name_tag}_frame_metrics_oob_filtered.png"
        )
    )
    _plot(
        position_curves,
        position_path,
        datasets=datasets,
        series_by_dataset=series_by_dataset,
        metric="position MSE",
        ylabel="Position MSE (px^2)",
        horizon=args.horizon,
        includes_crossing=crossing_finetune_root is not None,
        best_horizon_by_dataset=best_horizon_by_dataset,
    )
    _plot(
        frame_curves,
        frame_path,
        datasets=datasets,
        series_by_dataset=series_by_dataset,
        metric="frame MSE",
        ylabel="Frame MSE",
        horizon=args.horizon,
        includes_crossing=crossing_finetune_root is not None,
        best_horizon_by_dataset=best_horizon_by_dataset,
    )
    with (output_dir / f"stage1_and_finetuned{name_tag}_oob_filtered_metrics.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    (output_dir / f"stage1_and_finetuned{name_tag}_oob_filter_manifest.json").write_text(
        json.dumps(
            {
                "base_manifest": str(
                    stage1_root
                    / "common_h100_augmented"
                    / "paired_union_oob_filter_manifest.json"
                ),
                "finetune_eval_root": str(finetune_root),
                "crossing_finetune_eval_root": (
                    str(crossing_finetune_root)
                    if crossing_finetune_root is not None
                    else None
                ),
                "multi_horizon_eval_root": (
                    str(multi_horizon_root)
                    if multi_horizon_root is not None
                    else None
                ),
                "horizon_selection": (
                    {
                        "split": "validation",
                        "criterion": (
                            "0.5 * (position_mse / stage1_position_mse + "
                            "frame_mse / stage1_frame_mse)"
                        ),
                        "selected_horizon_by_dataset": best_horizon_by_dataset,
                        "diagnostics": horizon_selection_diagnostics,
                    }
                    if best_horizon_by_dataset
                    else None
                ),
                "removed_episode_ids_by_dataset": removed_by_dataset,
                "finetuned_curves": "mean across three run seeds",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {position_path}")
    print(f"Wrote {frame_path}")


if __name__ == "__main__":
    main()
