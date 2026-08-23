#!/usr/bin/env python3
"""Select and summarize variable-difficulty Stage-2 finetuning runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import h5py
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
LOSSES = ("latent_position", "native_delta_norm", "native_delta_squared_norm")
LOSS_LABELS = {
    "latent_position": "Position regression",
    "native_delta_norm": "Transition residual",
    "native_delta_squared_norm": "Squared transition residual",
}
DATASET_LABELS = {
    "easy_structured": "Synchronized, no ball collision",
    "controlled_medium_speed3_tilted": "Synchronized, collision 50-70",
    "structured_parallel_staggered": "Staggered, no ball collision",
    "controlled_parallel_staggered_50_70": "Staggered, collision 50-70",
    "structured_crossing_collision_free": "Crossing paths, no collision",
    "controlled_crossing_50_70": "Crossing paths, collision 50-70",
}
COLLISION_PAIRS = {
    "synchronized": (
        "easy_structured",
        "controlled_medium_speed3_tilted",
    ),
    "staggered": (
        "structured_parallel_staggered",
        "controlled_parallel_staggered_50_70",
    ),
    "crossing": (
        "structured_crossing_collision_free",
        "controlled_crossing_50_70",
    ),
}
CONTROLLED_COLLISION_DATASETS = {
    pair[1] for pair in COLLISION_PAIRS.values()
}
METRICS = (
    "position_mse_auc",
    "position_de",
    "fde",
    "velocity_mse",
    "frame_mse",
    "lpips",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--test-data-root", type=Path)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--losses", nargs="+", default=list(LOSSES))
    parser.add_argument("--run-seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--epochs", nargs="+", type=int, default=(0, 1, 2, 3, 4))
    parser.add_argument(
        "--selection-kind",
        choices=("all_epochs", "best"),
        default="all_epochs",
        help=(
            "Select by full-H100 validation across all epoch checkpoints, or "
            "use each run's Stage-2 horizon-specific best checkpoint directly."
        ),
    )
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260808)
    parser.add_argument("--include-test", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _stable_seed(seed: int, *parts: object) -> int:
    text = "::".join([str(seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def _safe_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else math.nan


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    estimate = _safe_mean(values)
    if not values.size or samples <= 0:
        return estimate, math.nan, math.nan
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return estimate, float(low), float(high)


def _bootstrap_independent_difference(
    left: np.ndarray,
    right: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Bootstrap mean(left) - mean(right) for independent episode sets."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    estimate = _safe_mean(left) - _safe_mean(right)
    if not left.size or not right.size or samples <= 0:
        return estimate, math.nan, math.nan
    rng = np.random.default_rng(seed)
    left_draws = rng.integers(0, len(left), size=(samples, len(left)))
    right_draws = rng.integers(0, len(right), size=(samples, len(right)))
    values = left[left_draws].mean(axis=1) - right[right_draws].mean(axis=1)
    low, high = np.quantile(values, (0.025, 0.975))
    return estimate, float(low), float(high)


def _cell_dir(output_dir: Path) -> Path:
    return output_dir / CELL


def _validation_output(
    root: Path,
    dataset: str,
    loss: str | None = None,
    seed: int | None = None,
    epoch: int | None = None,
) -> Path:
    if loss is None:
        return root / "validation" / dataset / "stage1"
    return (
        root
        / "validation"
        / dataset
        / loss
        / f"run_seed{seed}"
        / f"epoch{epoch:03d}"
    )


def _validation_best_output(
    root: Path,
    dataset: str,
    loss: str,
    seed: int,
) -> Path:
    return root / "validation" / dataset / loss / f"run_seed{seed}" / "best"


def _test_output(
    root: Path,
    dataset: str,
    loss: str | None = None,
    seed: int | None = None,
    epoch: int | None = None,
) -> Path:
    if loss is None:
        return root / "test" / dataset / "stage1"
    return (
        root
        / "test"
        / dataset
        / loss
        / f"run_seed{seed}"
        / f"selected_epoch{epoch:03d}"
    )


def _load_bundle(output_dir: Path) -> dict:
    cell_dir = _cell_dir(output_dir)
    state_path = cell_dir / "supervised_state_episode_metrics.npz"
    frame_path = cell_dir / "supervised_frame_episode_metrics.npz"
    summary_path = cell_dir / "rollout_eval_summary.json"
    metadata_path = cell_dir / "metadata.json"
    missing = [
        str(path)
        for path in (state_path, frame_path, summary_path, metadata_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing evaluation outputs:\n  " + "\n  ".join(missing))
    state = dict(np.load(state_path, allow_pickle=False))
    frame = dict(np.load(frame_path, allow_pickle=False))
    state_ids = np.asarray(state["episode_indices"], dtype=np.int64)
    frame_ids = np.asarray(frame["episode_indices"], dtype=np.int64)
    if not np.array_equal(state_ids, frame_ids):
        raise ValueError(f"Episode ordering differs in {cell_dir}")
    return {
        "state": state,
        "frame": frame,
        "episode_ids": state_ids,
        "summary": _read_json(summary_path),
        "metadata": _read_json(metadata_path),
    }


def _episode_metric_vectors(bundle: dict, cond_steps: int, horizon: int) -> dict:
    state = bundle["state"]
    frame = bundle["frame"]
    prediction = slice(cond_steps, horizon)
    vectors = {
        "position_mse_auc": np.nanmean(
            np.asarray(state["position_mse"], dtype=np.float64)[:, prediction],
            axis=1,
        ),
        "position_de": np.nanmean(
            np.asarray(state["position_de"], dtype=np.float64)[:, prediction],
            axis=1,
        ),
        "fde": np.asarray(state["position_de"], dtype=np.float64)[:, horizon - 1],
        "velocity_mse": np.nanmean(
            np.asarray(state["velocity_mse"], dtype=np.float64)[:, prediction],
            axis=1,
        ),
        "frame_mse": np.nanmean(
            np.asarray(frame["mse"], dtype=np.float64)[:, prediction], axis=1
        ),
    }
    if "lpips" in frame:
        vectors["lpips"] = np.nanmean(
            np.asarray(frame["lpips"], dtype=np.float64)[:, prediction], axis=1
        )
    return vectors


def _assert_aligned(reference: dict, candidate: dict, label: str) -> None:
    if not np.array_equal(reference["episode_ids"], candidate["episode_ids"]):
        raise ValueError(f"Episode IDs differ for {label}")


def _select_epochs(
    eval_root: Path,
    datasets: list[str],
    losses: list[str],
    seeds: list[int],
    epochs: list[int],
    cond_steps: int,
    horizon: int,
    selection_kind: str = "all_epochs",
) -> tuple[list[dict], list[dict]]:
    all_rows = []
    selected = []
    for dataset in datasets:
        baseline = _load_bundle(_validation_output(eval_root, dataset))
        baseline_vectors = _episode_metric_vectors(baseline, cond_steps, horizon)
        baseline_auc = _safe_mean(baseline_vectors["position_mse_auc"])
        for loss in losses:
            for seed in seeds:
                if selection_kind == "best":
                    output = _validation_best_output(
                        eval_root, dataset, loss, seed
                    )
                    bundle = _load_bundle(output)
                    _assert_aligned(
                        baseline, bundle, f"{dataset}/{loss}/seed{seed}/best"
                    )
                    vectors = _episode_metric_vectors(
                        bundle, cond_steps, horizon
                    )
                    row = {
                        "dataset": dataset,
                        "loss": loss,
                        "run_seed": seed,
                        "checkpoint_kind": "best",
                        "epoch": int(bundle["metadata"]["checkpoint_epoch"]),
                        "episodes": len(bundle["episode_ids"]),
                        "checkpoint": bundle["metadata"]["checkpoint"],
                        "position_mse_auc": _safe_mean(
                            vectors["position_mse_auc"]
                        ),
                        "stage1_position_mse_auc": baseline_auc,
                    }
                    row["position_mse_auc_delta"] = (
                        row["position_mse_auc"] - baseline_auc
                    )
                    for metric in METRICS[1:]:
                        if metric in vectors:
                            row[metric] = _safe_mean(vectors[metric])
                    all_rows.append(row)
                    selected.append(dict(row))
                    continue
                candidates = []
                for epoch in epochs:
                    output = _validation_output(eval_root, dataset, loss, seed, epoch)
                    bundle = _load_bundle(output)
                    _assert_aligned(baseline, bundle, f"{dataset}/{loss}/seed{seed}/epoch{epoch}")
                    vectors = _episode_metric_vectors(bundle, cond_steps, horizon)
                    row = {
                        "dataset": dataset,
                        "loss": loss,
                        "run_seed": seed,
                        "checkpoint_kind": "epoch",
                        "epoch": epoch,
                        "episodes": len(bundle["episode_ids"]),
                        "checkpoint": bundle["metadata"]["checkpoint"],
                        "position_mse_auc": _safe_mean(vectors["position_mse_auc"]),
                        "stage1_position_mse_auc": baseline_auc,
                    }
                    row["position_mse_auc_delta"] = (
                        row["position_mse_auc"] - baseline_auc
                    )
                    for metric in METRICS[1:]:
                        if metric in vectors:
                            row[metric] = _safe_mean(vectors[metric])
                    all_rows.append(row)
                    candidates.append((row["position_mse_auc"], epoch, row))
                _, _, best = min(candidates, key=lambda value: (value[0], value[1]))
                selected.append(dict(best))
    return all_rows, selected


def _write_selected_tsv(path: Path, selected: list[dict]) -> None:
    with path.open("w") as handle:
        handle.write("dataset\tloss\trun_seed\tepoch\tcheckpoint\n")
        for row in selected:
            handle.write(
                f"{row['dataset']}\t{row['loss']}\t{row['run_seed']}\t"
                f"{row['epoch']}\t{row['checkpoint']}\n"
            )


def _selected_map(selected: list[dict]) -> dict[tuple[str, str, int], dict]:
    return {
        (row["dataset"], row["loss"], int(row["run_seed"])): row
        for row in selected
    }


def _load_selected_bundles(
    eval_root: Path,
    selected: list[dict],
    datasets: list[str],
    losses: list[str],
    seeds: list[int],
    split: str,
) -> tuple[dict, dict]:
    selection = _selected_map(selected)
    baselines = {}
    candidates = {}
    for dataset in datasets:
        output = (
            _validation_output(eval_root, dataset)
            if split == "validation"
            else _test_output(eval_root, dataset)
        )
        baseline = _load_bundle(output)
        baselines[dataset] = baseline
        for loss in losses:
            for seed in seeds:
                selected_row = selection[(dataset, loss, seed)]
                epoch = int(selected_row["epoch"])
                output = (
                    (
                        _validation_best_output(eval_root, dataset, loss, seed)
                        if selected_row.get("checkpoint_kind") == "best"
                        else _validation_output(
                            eval_root, dataset, loss, seed, epoch
                        )
                    )
                    if split == "validation"
                    else _test_output(eval_root, dataset, loss, seed, epoch)
                )
                candidate = _load_bundle(output)
                _assert_aligned(baseline, candidate, f"{split}/{dataset}/{loss}/seed{seed}")
                candidates[(dataset, loss, seed)] = candidate
    return baselines, candidates


def _aggregate_selected_effects(
    baselines: dict,
    candidates: dict,
    *,
    split: str,
    datasets: list[str],
    losses: list[str],
    seeds: list[int],
    cond_steps: int,
    horizon: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[list[dict], dict]:
    rows = []
    primary_deltas = {}
    for dataset in datasets:
        baseline_vectors = _episode_metric_vectors(
            baselines[dataset], cond_steps, horizon
        )
        for loss in losses:
            seed_vectors = {
                seed: _episode_metric_vectors(
                    candidates[(dataset, loss, seed)], cond_steps, horizon
                )
                for seed in seeds
            }
            common_metrics = [
                metric
                for metric in METRICS
                if metric in baseline_vectors
                and all(metric in seed_vectors[seed] for seed in seeds)
            ]
            for metric in common_metrics:
                baseline = baseline_vectors[metric]
                per_seed = np.stack(
                    [seed_vectors[seed][metric] for seed in seeds], axis=0
                )
                finetuned = np.nanmean(per_seed, axis=0)
                delta = finetuned - baseline
                estimate, low, high = _bootstrap_mean_ci(
                    delta,
                    samples=bootstrap_samples,
                    seed=_stable_seed(
                        bootstrap_seed, split, dataset, loss, metric
                    ),
                )
                seed_means = [
                    _safe_mean(per_seed[index] - baseline)
                    for index in range(len(seeds))
                ]
                row = {
                    "split": split,
                    "dataset": dataset,
                    "loss": loss,
                    "metric": metric,
                    "episodes": len(baseline),
                    "stage1_mean": _safe_mean(baseline),
                    "finetuned_mean_across_seeds": _safe_mean(finetuned),
                    "delta": estimate,
                    "delta_percent": (
                        100.0 * estimate / _safe_mean(baseline)
                        if _safe_mean(baseline) != 0
                        else math.nan
                    ),
                    "ci95_low": low,
                    "ci95_high": high,
                    "seeds_improved": sum(value < 0 for value in seed_means),
                    "seed_deltas": ",".join(f"{value:.9g}" for value in seed_means),
                }
                if metric == "position_mse_auc":
                    row["success"] = bool(
                        estimate < 0 and high < 0 and row["seeds_improved"] >= 2
                    )
                    primary_deltas[(dataset, loss)] = delta
                rows.append(row)

            baseline_oob = float(
                baselines[dataset]["summary"]
                .get("physics_unsupervised", {})
                .get("out_of_bounds_rate", math.nan)
            )
            seed_oob = [
                float(
                    candidates[(dataset, loss, seed)]["summary"]
                    .get("physics_unsupervised", {})
                    .get("out_of_bounds_rate", math.nan)
                )
                for seed in seeds
            ]
            rows.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "loss": loss,
                    "metric": "out_of_bounds_rate",
                    "episodes": len(baselines[dataset]["episode_ids"]),
                    "stage1_mean": baseline_oob,
                    "finetuned_mean_across_seeds": _safe_mean(seed_oob),
                    "delta": _safe_mean(seed_oob) - baseline_oob,
                    "ci95_low": math.nan,
                    "ci95_high": math.nan,
                    "seeds_improved": sum(value < baseline_oob for value in seed_oob),
                    "seed_deltas": ",".join(
                        f"{value - baseline_oob:.9g}" for value in seed_oob
                    ),
                }
            )
    return rows, primary_deltas


def _load_transition_masks(
    data_root: Path,
    dataset: str,
    split: str,
    episode_ids: np.ndarray,
    horizon: int,
) -> dict[str, np.ndarray]:
    with h5py.File(data_root / dataset / f"{split}.hdf5", "r") as handle:
        object_events = np.asarray(
            handle["object_collision_by_transition"][episode_ids], dtype=bool
        ).any(axis=-1)
        wall_events = np.asarray(
            handle["wall_bounce_by_transition"][episode_ids], dtype=bool
        ).any(axis=-1)
    object_events = object_events[:, : horizon - 1]
    wall_events = wall_events[:, : horizon - 1]
    return {
        "free_flight": ~object_events & ~wall_events,
        "wall_contact_only": wall_events & ~object_events,
        "ball_contact": object_events,
    }


def _masked_episode_means(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return one transition-conditioned mean per episode."""
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if values.shape != mask.shape:
        raise ValueError(f"Metric/mask shape mismatch: {values.shape} vs {mask.shape}")
    counts = mask.sum(axis=1)
    sums = np.where(mask, values, 0.0).sum(axis=1)
    result = np.full(len(values), np.nan, dtype=np.float64)
    np.divide(sums, counts, out=result, where=counts > 0)
    return result


def _contact_effects(
    baselines: dict,
    candidates: dict,
    *,
    split: str,
    data_root: Path,
    data_split: str,
    datasets: list[str],
    losses: list[str],
    seeds: list[int],
    cond_steps: int,
    horizon: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> list[dict]:
    rows = []
    for dataset in datasets:
        baseline = baselines[dataset]
        masks = _load_transition_masks(
            data_root, dataset, data_split, baseline["episode_ids"], horizon
        )
        forecast_transition = np.arange(1, horizon) >= cond_steps
        for loss in losses:
            for metric, group, key in (
                ("position_mse", "state", "position_mse"),
                ("frame_mse", "frame", "mse"),
            ):
                reference_values = np.asarray(
                    baseline[group][key], dtype=np.float64
                )[:, 1:horizon]
                candidate_values = np.mean(
                    np.stack(
                        [
                            np.asarray(
                                candidates[(dataset, loss, seed)][group][key],
                                dtype=np.float64,
                            )[:, 1:horizon]
                            for seed in seeds
                        ],
                        axis=0,
                    ),
                    axis=0,
                )
                for regime, base_mask in masks.items():
                    mask = base_mask & forecast_transition[None, :]
                    reference_scores = _masked_episode_means(reference_values, mask)
                    candidate_scores = _masked_episode_means(candidate_values, mask)
                    delta = candidate_scores - reference_scores
                    estimate, low, high = _bootstrap_mean_ci(
                        delta,
                        samples=bootstrap_samples,
                        seed=_stable_seed(
                            bootstrap_seed, split, dataset, loss, metric, regime
                        ),
                    )
                    rows.append(
                        {
                            "split": split,
                            "dataset": dataset,
                            "loss": loss,
                            "metric": metric,
                            "contact_regime": regime,
                            "episodes_with_regime": int(np.isfinite(delta).sum()),
                            "transitions": int(mask.sum()),
                            "stage1_mean": _safe_mean(reference_scores),
                            "finetuned_mean_across_seeds": _safe_mean(candidate_scores),
                            "delta": estimate,
                            "ci95_low": low,
                            "ci95_high": high,
                        }
                    )
    return rows


def _window_scores(values: np.ndarray, start: int, stop: int) -> np.ndarray:
    return np.nanmean(np.asarray(values, dtype=np.float64)[:, start:stop], axis=1)


def _collision_window_effects(
    baselines: dict,
    candidates: dict,
    *,
    split: str,
    datasets: list[str],
    losses: list[str],
    seeds: list[int],
    horizon: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[list[dict], list[dict]]:
    rows = []
    psi_rows = []
    windows = {"pre": (10, 50), "collision": (50, 71), "post": (71, horizon)}
    for dataset in datasets:
        if dataset not in CONTROLLED_COLLISION_DATASETS:
            continue
        for loss in losses:
            for metric, group, key in (
                ("position_mse", "state", "position_mse"),
                ("frame_mse", "frame", "mse"),
            ):
                deltas = {}
                for window, (start, stop) in windows.items():
                    baseline_scores = _window_scores(
                        baselines[dataset][group][key], start, stop
                    )
                    candidate_scores = np.mean(
                        np.stack(
                            [
                                _window_scores(
                                    candidates[(dataset, loss, seed)][group][key],
                                    start,
                                    stop,
                                )
                                for seed in seeds
                            ]
                        ),
                        axis=0,
                    )
                    delta = candidate_scores - baseline_scores
                    deltas[window] = delta
                    estimate, low, high = _bootstrap_mean_ci(
                        delta,
                        samples=bootstrap_samples,
                        seed=_stable_seed(
                            bootstrap_seed, split, dataset, loss, metric, window
                        ),
                    )
                    rows.append(
                        {
                            "split": split,
                            "dataset": dataset,
                            "loss": loss,
                            "metric": metric,
                            "window": window,
                            "start_frame": start,
                            "stop_frame_exclusive": stop,
                            "delta": estimate,
                            "ci95_low": low,
                            "ci95_high": high,
                        }
                    )
                psi = deltas["post"] - deltas["pre"]
                estimate, low, high = _bootstrap_mean_ci(
                    psi,
                    samples=bootstrap_samples,
                    seed=_stable_seed(
                        bootstrap_seed, split, dataset, loss, metric, "psi"
                    ),
                )
                psi_rows.append(
                    {
                        "split": split,
                        "dataset": dataset,
                        "loss": loss,
                        "metric": metric,
                        "psi_post_minus_pre": estimate,
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
    return rows, psi_rows


def _collision_interactions(
    primary_deltas: dict,
    *,
    split: str,
    losses: list[str],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> list[dict]:
    rows = []
    for family, (no_collision, collision) in COLLISION_PAIRS.items():
        for loss in losses:
            if (
                (collision, loss) not in primary_deltas
                or (no_collision, loss) not in primary_deltas
            ):
                continue
            left = primary_deltas[(collision, loss)]
            right = primary_deltas[(no_collision, loss)]
            estimate, low, high = _bootstrap_independent_difference(
                left,
                right,
                samples=bootstrap_samples,
                seed=_stable_seed(bootstrap_seed, split, family, loss, "gamma"),
            )
            rows.append(
                {
                    "split": split,
                    "family": family,
                    "loss": loss,
                    "metric": "position_mse_auc",
                    "collision_dataset": collision,
                    "no_collision_dataset": no_collision,
                    "gamma_collision_minus_no_collision": estimate,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return rows


def _plot_epoch_curves(
    rows: list[dict], path: Path, datasets: list[str], losses: list[str]
) -> None:
    columns = min(3, len(datasets))
    rows_count = math.ceil(len(datasets) / columns)
    fig, axes = plt.subplots(
        rows_count,
        columns,
        figsize=(5.6 * columns, 4.2 * rows_count),
        sharex=True,
        squeeze=False,
    )
    for axis, dataset in zip(axes.flat, datasets):
        for loss in losses:
            selected = [
                row for row in rows
                if row["dataset"] == dataset and row["loss"] == loss
            ]
            if not selected:
                continue
            epochs = sorted({int(row["epoch"]) for row in selected})
            means = [
                _safe_mean(
                    [
                        row["position_mse_auc_delta"]
                        for row in selected
                        if int(row["epoch"]) == epoch
                    ]
                )
                for epoch in epochs
            ]
            axis.plot(epochs, means, marker="o", label=LOSS_LABELS[loss])
        axis.axhline(0, color="#333333", linewidth=1)
        axis.set_title(DATASET_LABELS.get(dataset, dataset))
        axis.set_ylabel("Position-MSE AUC change")
        axis.grid(alpha=0.2)
    for axis in axes.flat[len(datasets):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Stage-2 epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(losses), frameon=False)
    fig.suptitle("Validation rollout change across finetuning epochs", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_effect_heatmap(
    rows: list[dict],
    path: Path,
    split: str,
    datasets: list[str],
    losses: list[str],
) -> None:
    selected = [
        row for row in rows
        if row["split"] == split and row["metric"] == "position_mse_auc"
    ]
    if not selected:
        return
    matrix = np.full((len(datasets), len(losses)), np.nan)
    lookup = {(row["dataset"], row["loss"]): row for row in selected}
    for i, dataset in enumerate(datasets):
        for j, loss in enumerate(losses):
            if (dataset, loss) in lookup:
                matrix[i, j] = lookup[(dataset, loss)]["delta_percent"]
    finite = np.abs(matrix[np.isfinite(matrix)])
    limit = max(0.1, float(finite.max())) if finite.size else 0.1
    fig, axis = plt.subplots(figsize=(11, 5.5))
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(len(losses)), [LOSS_LABELS[loss] for loss in losses])
    axis.set_yticks(
        range(len(datasets)),
        [DATASET_LABELS.get(dataset, dataset) for dataset in datasets],
    )
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axis.text(j, i, f"{matrix[i, j]:+.2f}%", ha="center", va="center")
    axis.set_title(f"{split.title()} selected-checkpoint Position-MSE AUC change")
    fig.colorbar(image, ax=axis, label="Change from Stage 1 (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _summary_markdown(
    selected: list[dict],
    effect_rows: list[dict],
    gamma_rows: list[dict],
    psi_rows: list[dict],
    include_test: bool,
    selection_kind: str,
) -> str:
    selection_description = (
        "The horizon-specific Stage-2 best checkpoint from each training run "
        "is evaluated directly; its internal epoch is reported below."
        if selection_kind == "best"
        else "Epochs are selected independently per dataset, loss, and seed "
        "by the full validation Position-MSE AUC over frames 10-99."
    )
    lines = [
        "# Variable-Difficulty Finetuning Summary",
        "",
        selection_description
        + " Negative deltas indicate improvement over the immutable Stage-1 source.",
        "",
        "## Selected Validation Epochs",
        "",
        "| Dataset | Loss | Seed | Epoch | Position-MSE AUC delta |",
        "|---|---|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            f"| {DATASET_LABELS.get(row['dataset'], row['dataset'])} | {LOSS_LABELS[row['loss']]} | "
            f"{row['run_seed']} | {row['epoch']} | {row['position_mse_auc_delta']:+.6g} |"
        )
    for split in ("validation", "test"):
        if split == "test" and not include_test:
            continue
        primary = [
            row for row in effect_rows
            if row["split"] == split and row["metric"] == "position_mse_auc"
        ]
        lines.extend(
            [
                "",
                f"## {split.title()} Position-MSE Effects",
                "",
                "| Dataset | Loss | Delta | Change | 95% CI | Seeds improved | Pass |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in primary:
            lines.append(
                f"| {DATASET_LABELS.get(row['dataset'], row['dataset'])} | {LOSS_LABELS[row['loss']]} | "
                f"{row['delta']:+.6g} | {row['delta_percent']:+.3f}% | "
                f"[{row['ci95_low']:+.6g}, {row['ci95_high']:+.6g}] | "
                f"{row['seeds_improved']}/3 | {'yes' if row.get('success') else 'no'} |"
            )
    lines.extend(
        [
            "",
            "## Interaction Diagnostics",
            "",
            "Gamma is collision-set delta minus matched no-collision-set delta. Psi is post-collision delta minus pre-collision delta. Positive values mean contacts erode the finetuning benefit.",
            "",
            "| Split | Statistic | Family/dataset | Loss | Estimate | 95% CI |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for row in gamma_rows:
        lines.append(
            f"| {row['split']} | Gamma | {row['family']} | {LOSS_LABELS[row['loss']]} | "
            f"{row['gamma_collision_minus_no_collision']:+.6g} | "
            f"[{row['ci95_low']:+.6g}, {row['ci95_high']:+.6g}] |"
        )
    for row in psi_rows:
        if row["metric"] != "position_mse":
            continue
        lines.append(
            f"| {row['split']} | Psi | {DATASET_LABELS.get(row['dataset'], row['dataset'])} | "
            f"{LOSS_LABELS[row['loss']]} | {row['psi_post_minus_pre']:+.6g} | "
            f"[{row['ci95_low']:+.6g}, {row['ci95_high']:+.6g}] |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    args.eval_root.mkdir(parents=True, exist_ok=True)
    datasets = list(args.datasets)
    losses = list(args.losses)
    seeds = list(args.run_seeds)
    epochs = list(args.epochs)

    all_epoch_rows, selected = _select_epochs(
        args.eval_root,
        datasets,
        losses,
        seeds,
        epochs,
        args.cond_steps,
        args.horizon,
        args.selection_kind,
    )
    _write_csv(args.eval_root / "all_epoch_validation_metrics.csv", all_epoch_rows)
    _write_csv(args.eval_root / "validation_checkpoint_metrics.csv", all_epoch_rows)
    _write_csv(args.eval_root / "selected_checkpoints.csv", selected)
    _write_selected_tsv(args.eval_root / "selected_checkpoints.tsv", selected)

    effect_rows: list[dict] = []
    contact_rows: list[dict] = []
    window_rows: list[dict] = []
    psi_rows: list[dict] = []
    gamma_rows: list[dict] = []

    split_specs = [("validation", args.data_root, "val")]
    if args.include_test:
        if args.test_data_root is None:
            raise ValueError("--include-test requires --test-data-root")
        split_specs.append(("test", args.test_data_root, "test"))

    for split, data_root, data_split in split_specs:
        baselines, candidates = _load_selected_bundles(
            args.eval_root, selected, datasets, losses, seeds, split
        )
        effects, primary_deltas = _aggregate_selected_effects(
            baselines,
            candidates,
            split=split,
            datasets=datasets,
            losses=losses,
            seeds=seeds,
            cond_steps=args.cond_steps,
            horizon=args.horizon,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        effect_rows.extend(effects)
        contact_rows.extend(
            _contact_effects(
                baselines,
                candidates,
                split=split,
                data_root=data_root,
                data_split=data_split,
                datasets=datasets,
                losses=losses,
                seeds=seeds,
                cond_steps=args.cond_steps,
                horizon=args.horizon,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.bootstrap_seed,
            )
        )
        windows, psis = _collision_window_effects(
            baselines,
            candidates,
            split=split,
            datasets=datasets,
            losses=losses,
            seeds=seeds,
            horizon=args.horizon,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        window_rows.extend(windows)
        psi_rows.extend(psis)
        gamma_rows.extend(
            _collision_interactions(
                primary_deltas,
                split=split,
                losses=losses,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.bootstrap_seed,
            )
        )

    _write_csv(args.eval_root / "dataset_loss_effects.csv", effect_rows)
    _write_csv(args.eval_root / "contact_conditioned_effects.csv", contact_rows)
    _write_csv(args.eval_root / "collision_window_effects.csv", window_rows)
    _write_csv(args.eval_root / "pre_post_collision_effects.csv", psi_rows)
    _write_csv(args.eval_root / "collision_interactions.csv", gamma_rows)
    if args.selection_kind == "all_epochs":
        _plot_epoch_curves(
            all_epoch_rows,
            args.eval_root / "validation_position_mse_auc_by_epoch.png",
            datasets,
            losses,
        )
    _plot_effect_heatmap(
        effect_rows,
        args.eval_root / "validation_selected_position_mse_effects.png",
        "validation",
        datasets,
        losses,
    )
    if args.include_test:
        _plot_effect_heatmap(
            effect_rows,
            args.eval_root / "test_selected_position_mse_effects.png",
            "test",
            datasets,
            losses,
        )

    primary = [
        row for row in effect_rows if row["metric"] == "position_mse_auc"
    ]
    summary = {
        "selection_metric": "Position-MSE AUC over frames 10-99",
        "selection_split": "validation",
        "selection_kind": args.selection_kind,
        "datasets": datasets,
        "losses": losses,
        "run_seeds": seeds,
        "epochs": epochs,
        "bootstrap_samples": args.bootstrap_samples,
        "test_included": args.include_test,
        "successful_configurations": [
            {
                "split": row["split"],
                "dataset": row["dataset"],
                "loss": row["loss"],
                "delta": row["delta"],
                "ci95": [row["ci95_low"], row["ci95_high"]],
                "seeds_improved": row["seeds_improved"],
            }
            for row in primary
            if row.get("success")
        ],
    }
    _write_json(args.eval_root / "finetuning_summary.json", summary)
    (args.eval_root / "finetuning_summary.md").write_text(
        _summary_markdown(
            selected,
            effect_rows,
            gamma_rows,
            psi_rows,
            args.include_test,
            args.selection_kind,
        )
    )
    print(f"Wrote variable-difficulty finetuning summary to {args.eval_root}")


if __name__ == "__main__":
    main()
