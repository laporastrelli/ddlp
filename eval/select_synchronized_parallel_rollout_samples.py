#!/usr/bin/env python3
"""Select paired episodes that emphasize the synchronized B/G failure gap."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


COHORTS = (
    "easy_structured",
    "controlled_medium_speed3_tilted",
)
CELLS = (
    "A",
    "B",
    "G_v4_warmstart",
    "G_v4_warmstart_position_only_native_delta_prior",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--window", nargs=2, type=int, default=(10, 50))
    return parser.parse_args()


def _bundle_dir(eval_root, cohort, cell):
    candidates = (
        eval_root / "generated_h100" / cohort / cell,
        eval_root
        / "common_h100_updated"
        / "evaluations"
        / "generated_h100"
        / cohort
        / cell,
        eval_root / "generated_h960" / cohort / cell,
    )
    for candidate in candidates:
        if (candidate / "supervised_frame_episode_metrics.npz").is_file():
            return candidate
    raise FileNotFoundError(f"No episode metrics for {cohort}/{cell}")


def _load_metrics(eval_root, cohort, cell):
    cell_dir = _bundle_dir(eval_root, cohort, cell)
    frame = dict(
        np.load(cell_dir / "supervised_frame_episode_metrics.npz", allow_pickle=False)
    )
    state = dict(
        np.load(cell_dir / "supervised_state_episode_metrics.npz", allow_pickle=False)
    )
    frame_ids = np.asarray(frame["episode_indices"], dtype=np.int64)
    state_ids = np.asarray(state["episode_indices"], dtype=np.int64)
    if not np.array_equal(frame_ids, state_ids):
        raise ValueError(f"Frame/state episode ordering differs for {cohort}/{cell}")
    return {
        "episode_ids": frame_ids,
        "frame_mse": np.asarray(frame["mse"], dtype=np.float64),
        "position_mse": np.asarray(state["position_mse"], dtype=np.float64),
        "source_dir": str(cell_dir),
    }


def _robust_z(values):
    values = np.asarray(values, dtype=np.float64)
    center = np.nanmedian(values)
    scale = 1.4826 * np.nanmedian(np.abs(values - center))
    if not np.isfinite(scale) or scale < 1e-12:
        scale = np.nanstd(values)
    if not np.isfinite(scale) or scale < 1e-12:
        return np.zeros_like(values)
    return (values - center) / scale


def _read_removed_ids(eval_root, cohort):
    path = eval_root / "common_h100_augmented" / "paired_union_oob_filter_manifest.json"
    if not path.is_file():
        return set()
    with path.open() as handle:
        payload = json.load(handle)
    return {
        int(value)
        for value in payload["removed_episode_ids_by_cohort"].get(cohort, [])
    }


def _write_csv(path, rows):
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.k <= 0:
        raise ValueError("--k must be positive")
    start, stop = map(int, args.window)
    if not 0 <= start < stop:
        raise ValueError(f"Invalid selection window: {args.window}")

    eval_root = args.eval_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    provenance = {}

    for cohort in COHORTS:
        metrics = {
            cell: _load_metrics(eval_root, cohort, cell)
            for cell in CELLS
        }
        episode_ids = metrics[CELLS[0]]["episode_ids"]
        for cell in CELLS[1:]:
            if not np.array_equal(episode_ids, metrics[cell]["episode_ids"]):
                raise ValueError(f"Episode ordering differs for {cohort}/{cell}")

        frame_scores = {
            cell: np.nanmean(metrics[cell]["frame_mse"][:, start:stop], axis=1)
            for cell in CELLS
        }
        position_scores = {
            cell: np.nanmean(metrics[cell]["position_mse"][:, start:stop], axis=1)
            for cell in CELLS
        }
        frame_gap = 0.5 * (
            frame_scores["B"] + frame_scores["G_v4_warmstart"]
        ) - 0.5 * (
            frame_scores["A"]
            + frame_scores["G_v4_warmstart_position_only_native_delta_prior"]
        )
        position_gap = 0.5 * (
            position_scores["B"] + position_scores["G_v4_warmstart"]
        ) - 0.5 * (
            position_scores["A"]
            + position_scores["G_v4_warmstart_position_only_native_delta_prior"]
        )
        diagnostic_score = _robust_z(frame_gap) + _robust_z(position_gap)
        removed = _read_removed_ids(eval_root, cohort)
        eligible = np.asarray(
            [episode not in removed for episode in episode_ids],
            dtype=bool,
        )
        eligible_rows = np.flatnonzero(eligible)
        if eligible_rows.size < args.k:
            raise ValueError(
                f"Only {eligible_rows.size} eligible episodes for {cohort}, k={args.k}"
            )
        order = eligible_rows[np.argsort(diagnostic_score[eligible_rows])[::-1]]
        chosen = order[: args.k]
        chosen_ids = [int(episode_ids[index]) for index in chosen]

        manifest = {
            "cohort": cohort,
            "episode_ids": chosen_ids,
            "selection": "largest robust-normalized B/G minus A/G-absolute gap",
            "window": [start, stop],
            "excluded_oob_episode_ids": sorted(removed),
        }
        (output_dir / f"{cohort}_episode_ids.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        provenance[cohort] = {
            cell: metrics[cell]["source_dir"]
            for cell in CELLS
        }
        for rank, index in enumerate(chosen, start=1):
            rows.append(
                {
                    "cohort": cohort,
                    "rank": rank,
                    "episode_id": int(episode_ids[index]),
                    "diagnostic_score": float(diagnostic_score[index]),
                    "frame_gap": float(frame_gap[index]),
                    "position_gap_px2": float(position_gap[index]),
                    "selection_window_start": start,
                    "selection_window_stop_exclusive": stop,
                }
            )

    _write_csv(output_dir / "selected_episodes.csv", rows)
    (output_dir / "selection_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(f"Wrote {output_dir / 'selected_episodes.csv'}")
    for cohort in COHORTS:
        selected = [row["episode_id"] for row in rows if row["cohort"] == cohort]
        print(f"{cohort}: {selected}")


if __name__ == "__main__":
    main()
