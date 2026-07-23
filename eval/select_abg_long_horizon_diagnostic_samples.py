#!/usr/bin/env python3
"""Select paired A/B/G long-horizon diagnostic episodes."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_EVAL_DIR = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls/"
    "rollout_eval_long_horizon_960"
)

DEFAULT_CELLS = ["A", "B", "G_v4_warmstart"]
G_CELL = "G_v4_warmstart"


SLOTS_12 = [
    ("global_median", "global", "median composite degradation case"),
    ("global_stable", "global", "globally stable/best case"),
    ("global_hard", "global", "globally hard case"),
    ("A_overlap", "A", "worst A late overlap"),
    ("A_kinetic_drift", "A", "worst A late kinetic drift"),
    ("A_missing", "A", "worst A late missing-component case"),
    ("B_fragmentation", "B", "worst B visual fragmentation"),
    ("B_freezing", "B", "worst B freezing/energy collapse"),
    ("B_foreground_growth", "B", "worst B foreground growth"),
    ("G_oob", G_CELL, "worst G out-of-bounds/wall issue"),
    ("G_missing", G_CELL, "worst G late missing/identity issue"),
    ("G_stable", G_CELL, "best G stable long-horizon case"),
]


KEY_METRICS = [
    "physics_overlap_rate_late",
    "physics_out_of_bounds_rate_late",
    "physics_speed_final_over_initial",
    "physics_kinetic_energy_final_over_initial",
    "physics_free_flight_acceleration_norm_late",
    "physics_free_flight_momentum_step_drift_late",
    "physics_free_flight_kinetic_step_drift_late",
    "frame_visible_component_count_mean_late",
    "frame_missing_component_rate_mean_late",
    "frame_extra_component_rate_mean_late",
    "frame_foreground_area_px_final_over_postcond",
    "frame_component_area_cv_final_over_postcond",
    "frame_edge_energy_final_over_postcond",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    parser.add_argument("--k", type=int, default=12, choices=[12])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to EVAL_DIR/diagnostic_samples_k12.",
    )
    return parser.parse_args()


def _read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Re-run the long-horizon evaluation with "
            "--save-episode-diagnostics before selecting samples."
        )
    with path.open() as handle:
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


def _to_float(value, default=math.nan):
    try:
        return float(value)
    except Exception:
        return default


def _finite(value, default=0.0):
    value = _to_float(value)
    return value if math.isfinite(value) else default


def _metric(row, name, default=0.0):
    return _finite(row.get(name), default)


def _robust_norm(values):
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    out = np.zeros_like(values, dtype=np.float64)
    if not finite.any():
        return out
    lo = np.nanpercentile(values[finite], 5)
    hi = np.nanpercentile(values[finite], 95)
    if not math.isfinite(lo) or not math.isfinite(hi) or abs(hi - lo) < 1.0e-12:
        hi = np.nanmax(values[finite])
        lo = np.nanmin(values[finite])
    if abs(hi - lo) < 1.0e-12:
        return out
    out[finite] = np.clip((values[finite] - lo) / (hi - lo), 0.0, 1.0)
    return out


def _badness_inputs(row):
    fg_growth = abs(math.log(max(_metric(row, "frame_foreground_area_px_final_over_postcond", 1.0), 1.0e-8)))
    speed_decay = max(0.0, 1.0 - _metric(row, "physics_speed_final_over_initial", 1.0))
    energy_decay = max(0.0, 1.0 - _metric(row, "physics_kinetic_energy_final_over_initial", 1.0))
    return {
        "kinetic_drift": _metric(row, "physics_free_flight_kinetic_step_drift_late"),
        "momentum_drift": _metric(row, "physics_free_flight_momentum_step_drift_late"),
        "overlap": _metric(row, "physics_overlap_rate_late"),
        "oob": _metric(row, "physics_out_of_bounds_rate_late"),
        "missing": _metric(row, "frame_missing_component_rate_mean_late"),
        "extra": _metric(row, "frame_extra_component_rate_mean_late"),
        "component_cv": _metric(row, "frame_component_area_cv_final_over_postcond"),
        "fg_growth": fg_growth,
        "speed_decay": speed_decay,
        "energy_decay": energy_decay,
    }


def _cell_composite(rows_by_cell):
    items = []
    for cell, by_episode in rows_by_cell.items():
        for episode, row in by_episode.items():
            values = _badness_inputs(row)
            items.append((cell, episode, values))
    keys = list(items[0][2]) if items else []
    norms = {}
    for key in keys:
        norms[key] = _robust_norm([values[key] for _, _, values in items])
    scores = {}
    for idx, (cell, episode, _values) in enumerate(items):
        score = float(np.mean([norms[key][idx] for key in keys])) if keys else 0.0
        scores[(cell, episode)] = score
    return scores


def _sort_episodes(rows_by_cell, cell, key_fn, reverse=True):
    candidates = []
    for episode, row in rows_by_cell[cell].items():
        score = float(key_fn(row))
        if math.isfinite(score):
            candidates.append((episode, score))
    candidates.sort(key=lambda item: (item[1], -item[0]), reverse=reverse)
    return candidates


def _pick_unique(candidates, used):
    for episode, score in candidates:
        if int(episode) not in used:
            return int(episode), float(score)
    if not candidates:
        raise RuntimeError("No candidates available for diagnostic slot")
    return int(candidates[0][0]), float(candidates[0][1])


def _episode_composites(cells, rows_by_cell, cell_scores):
    common = sorted(set.intersection(*(set(rows_by_cell[cell]) for cell in cells)))
    out = {}
    for episode in common:
        values = [cell_scores[(cell, episode)] for cell in cells]
        out[int(episode)] = float(np.mean(values))
    return out


def _selection_candidates(slot, cells, rows_by_cell, cell_scores, global_scores):
    if slot == "global_median":
        values = np.asarray(list(global_scores.values()), dtype=np.float64)
        median = float(np.nanmedian(values))
        return sorted(
            ((episode, -abs(score - median)) for episode, score in global_scores.items()),
            key=lambda item: (item[1], -item[0]),
            reverse=True,
        )
    if slot == "global_stable":
        return sorted(global_scores.items(), key=lambda item: (item[1], item[0]))
    if slot == "global_hard":
        return sorted(global_scores.items(), key=lambda item: (item[1], -item[0]), reverse=True)
    if slot == "A_overlap":
        return _sort_episodes(rows_by_cell, "A", lambda row: _metric(row, "physics_overlap_rate_late"))
    if slot == "A_kinetic_drift":
        return _sort_episodes(
            rows_by_cell,
            "A",
            lambda row: _metric(row, "physics_free_flight_kinetic_step_drift_late"),
        )
    if slot == "A_missing":
        return _sort_episodes(rows_by_cell, "A", lambda row: _metric(row, "frame_missing_component_rate_mean_late"))
    if slot == "B_fragmentation":
        return _sort_episodes(
            rows_by_cell,
            "B",
            lambda row: (
                _metric(row, "frame_extra_component_rate_mean_late")
                + max(0.0, _metric(row, "frame_visible_component_count_mean_late") - 3.0) / 3.0
                + 0.25 * _metric(row, "frame_component_area_cv_final_over_postcond")
            ),
        )
    if slot == "B_freezing":
        return _sort_episodes(
            rows_by_cell,
            "B",
            lambda row: 1.0 - _metric(row, "physics_speed_final_over_initial", 1.0),
        )
    if slot == "B_foreground_growth":
        return _sort_episodes(
            rows_by_cell,
            "B",
            lambda row: _metric(row, "frame_foreground_area_px_final_over_postcond", 1.0),
        )
    if slot == "G_oob":
        return _sort_episodes(rows_by_cell, G_CELL, lambda row: _metric(row, "physics_out_of_bounds_rate_late"))
    if slot == "G_missing":
        return _sort_episodes(rows_by_cell, G_CELL, lambda row: _metric(row, "frame_missing_component_rate_mean_late"))
    if slot == "G_stable":
        return sorted(
            ((episode, cell_scores[(G_CELL, episode)]) for episode in rows_by_cell[G_CELL]),
            key=lambda item: (item[1], item[0]),
        )
    raise KeyError(slot)


def _diagnostic_metric(slot):
    return {
        "global_median": "composite_degradation",
        "global_stable": "composite_degradation",
        "global_hard": "composite_degradation",
        "A_overlap": "physics_overlap_rate",
        "A_kinetic_drift": "physics_free_flight_kinetic_step_drift",
        "A_missing": "frame_missing_component_rate",
        "B_fragmentation": "frame_extra_component_rate",
        "B_freezing": "physics_speed",
        "B_foreground_growth": "frame_foreground_area_px",
        "G_oob": "physics_out_of_bounds_rate",
        "G_missing": "frame_missing_component_rate",
        "G_stable": "composite_degradation",
    }[slot]


def main():
    args = parse_args()
    eval_dir = args.eval_dir.resolve()
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else eval_dir / "diagnostic_samples_k12"
    ).resolve()
    cells = list(args.cells)
    if set(DEFAULT_CELLS) - set(cells):
        raise ValueError(f"This selector expects cells {DEFAULT_CELLS}; got {cells}")

    rows_by_cell = {}
    for cell in cells:
        rows = _read_csv(eval_dir / cell / "episode_diagnostics.csv")
        rows_by_cell[cell] = {int(row["episode_index"]): row for row in rows}

    cell_scores = _cell_composite(rows_by_cell)
    global_scores = _episode_composites(cells, rows_by_cell, cell_scores)
    used = set()
    selected = []
    for slot_index, (slot, selector_cell, description) in enumerate(SLOTS_12, start=1):
        candidates = _selection_candidates(slot, cells, rows_by_cell, cell_scores, global_scores)
        episode, score = _pick_unique(candidates, used)
        used.add(episode)
        selected.append(
            {
                "slot": slot_index,
                "episode_index": episode,
                "selection_reason": slot,
                "selector_cell": selector_cell,
                "description": description,
                "diagnostic_metric": _diagnostic_metric(slot),
                "selector_score": score,
                "global_composite_score": global_scores.get(episode, math.nan),
            }
        )

    paired_rows = []
    for entry in selected:
        episode = int(entry["episode_index"])
        for cell in cells:
            row = rows_by_cell[cell][episode]
            paired = {
                "slot": entry["slot"],
                "episode_index": episode,
                "selection_reason": entry["selection_reason"],
                "diagnostic_metric": entry["diagnostic_metric"],
                "cell": cell,
                "cell_composite_score": cell_scores[(cell, episode)],
            }
            for metric in KEY_METRICS:
                paired[metric] = row.get(metric, "")
            paired_rows.append(paired)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "selected_episodes.csv", selected)
    _write_csv(output_dir / "paired_metric_table.csv", paired_rows)
    with (output_dir / "selected_episodes.json").open("w") as handle:
        json.dump(selected, handle, indent=2, allow_nan=True)

    lines = [
        "# Long-Horizon Diagnostic Samples",
        "",
        "| slot | episode | reason | selector | metric | score |",
        "| ---: | ---: | --- | --- | --- | ---: |",
    ]
    for row in selected:
        lines.append(
            "| {slot} | {episode_index} | {selection_reason} | {selector_cell} | "
            "{diagnostic_metric} | {selector_score:.6g} |".format(**row)
        )
    lines.append("")
    lines.append("Each selected episode should be rendered for A, B, and G_v4_warmstart.")
    (output_dir / "selected_episodes.md").write_text("\n".join(lines) + "\n")

    print(f"Wrote {output_dir / 'selected_episodes.csv'}")
    print(f"Wrote {output_dir / 'paired_metric_table.csv'}")
    print(f"Wrote {output_dir / 'selected_episodes.md'}")


if __name__ == "__main__":
    main()
