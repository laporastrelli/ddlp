#!/usr/bin/env python3
"""Hard-gate replay validation for the BALLS_INTERACTION simulator adapter."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.balls_interaction_simulator import (
    BallsInteractionSimulator,
    DEFAULT_GSWM_ROOT,
    overlap_signature,
)


DEFAULT_DATASET_ROOT = Path("/data2/users/lr4617/ddlp/data/BALLS_INTERACTION")
DEFAULT_OUTPUT_DIR = Path(
    "outputs/matrix_a_g/balls/perturbation_amplification/"
    "simulator_replay_validation"
)
DEFAULT_ANCHORS = "0,10,20,30,40,50,60,70,80,90"


def _parse_int_list(value: str) -> list[int]:
    values = []
    for piece in str(value).split(","):
        piece = piece.strip()
        if piece:
            values.append(int(piece))
    if not values:
        raise ValueError(f"Expected a comma-separated integer list, got {value!r}")
    return values


def _split_name(value: str) -> str:
    value = str(value).strip().lower()
    if value == "valid":
        return "val"
    if value not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split {value!r}")
    return value


def _normalized_frame_mse(a: np.ndarray, b: np.ndarray) -> float:
    diff = (a.astype(np.float64) - b.astype(np.float64)) / 255.0
    return float(np.mean(diff * diff))


def _frame_max_abs(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def _episode_indices(
    *,
    num_episodes: int,
    episodes: str | None,
    max_episodes: int | None,
) -> list[int]:
    if episodes:
        indices = _parse_int_list(episodes)
    else:
        indices = list(range(num_episodes))
    if max_episodes is not None:
        indices = indices[: int(max_episodes)]
    bad = [idx for idx in indices if idx < 0 or idx >= num_episodes]
    if bad:
        raise ValueError(
            f"Episode indices out of range for {num_episodes} episodes: {bad}"
        )
    return indices


def _validate_one(
    *,
    simulator: BallsInteractionSimulator,
    handle: h5py.File,
    split: str,
    episode: int,
    anchor: int,
    tolerances: dict[str, float],
) -> dict[str, object]:
    num_frames_total = int(handle["imgs"].shape[1])
    if anchor < 0 or anchor >= num_frames_total:
        raise ValueError(
            f"anchor={anchor} outside split length {num_frames_total}"
        )
    stop = num_frames_total
    num_steps = stop - anchor

    gt_positions = handle["positions"][episode, anchor:stop]
    gt_velocities = handle["velocities"][episode, anchor:stop]
    gt_sizes = handle["sizes"][episode, anchor:stop]
    gt_masses = handle["masses"][episode, anchor:stop]
    gt_colors = handle["colors"][episode, anchor:stop]
    gt_shapes = handle["shapes"][episode, anchor:stop]
    gt_layers = handle["layers"][episode, anchor:stop]
    gt_present = handle["present"][episode, anchor:stop]
    gt_frames = handle["imgs"][episode, anchor:stop]

    sim = simulator.simulate_from_state(
        gt_positions[0],
        gt_velocities[0],
        gt_sizes,
        gt_masses,
        gt_colors,
        gt_shapes,
        num_steps=num_steps,
        layers=gt_layers,
        present=gt_present,
        render=True,
    )

    sim_overlap = overlap_signature(
        sim["positions"],
        sim["sizes"],
        sim["shapes"],
        sim["layers"],
        sim["present"],
    )
    gt_overlap = overlap_signature(
        gt_positions,
        gt_sizes,
        gt_shapes,
        gt_layers,
        gt_present,
    )
    overlap_mismatch_count = int(np.not_equal(sim_overlap, gt_overlap).sum())

    row = {
        "split": split,
        "episode": int(episode),
        "anchor": int(anchor),
        "num_frames": int(num_steps),
        "position_mse": _mse(sim["positions"], gt_positions),
        "position_max_abs_px": _max_abs(sim["positions"], gt_positions),
        "velocity_mse": _mse(sim["velocities"], gt_velocities),
        "velocity_max_abs_px": _max_abs(sim["velocities"], gt_velocities),
        "frame_mse_normalized": _normalized_frame_mse(
            sim["frames"],
            gt_frames,
        ),
        "frame_max_abs_uint8": _frame_max_abs(sim["frames"], gt_frames),
        "overlap_mismatch_count": overlap_mismatch_count,
        "overlap_mismatch_rate": float(
            overlap_mismatch_count / max(1, sim_overlap.size)
        ),
    }
    row["passed"] = bool(
        row["position_max_abs_px"] <= tolerances["position_max_abs_px"]
        and row["velocity_max_abs_px"] <= tolerances["velocity_max_abs_px"]
        and row["frame_mse_normalized"] <= tolerances["frame_mse_normalized"]
        and row["frame_max_abs_uint8"] <= tolerances["frame_max_abs_uint8"]
        and row["overlap_mismatch_count"] == 0
    )
    return row


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No validation rows to write")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(
    *,
    rows: list[dict[str, object]],
    args: argparse.Namespace,
    tolerances: dict[str, float],
) -> dict[str, object]:
    metric_keys = [
        "position_mse",
        "position_max_abs_px",
        "velocity_mse",
        "velocity_max_abs_px",
        "frame_mse_normalized",
        "frame_max_abs_uint8",
        "overlap_mismatch_count",
        "overlap_mismatch_rate",
    ]
    summary = {
        "dataset_root": str(args.dataset_root),
        "gswm_root": str(args.gswm_root),
        "splits": [_split_name(split) for split in args.splits],
        "anchors": _parse_int_list(args.anchors),
        "episodes_arg": args.episodes,
        "max_episodes": args.max_episodes,
        "tolerances": tolerances,
        "num_rows": len(rows),
        "num_failed": int(sum(not bool(row["passed"]) for row in rows)),
        "passed": bool(all(bool(row["passed"]) for row in rows)),
        "metrics": {},
    }
    for key in metric_keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        summary["metrics"][key] = {
            "max": float(values.max()),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
        }
    return summary


def _write_markdown(path: Path, summary: dict[str, object]) -> None:
    metrics = summary["metrics"]
    lines = [
        "# BALLS_INTERACTION Simulator Replay Validation",
        "",
        f"Passed: `{summary['passed']}`",
        f"Rows: `{summary['num_rows']}`",
        f"Failed rows: `{summary['num_failed']}`",
        "",
        "## Max Metrics",
        "",
        "| Metric | Max | Mean | Median |",
        "|---|---:|---:|---:|",
    ]
    for key, stats in metrics.items():
        lines.append(
            f"| `{key}` | {stats['max']:.12g} | "
            f"{stats['mean']:.12g} | {stats['median']:.12g} |"
        )
    lines.extend(
        [
            "",
            "## Tolerances",
            "",
            "```json",
            json.dumps(summary["tolerances"], indent=2),
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
    )
    parser.add_argument(
        "--gswm-root",
        type=Path,
        default=DEFAULT_GSWM_ROOT,
        help="Cloned G-SWM repo root containing scripts/dataset_balls/shapes.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        help="Dataset splits to validate. 'valid' is accepted as alias for val.",
    )
    parser.add_argument(
        "--anchors",
        default=DEFAULT_ANCHORS,
        help="Comma-separated anchor timesteps. Each replay covers h..99.",
    )
    parser.add_argument(
        "--episodes",
        default=None,
        help="Optional comma-separated episode indices. Defaults to all.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap after --episodes/default ordering, useful for smoke runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--position-tol", type=float, default=1.0e-6)
    parser.add_argument("--velocity-tol", type=float, default=1.0e-6)
    parser.add_argument("--frame-mse-tol", type=float, default=1.0e-8)
    parser.add_argument("--frame-max-abs-tol", type=float, default=0.0)
    args = parser.parse_args()

    dataset_root = args.dataset_root.expanduser().resolve()
    gswm_root = args.gswm_root.expanduser().resolve()
    shape_dir = gswm_root / "scripts" / "dataset_balls" / "shapes"
    output_dir = args.output_dir.expanduser().resolve()

    tolerances = {
        "position_max_abs_px": float(args.position_tol),
        "velocity_max_abs_px": float(args.velocity_tol),
        "frame_mse_normalized": float(args.frame_mse_tol),
        "frame_max_abs_uint8": float(args.frame_max_abs_tol),
    }
    simulator = BallsInteractionSimulator(shape_dir=shape_dir)

    anchors = _parse_int_list(args.anchors)
    rows: list[dict[str, object]] = []
    for split_arg in args.splits:
        split = _split_name(split_arg)
        path = dataset_root / f"{split}.hdf5"
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as handle:
            num_episodes = int(handle["imgs"].shape[0])
            episodes = _episode_indices(
                num_episodes=num_episodes,
                episodes=args.episodes,
                max_episodes=args.max_episodes,
            )
            for episode in episodes:
                for anchor in anchors:
                    rows.append(
                        _validate_one(
                            simulator=simulator,
                            handle=handle,
                            split=split,
                            episode=episode,
                            anchor=anchor,
                            tolerances=tolerances,
                        )
                    )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "simulator_replay_validation.csv"
    json_path = output_dir / "simulator_replay_validation_summary.json"
    md_path = output_dir / "simulator_replay_validation_summary.md"

    _write_csv(csv_path, rows)
    summary = _summarize(
        rows=rows,
        args=argparse.Namespace(
            **{
                **vars(args),
                "dataset_root": dataset_root,
                "gswm_root": gswm_root,
            }
        ),
        tolerances=tolerances,
    )
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    _write_markdown(md_path, summary)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(
        "Replay validation passed"
        if summary["passed"]
        else "Replay validation FAILED"
    )
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
