#!/usr/bin/env python3
"""Replay BALLS_INTERACTION and create exact collision-timing cohorts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.balls_interaction_simulator import BallsInteractionSimulator  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replay-atol", type=float, default=1.0e-9)
    parser.add_argument("--expected-episodes", type=int, default=200)
    parser.add_argument("--expected-not-delayed", type=int, default=160)
    parser.add_argument("--expected-delayed", type=int, default=40)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def _manifest(name, episode_ids, *, split_path, first_collision_frames, rule):
    episode_ids = np.asarray(episode_ids, dtype=np.int64)
    selected_first = np.asarray(first_collision_frames)[episode_ids]
    return {
        "cohort": name,
        "source_split": str(split_path),
        "selection_rule": rule,
        "total_source_episodes": int(len(first_collision_frames)),
        "num_episodes": int(len(episode_ids)),
        "episode_ids": episode_ids.tolist(),
        "first_collision_frame_min": int(selected_first.min()),
        "first_collision_frame_median": float(np.median(selected_first)),
        "first_collision_frame_max": int(selected_first.max()),
    }


def main():
    args = parse_args()
    split_path = (args.dataset_root / f"{args.split}.hdf5").resolve()
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = args.output_dir / "original_test_collision_events.npz"
    manifests = {
        "not_delayed": args.output_dir / "original_test_not_delayed_le10.json",
        "delayed": args.output_dir / "original_test_delayed_11_30.json",
    }
    outputs = [sidecar_path, *manifests.values()]
    existing = [path for path in outputs if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Outputs already exist; pass --overwrite: {existing[0]}"
        )

    simulator = BallsInteractionSimulator()
    with h5py.File(split_path, "r") as handle:
        episodes, horizon, objects = handle["positions"].shape[:3]
        if int(episodes) != int(args.expected_episodes):
            raise ValueError(
                f"Expected {args.expected_episodes} episodes, found {episodes}"
            )
        pair_events = np.zeros((episodes, horizon - 1, objects, objects), dtype=bool)
        object_events = np.zeros((episodes, horizon - 1, objects), dtype=bool)
        wall_events = np.zeros((episodes, horizon - 1, objects), dtype=bool)
        first_collision = np.full(episodes, -1, dtype=np.int16)
        replay_position_max_abs = np.zeros(episodes, dtype=np.float64)
        replay_velocity_max_abs = np.zeros(episodes, dtype=np.float64)

        for episode in range(episodes):
            simulation = simulator.simulate_from_state(
                handle["positions"][episode, 0],
                handle["velocities"][episode, 0],
                handle["sizes"][episode],
                handle["masses"][episode],
                handle["colors"][episode],
                handle["shapes"][episode],
                num_steps=horizon,
                layers=handle["layers"][episode],
                present=handle["present"][episode],
                render=False,
                return_events=True,
            )
            replay_position_max_abs[episode] = np.max(
                np.abs(simulation["positions"] - handle["positions"][episode])
            )
            replay_velocity_max_abs[episode] = np.max(
                np.abs(simulation["velocities"] - handle["velocities"][episode])
            )
            pair_events[episode] = simulation["object_collision_substeps"].any(axis=1)
            object_events[episode] = simulation["object_collision_by_transition"]
            wall_events[episode] = simulation["wall_bounce_by_transition"]
            event_indices = np.flatnonzero(pair_events[episode].any(axis=(1, 2)))
            if event_indices.size:
                first_collision[episode] = int(event_indices[0] + 1)

    max_position_error = float(replay_position_max_abs.max())
    max_velocity_error = float(replay_velocity_max_abs.max())
    if max(max_position_error, max_velocity_error) > float(args.replay_atol):
        raise RuntimeError(
            "Exact simulator replay failed: "
            f"position max abs={max_position_error:.3e}, "
            f"velocity max abs={max_velocity_error:.3e}, "
            f"tolerance={args.replay_atol:.3e}"
        )

    not_delayed = np.flatnonzero((first_collision >= 1) & (first_collision <= 10))
    delayed = np.flatnonzero((first_collision >= 11) & (first_collision <= 30))
    if len(not_delayed) != int(args.expected_not_delayed):
        raise RuntimeError(
            f"Expected {args.expected_not_delayed} <=10 episodes, found {len(not_delayed)}"
        )
    if len(delayed) != int(args.expected_delayed):
        raise RuntimeError(
            f"Expected {args.expected_delayed} 11-30 episodes, found {len(delayed)}"
        )
    if set(not_delayed.tolist()) & set(delayed.tolist()):
        raise RuntimeError("Original-test cohorts overlap")
    if sorted([*not_delayed.tolist(), *delayed.tolist()]) != list(range(episodes)):
        raise RuntimeError("Original-test cohorts are not an exhaustive partition")

    np.savez_compressed(
        sidecar_path,
        episode_indices=np.arange(episodes, dtype=np.int64),
        first_object_collision_frame=first_collision,
        object_collision_pair_by_transition=pair_events,
        object_collision_by_transition=object_events,
        wall_bounce_by_transition=wall_events,
        replay_position_max_abs=replay_position_max_abs,
        replay_velocity_max_abs=replay_velocity_max_abs,
    )
    _write_json(
        manifests["not_delayed"],
        _manifest(
            "original_test_not_delayed_le10",
            not_delayed,
            split_path=split_path,
            first_collision_frames=first_collision,
            rule="1 <= first ball-ball collision frame <= 10",
        ),
    )
    _write_json(
        manifests["delayed"],
        _manifest(
            "original_test_delayed_11_30",
            delayed,
            split_path=split_path,
            first_collision_frames=first_collision,
            rule="11 <= first ball-ball collision frame <= 30",
        ),
    )
    _write_json(
        args.output_dir / "original_test_collision_cohort_summary.json",
        {
            "source_split": str(split_path),
            "episodes": int(episodes),
            "horizon": int(horizon),
            "not_delayed_le10": int(len(not_delayed)),
            "delayed_11_30": int(len(delayed)),
            "replay_position_max_abs": max_position_error,
            "replay_velocity_max_abs": max_velocity_error,
            "replay_tolerance": float(args.replay_atol),
        },
    )
    print(f"Wrote collision sidecar and 160/40 manifests to {args.output_dir}")


if __name__ == "__main__":
    main()
