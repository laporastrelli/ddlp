#!/usr/bin/env python3
"""Validate lineage and paired initialization for trajectory-refiner runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from utils.trajectory_refinement import NATIVE_DELTA_PRIORS


def _load_json(path):
    with path.open() as handle:
        return json.load(handle)


def _state_equal(left, right):
    if left.keys() != right.keys():
        return False
    return all(torch.equal(left[key], right[key]) for key in left)


def validate(root, expected_runs=None):
    root = root.expanduser().resolve()
    hparams_paths = sorted(root.rglob("hparams.json"))
    if expected_runs is not None and len(hparams_paths) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} runs below {root}, found {len(hparams_paths)}"
        )
    if not hparams_paths:
        raise RuntimeError(f"No refiner runs found below {root}")

    errors = []
    paired = {}
    source_hashes = {}
    for hparams_path in hparams_paths:
        run = hparams_path.parent
        config = _load_json(hparams_path)
        prior_type = config.get("resolved_position_prior_type")
        if prior_type not in NATIVE_DELTA_PRIORS:
            errors.append(f"{run}: non-native-delta prior {prior_type!r}")
        if config.get("all_slots_refined") is not True:
            errors.append(f"{run}: all_slots_refined is not true")
        if config.get("active_slot_mask") is not None:
            errors.append(f"{run}: active_slot_mask must be null")
        mode = config.get("refiner_mode")
        horizon = int(config.get("refiner_horizon", -1))
        seed = int(config.get("refiner_run_seed", -1))
        model = run.relative_to(root).parts[0]
        source_hashes.setdefault(model, set()).add(config.get("prior_checkpoint_sha256"))
        tag = f"h{horizon:03d}"
        saves = run / "saves"
        required = [
            saves / f"refiner_{tag}_init.pth",
            saves / f"refiner_{tag}_best.pth",
            saves / f"refiner_{tag}_last.pth",
            *[
                saves / f"refiner_{tag}_epoch{epoch:03d}.pth"
                for epoch in range(int(config.get("refiner_num_epochs", 5)))
            ],
        ]
        for path in required:
            if not path.is_file():
                errors.append(f"{run}: missing {path.name}")
        init_path = saves / f"refiner_{tag}_init.pth"
        if init_path.is_file():
            payload = torch.load(str(init_path), map_location="cpu")
            if "model_state_dict" in payload:
                errors.append(f"{run}: checkpoint contains mutable DDLP weights")
            if payload.get("active_slot_mask") is not None:
                errors.append(f"{run}: checkpoint contains an active-slot mask")
            key = (model, horizon, seed)
            paired.setdefault(key, {})[mode] = payload["refiner_state_dict"]

    for model, hashes in source_hashes.items():
        if len(hashes) != 1 or None in hashes:
            errors.append(f"{model}: inconsistent source hashes {sorted(hashes)}")
    for key, modes in paired.items():
        if set(modes) == {"causal_one_shot", "bidirectional_one_shot"}:
            if not _state_equal(
                modes["causal_one_shot"], modes["bidirectional_one_shot"]
            ):
                errors.append(f"{key}: C/D initial state dictionaries differ")

    if errors:
        raise RuntimeError("Refiner validation failed:\n- " + "\n- ".join(errors))
    print(f"Validated {len(hparams_paths)} refiner runs below {root}")
    for model, hashes in sorted(source_hashes.items()):
        print(f"[ok] {model}: source SHA-256 {next(iter(hashes))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-runs", type=int)
    args = parser.parse_args()
    validate(args.output_root, args.expected_runs)


if __name__ == "__main__":
    main()
