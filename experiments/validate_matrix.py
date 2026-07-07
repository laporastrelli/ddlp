#!/usr/bin/env python3
"""Validate resolved A-G configurations before launching training."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    seen = set()
    for run in registry["runs"]:
        config = json.loads(Path(run["config"]).read_text())
        key = (run["dataset"], run["cell"], run["seed"])
        if key in seen:
            raise ValueError(f"Duplicate matrix run: {key}")
        seen.add(key)
        expected_slots = (
            3
            if run["dataset"] == "balls" and run["cell"] == "G"
            else 6
            if run["dataset"] == "balls"
            else 2
            if run["cell"] == "G"
            else 4
        )
        if config["n_kp_enc"] != expected_slots:
            raise ValueError(
                f"{key}: expected n_kp_enc={expected_slots}, "
                f"got {config['n_kp_enc']}"
            )
        if config.get("dynamics_acceleration_bound_enabled", True):
            raise ValueError(
                f"{key}: acceleration bound must default to disabled"
            )
        if run["cell"] in {"E", "F", "G"}:
            if config.get("background_mode") != "burnin_mean":
                raise ValueError(f"{key}: future-leaking background mode")
    print(f"Validated {len(seen)} A-G runs")


if __name__ == "__main__":
    main()
