#!/usr/bin/env python3
"""Validate resolved A-G configurations before launching training."""

import argparse
import json
from pathlib import Path


def _legacy_expected_slots(run):
    return (
        3
        if run["dataset"] == "balls" and run["cell"] == "G"
        else 6
        if run["dataset"] == "balls"
        else 2
        if run["cell"] == "G"
        else 4
    )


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
        expected_slots = int(run.get("slots", _legacy_expected_slots(run)))
        if config["n_kp_enc"] != expected_slots:
            raise ValueError(
                f"{key}: expected n_kp_enc={expected_slots}, "
                f"got {config['n_kp_enc']}"
            )
        if config.get("topk") != expected_slots:
            raise ValueError(
                f"{key}: expected topk={expected_slots}, "
                f"got {config.get('topk')}"
            )
        expected_loader = run.get("loader_ds", run["dataset"])
        if config.get("ds") != expected_loader:
            raise ValueError(
                f"{key}: expected ds={expected_loader}, "
                f"got {config.get('ds')}"
            )
        if "position_prior_type" in run:
            expected_prior = run["position_prior_type"]
            for prior_key in (
                "position_prior_type",
                "dynamics_prior_type",
                "resolved_position_prior_type",
            ):
                if config.get(prior_key) != expected_prior:
                    raise ValueError(
                        f"{key}: expected {prior_key}={expected_prior}, "
                        f"got {config.get(prior_key)}"
                    )
        if run.get("environment_enabled") is not None:
            if config.get("dynamics_environment_enabled") != run[
                "environment_enabled"
            ]:
                raise ValueError(
                    f"{key}: expected dynamics_environment_enabled="
                    f"{run['environment_enabled']}, got "
                    f"{config.get('dynamics_environment_enabled')}"
                )
        if config.get("dynamics_acceleration_bound_enabled", True):
            raise ValueError(
                f"{key}: acceleration bound must default to disabled"
            )
        if run["cell"] in {"E", "F", "G"}:
            if config.get("background_mode") != "burnin_mean":
                raise ValueError(f"{key}: future-leaking background mode")
    print(f"Validated {len(seen)} matrix runs")


if __name__ == "__main__":
    main()
