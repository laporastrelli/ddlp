#!/usr/bin/env python3
"""Report every generated A/B parameter difference from its dataset-matched G reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def compare(config: dict, reference: dict) -> dict:
    config_keys = set(config)
    reference_keys = set(reference)
    shared = config_keys & reference_keys
    return {
        "changed_values": {
            key: {"G_v4_warmstart": reference[key], "generated": config[key]}
            for key in sorted(shared)
            if reference[key] != config[key]
        },
        "generated_only": {
            key: config[key] for key in sorted(config_keys - reference_keys)
        },
        "G_v4_warmstart_only": {
            key: reference[key] for key in sorted(reference_keys - config_keys)
        },
    }


def build_report(registry_path: Path) -> dict:
    registry = load_json(registry_path)
    runs = registry.get("runs", [])
    if len(runs) != 8:
        raise ValueError(f"expected eight generated configs, found {len(runs)}")

    comparisons = []
    for run in runs:
        config_path = Path(run["config"])
        config = load_json(config_path)
        reference_path = Path(config["g_config_reference"])
        reference = load_json(reference_path)
        differences = compare(config, reference)
        comparisons.append(
            {
                "column": run["column"],
                "dataset": run["dataset"],
                "k": int(run["k"]),
                "cell": run["cell"],
                "config": str(config_path),
                "G_v4_warmstart_reference": str(reference_path),
                "resource_profile": {
                    "accelerate_num_processes": int(
                        config["accelerate_num_processes"]
                    ),
                    "effective_per_process_batch_size": int(
                        config["effective_per_process_batch_size"]
                    ),
                    "gradient_accumulation_steps": int(
                        config["gradient_accumulation_steps"]
                    ),
                    "effective_global_batch_size": int(
                        config["effective_global_batch_size"]
                    ),
                },
                "difference_counts": {
                    key: len(value) for key, value in differences.items()
                },
                **differences,
            }
        )

    return {
        "schema_version": 1,
        "matrix_name": registry["matrix_name"],
        "comparison_definition": (
            "Exact top-level JSON parameter comparison against the "
            "dataset-matched originating G_v4_warmstart config."
        ),
        "configs": comparisons,
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=(
            repo
            / "configs"
            / "experiments"
            / "matrix_ab_ae_warmstart_2x4"
            / "run_registry.json"
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    registry_path = args.registry.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else registry_path.parent / "g_v4_parameter_differences.json"
    )
    report = build_report(registry_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(output_path)


if __name__ == "__main__":
    main()
