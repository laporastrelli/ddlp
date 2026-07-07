#!/usr/bin/env python3
"""Generate explicit resume configs for selected existing A-G matrix cells."""

import argparse
import json
from copy import deepcopy
from pathlib import Path


def _load_json(path):
    return json.loads(Path(path).read_text())


def generate(
    *,
    repository,
    source_config_root,
    output_config_root,
    output_root,
    dataset,
    cells,
    seeds,
):
    repository = Path(repository).expanduser().resolve()
    source_config_root = Path(source_config_root).expanduser().resolve()
    output_config_root = Path(output_config_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()

    registry = {
        "description": "Resume configs for existing matrix_a_g Stage-1 runs.",
        "repository": str(repository),
        "runs": [],
    }

    for cell in cells:
        for seed in seeds:
            source_config = (
                source_config_root / dataset / cell / f"seed_{seed}.json"
            )
            if not source_config.exists():
                raise FileNotFoundError(source_config)

            stage1_dir = output_root / dataset / cell / f"seed_{seed}" / "stage1"
            checkpoint = stage1_dir / "saves" / "stage1_native_last.pth"
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"Cannot resume {dataset}/{cell}/seed_{seed}: "
                    f"missing {checkpoint}"
                )

            config = deepcopy(_load_json(source_config))
            config.update(
                {
                    "load_model": True,
                    "pretrained_path": str(checkpoint),
                    "checkpoint_load_mode": "resume",
                    "output_dir": str(stage1_dir),
                    "resume_from_matrix_cell": cell,
                    "resume_from_matrix_seed": int(seed),
                }
            )

            config_path = (
                output_config_root / dataset / cell / f"seed_{seed}.json"
            )
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2) + "\n")

            registry["runs"].append(
                {
                    "dataset": dataset,
                    "cell": cell,
                    "seed": int(seed),
                    "config": str(config_path),
                    "stage1_dir": str(stage1_dir),
                    "stage1_checkpoint": str(checkpoint),
                    "stage2_dir": str(
                        output_root / dataset / cell / f"seed_{seed}" / "stage2"
                    ),
                    "stage2_checkpoint": str(
                        output_root
                        / dataset
                        / cell
                        / f"seed_{seed}"
                        / "stage2"
                        / "saves"
                        / "stage2_rollout_best.pth"
                    ),
                }
            )

    output_config_root.mkdir(parents=True, exist_ok=True)
    registry_path = output_config_root / "run_registry.json"
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(registry_path)
    return registry_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--source-config-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "configs/experiments/matrix_a_g"
        ),
    )
    parser.add_argument(
        "--output-config-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/"
            "configs/experiments/matrix_a_g_resume"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g"
        ),
    )
    parser.add_argument("--dataset", default="balls", choices=["balls", "twobody"])
    parser.add_argument("--cells", nargs="+", default=["A", "B"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()

    generate(
        repository=args.repository,
        source_config_root=args.source_config_root,
        output_config_root=args.output_config_root,
        output_root=args.output_root,
        dataset=args.dataset,
        cells=args.cells,
        seeds=args.seeds,
    )


if __name__ == "__main__":
    main()
