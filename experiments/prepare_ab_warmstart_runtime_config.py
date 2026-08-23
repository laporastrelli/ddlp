#!/usr/bin/env python3
"""Prepare an immutable fresh or full-resume runtime config for one matrix run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def prepare_runtime_config(
    canonical_config: Path,
    *,
    mode: str,
    runtime_root: Path,
    source_revision: str,
    source_diff_sha256: str,
    check_output_state: bool = True,
) -> Path:
    canonical_config = canonical_config.expanduser().resolve()
    runtime_root = runtime_root.expanduser().resolve()
    config = load_json(canonical_config)
    if mode not in {"fresh", "resume"}:
        raise ValueError("mode must be fresh or resume")
    if not source_revision or not source_diff_sha256:
        raise ValueError("training source revision and diff SHA-256 are required")

    output_dir = Path(config["output_dir"])
    last_checkpoint = output_dir / "saves" / "stage1_native_last.pth"
    if mode == "fresh":
        if config.get("checkpoint_load_mode") != "weights_only":
            raise ValueError("canonical fresh config must use weights_only")
        if not Path(config["pretrained_path"]).is_file():
            raise FileNotFoundError(config["pretrained_path"])
        if check_output_state and output_dir.exists():
            entries = list(output_dir.iterdir())
            if entries:
                raise FileExistsError(
                    f"fresh-run output collision at {output_dir}: "
                    f"{len(entries)} existing entries"
                )
        config["run_initialization_mode"] = "ae_weights_only"
        config["resume_checkpoint"] = None
    else:
        if not last_checkpoint.is_file() or last_checkpoint.stat().st_size == 0:
            raise FileNotFoundError(
                f"required complete-state checkpoint is missing or empty: "
                f"{last_checkpoint}"
            )
        config.update(
            {
                "load_model": True,
                "pretrained_path": str(last_checkpoint),
                "checkpoint_load_mode": "resume",
                "checkpoint_exclude_prefixes": [],
                "ignore_incompatible_checkpoint_shapes": False,
                "reset_posterior_logvar_on_load": False,
                "run_initialization_mode": "full_state_resume",
                "resume_checkpoint": str(last_checkpoint),
            }
        )

    config.update(
        {
            "canonical_config": str(canonical_config),
            "source_revision": source_revision,
            "source_diff_sha256": source_diff_sha256,
        }
    )
    runtime_path = (
        runtime_root
        / config["dataset_label"]
        / config["matrix_column"]
        / config["experiment_cell"]
        / f"seed_{int(config['seed'])}"
        / f"{mode}.json"
    )
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text(json.dumps(config, indent=2) + "\n")
    return runtime_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-config", type=Path, required=True)
    parser.add_argument("--mode", choices=["fresh", "resume"], required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--source-diff-sha256", required=True)
    parser.add_argument("--skip-output-state-check", action="store_true")
    args = parser.parse_args()
    path = prepare_runtime_config(
        args.canonical_config,
        mode=args.mode,
        runtime_root=args.runtime_root,
        source_revision=args.source_revision,
        source_diff_sha256=args.source_diff_sha256,
        check_output_state=not args.skip_output_state_check,
    )
    print(path)


if __name__ == "__main__":
    main()
