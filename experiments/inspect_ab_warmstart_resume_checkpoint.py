#!/usr/bin/env python3
"""Preflight a matrix config and its native full-state resume checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.full_resume import load_and_validate_native_full_resume_checkpoint


RESUME_CONTROL_KEYS = frozenset(
    {
        "canonical_config",
        "checkpoint_exclude_prefixes",
        "checkpoint_load_mode",
        "ignore_incompatible_checkpoint_shapes",
        "load_model",
        "pretrained_path",
        "reset_posterior_logvar_on_load",
        "resume_checkpoint",
        "run_initialization_mode",
        "source_diff_sha256",
        "source_revision",
    }
)


def inspect_resume_config(config_path):
    config_path = Path(config_path).expanduser().resolve()
    config = json.loads(config_path.read_text())
    output_dir = Path(config["output_dir"]).expanduser().resolve()
    checkpoint_path = output_dir / "saves" / "stage1_native_last.pth"
    hparams_path = output_dir / "hparams.json"
    if not hparams_path.is_file():
        raise FileNotFoundError(
            f"saved training hparams are missing: {hparams_path}"
        )
    hparams = json.loads(hparams_path.read_text())
    semantic_keys = (set(config) | set(hparams)).difference(
        RESUME_CONTROL_KEYS
    )
    changed = [
        key
        for key in sorted(semantic_keys)
        if config.get(key) != hparams.get(key)
    ]
    if changed:
        raise ValueError(
            "canonical config no longer matches the run being resumed; "
            f"different training keys: {changed}"
        )

    _, metadata = load_and_validate_native_full_resume_checkpoint(
        checkpoint_path
    )
    num_epochs = int(config["num_epochs"])
    if metadata["resume_epoch"] >= num_epochs:
        raise ValueError(
            f"{checkpoint_path} already completed configured training: "
            f"resume_epoch={metadata['resume_epoch']}, num_epochs={num_epochs}"
        )
    metadata.update(
        {
            "cell": config["experiment_cell"],
            "column": config["matrix_column"],
            "config": str(config_path),
            "num_epochs": num_epochs,
        }
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, action="append", required=True)
    parser.add_argument("--format", choices=("line", "json"), default="line")
    args = parser.parse_args()

    records = [inspect_resume_config(path) for path in args.config]
    if args.format == "json":
        print(json.dumps(records, indent=2, sort_keys=True))
        return
    for record in records:
        print(
            "[resume-checkpoint] "
            f"{record['column']}/{record['cell']} "
            f"saved_epoch={record['saved_epoch']} "
            f"resume_epoch={record['resume_epoch']} "
            f"iteration={record['iteration']} "
            f"optimizer_states={record['optimizer_state_entries']} "
            f"lr={record['optimizer_lrs']} "
            f"scheduler_last_epoch={record['scheduler_last_epoch']} "
            f"checkpoint={record['checkpoint']}"
        )


if __name__ == "__main__":
    main()
