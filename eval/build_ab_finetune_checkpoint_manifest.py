#!/usr/bin/env python3
"""Build a manifest of Stage-2 rollout-finetuned checkpoints to evaluate."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


DEFAULT_RUN_ROOT = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls"
)

CHECKPOINT_RE = re.compile(
    r"^stage2_rollout(?:_h(?P<horizon>\d+))?_(?P<kind>entry|best|last)\.pth$"
)
KIND_ORDER = {"entry": 0, "best": 1, "last": 2}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--sweep-root", type=Path, default=None)
    parser.add_argument("--cells", nargs="+", default=["A", "B"])
    parser.add_argument(
        "--stage-glob",
        action="append",
        default=[],
        help=(
            "Stage directory glob under <run-root>/<cell>/seed_0. "
            "Defaults to stage2_*from_best_lpips."
        ),
    )
    parser.add_argument("--write-manifest", type=Path, default=None)
    parser.add_argument("--write-tsv", type=Path, default=None)
    parser.add_argument("--print-tsv", action="store_true")
    return parser.parse_args()


def _loss_family(stage_name: str) -> str:
    if "latent_position_only_gentle" in stage_name:
        return "latent_position_only_gentle"
    if "latent" in stage_name:
        return "latent"
    if "frame" in stage_name:
        return "frame"
    return "unknown"


def _source_checkpoint(stage_name: str) -> str:
    marker = "_from_"
    if marker not in stage_name:
        return ""
    return stage_name.split(marker, 1)[1]


def _read_stage_hparams(path: Path) -> dict:
    try:
        with path.open() as handle:
            payload = json.load(handle)
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _checkpoint_meta(path: Path) -> dict:
    match = CHECKPOINT_RE.match(path.name)
    if not match:
        return {
            "checkpoint_horizon": None,
            "checkpoint_kind": "unknown",
            "is_horizon_checkpoint": False,
        }
    horizon = match.group("horizon")
    return {
        "checkpoint_horizon": int(horizon) if horizon is not None else None,
        "checkpoint_kind": match.group("kind"),
        "is_horizon_checkpoint": horizon is not None,
    }


def _safe_label(*parts: str) -> str:
    raw = "__".join(parts)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def _sort_key(entry: dict):
    horizon = entry["checkpoint_horizon"]
    return (
        entry["cell"],
        entry["stage"],
        -1 if horizon is None else horizon,
        KIND_ORDER.get(entry["checkpoint_kind"], 99),
        entry["checkpoint_name"],
    )


def build_manifest(run_root: Path, sweep_root: Path, cells: list[str], stage_globs: list[str]):
    stage_globs = stage_globs or ["stage2_*from_best_lpips"]
    entries = []
    for cell in cells:
        seed_dir = run_root / cell / "seed_0"
        if not seed_dir.is_dir():
            continue
        stages = []
        for pattern in stage_globs:
            stages.extend(path for path in seed_dir.glob(pattern) if path.is_dir())
        for stage_dir in sorted(set(stages)):
            hparams = stage_dir / "hparams.json"
            saves_dir = stage_dir / "saves"
            if not hparams.is_file() or not saves_dir.is_dir():
                continue
            stage_hparams = _read_stage_hparams(hparams)
            checkpoints = sorted(saves_dir.glob("stage2_rollout*.pth"))
            for checkpoint in checkpoints:
                meta = _checkpoint_meta(checkpoint)
                if meta["checkpoint_kind"] == "unknown":
                    continue
                label = _safe_label(cell, stage_dir.name, checkpoint.stem)
                entries.append(
                    {
                        "label": label,
                        "cell": cell,
                        "seed": 0,
                        "stage": stage_dir.name,
                        "stage_dir": str(stage_dir.resolve()),
                        "checkpoint_name": checkpoint.name,
                        "checkpoint_path": str(checkpoint.resolve()),
                        "output_dir": str((sweep_root / label).resolve()),
                        "loss_family": _loss_family(stage_dir.name),
                        "source_checkpoint": _source_checkpoint(stage_dir.name),
                        "stage2_loss_mode": stage_hparams.get("stage2_loss_mode", ""),
                        "stage2_train_modules": stage_hparams.get("stage2_train_modules", ""),
                        "stage2_rollout_horizons": stage_hparams.get("stage2_rollout_horizons", ""),
                        "stage2_require_factorized_position_prior": stage_hparams.get(
                            "stage2_require_factorized_position_prior",
                            "",
                        ),
                        "stage_has_horizon_checkpoints": "horizon_ckpt" in stage_dir.name,
                        **meta,
                    }
                )
    entries.sort(key=_sort_key)
    return {
        "schema_version": 1,
        "description": "Stage-2 rollout-finetuned checkpoint evaluation manifest",
        "run_root": str(run_root.resolve()),
        "sweep_root": str(sweep_root.resolve()),
        "cells": cells,
        "stage_globs": stage_globs,
        "num_entries": len(entries),
        "entries": entries,
    }


def write_tsv(path: Path, entries: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for entry in entries:
            handle.write(
                "\t".join(
                    [
                        entry["label"],
                        entry["cell"],
                        entry["stage"],
                        entry["checkpoint_name"],
                        entry["output_dir"],
                    ]
                )
                + "\n"
            )


def main():
    args = parse_args()
    run_root = args.run_root.resolve()
    sweep_root = (
        args.sweep_root.resolve()
        if args.sweep_root is not None
        else run_root / "rollout_eval_finetune_sweep"
    )
    manifest = build_manifest(run_root, sweep_root, args.cells, args.stage_glob)

    if args.write_manifest is not None:
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.write_manifest.open("w") as handle:
            json.dump(manifest, handle, indent=2)
    if args.write_tsv is not None:
        write_tsv(args.write_tsv, manifest["entries"])
    if args.print_tsv:
        for entry in manifest["entries"]:
            print(
                "\t".join(
                    [
                        entry["label"],
                        entry["cell"],
                        entry["stage"],
                        entry["checkpoint_name"],
                        entry["output_dir"],
                    ]
                )
            )
    if args.write_manifest is None and args.write_tsv is None and not args.print_tsv:
        json.dump(manifest, sys.stdout, indent=2)
        print()

    print(
        f"Found {manifest['num_entries']} checkpoints under {run_root}",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
