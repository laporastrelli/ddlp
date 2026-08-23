#!/usr/bin/env python3
"""Build a manifest of Stage-2 rollout-finetuned checkpoints to evaluate."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


DEFAULT_RUN_ROOT = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls"
)

CHECKPOINT_RE = re.compile(
    r"^stage2_rollout(?:_h(?P<horizon>\d+))?_"
    r"(?:(?P<kind>init|entry|best|last)|epoch(?P<epoch>\d+))\.pth$"
)
KIND_ORDER = {"init": 0, "entry": 1, "epoch": 2, "best": 3, "last": 4}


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
    parser.add_argument(
        "--hash-checkpoints",
        action="store_true",
        help="Record the SHA-256 of every discovered checkpoint.",
    )
    parser.add_argument(
        "--checkpoint-kinds",
        nargs="+",
        choices=sorted(KIND_ORDER),
        default=None,
        help=(
            "Only include these checkpoint kinds. Defaults to all kinds; "
            "for example: --checkpoint-kinds init best."
        ),
    )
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
            "checkpoint_epoch_index": None,
            "is_horizon_checkpoint": False,
        }
    horizon = match.group("horizon")
    epoch = match.group("epoch")
    return {
        "checkpoint_horizon": int(horizon) if horizon is not None else None,
        "checkpoint_kind": match.group("kind") or "epoch",
        "checkpoint_epoch_index": int(epoch) if epoch is not None else None,
        "is_horizon_checkpoint": horizon is not None,
    }


def _sha256_file(path: Path, chunk_size=8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _safe_label(*parts: str) -> str:
    raw = "__".join(parts)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def _sort_key(entry: dict):
    horizon = entry["checkpoint_horizon"]
    epoch = entry.get("checkpoint_epoch_index")
    return (
        entry["cell"],
        entry["stage"],
        -1 if horizon is None else horizon,
        KIND_ORDER.get(entry["checkpoint_kind"], 99),
        -1 if epoch is None else epoch,
        entry["checkpoint_name"],
    )


def build_manifest(
    run_root: Path,
    sweep_root: Path,
    cells: list[str],
    stage_globs: list[str],
    *,
    hash_checkpoints: bool = False,
    checkpoint_kinds: list[str] | None = None,
):
    stage_globs = stage_globs or ["stage2_*from_best_lpips"]
    selected_kinds = (
        set(checkpoint_kinds)
        if checkpoint_kinds is not None
        else set(KIND_ORDER)
    )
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
            stage_relative = stage_dir.relative_to(seed_dir).as_posix()
            checkpoints = sorted(saves_dir.glob("stage2_rollout*.pth"))
            for checkpoint in checkpoints:
                meta = _checkpoint_meta(checkpoint)
                if meta["checkpoint_kind"] == "unknown":
                    continue
                if meta["checkpoint_kind"] not in selected_kinds:
                    continue
                label = _safe_label(cell, stage_relative, checkpoint.stem)
                entries.append(
                    {
                        "label": label,
                        "cell": cell,
                        "seed": 0,
                        "stage": stage_relative,
                        "stage_dir": str(stage_dir.resolve()),
                        "checkpoint_name": checkpoint.name,
                        "checkpoint_path": str(checkpoint.resolve()),
                        "checkpoint_sha256": (
                            _sha256_file(checkpoint)
                            if hash_checkpoints
                            else ""
                        ),
                        "output_dir": str((sweep_root / label).resolve()),
                        "loss_family": _loss_family(stage_relative),
                        "source_checkpoint": stage_hparams.get(
                            "stage2_source_checkpoint_original",
                            _source_checkpoint(stage_relative),
                        ),
                        "source_checkpoint_sha256": stage_hparams.get(
                            "stage2_source_checkpoint_sha256",
                            "",
                        ),
                        "stage2_loss_mode": stage_hparams.get("stage2_loss_mode", ""),
                        "stage2_train_modules": stage_hparams.get("stage2_train_modules", ""),
                        "stage2_rollout_horizons": stage_hparams.get("stage2_rollout_horizons", ""),
                        "stage2_lr": stage_hparams.get(
                            "stage2_lr",
                            stage_hparams.get("lr", ""),
                        ),
                        "stage2_run_seed": stage_hparams.get(
                            "stage2_run_seed",
                            stage_hparams.get("seed", ""),
                        ),
                        "stage2_require_factorized_position_prior": stage_hparams.get(
                            "stage2_require_factorized_position_prior",
                            "",
                        ),
                        "stage_has_horizon_checkpoints": bool(
                            meta["is_horizon_checkpoint"]
                        ),
                        **meta,
                    }
                )
    entries.sort(key=_sort_key)
    return {
        "schema_version": 2,
        "description": "Stage-2 rollout-finetuned checkpoint evaluation manifest",
        "run_root": str(run_root.resolve()),
        "sweep_root": str(sweep_root.resolve()),
        "cells": cells,
        "stage_globs": stage_globs,
        "checkpoint_kinds": sorted(
            selected_kinds,
            key=lambda kind: KIND_ORDER[kind],
        ),
        "hash_checkpoints": bool(hash_checkpoints),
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
    manifest = build_manifest(
        run_root,
        sweep_root,
        args.cells,
        args.stage_glob,
        hash_checkpoints=args.hash_checkpoints,
        checkpoint_kinds=args.checkpoint_kinds,
    )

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
