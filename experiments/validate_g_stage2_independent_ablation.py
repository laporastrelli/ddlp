#!/usr/bin/env python3
"""Validate provenance and checkpoint invariants for independent Stage-2 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


def _read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def _sha256_file(path: Path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _model_state(payload):
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    return payload


def _assert_equal_model_states(source_path: Path, init_path: Path):
    source = _model_state(torch.load(str(source_path), map_location="cpu"))
    initial = _model_state(torch.load(str(init_path), map_location="cpu"))
    if source.keys() != initial.keys():
        raise AssertionError("source/init model-state keys differ")
    for name in source:
        if not torch.equal(source[name], initial[name]):
            raise AssertionError(f"source/init tensor differs: {name}")


def _validate_run(run_dir: Path, check_state_equality: bool):
    errors = []
    hparams = _read_json(run_dir / "hparams.json")
    metrics_path = run_dir / "rollout_training_metrics.json"
    if not metrics_path.is_file():
        return ["missing rollout_training_metrics.json"], {}
    history = _read_json(metrics_path)
    horizons = [int(value) for value in hparams["stage2_rollout_horizons"]]
    if len(horizons) != 1:
        errors.append(f"expected one horizon, got {horizons}")
        return errors, {}
    horizon = horizons[0]
    tag = f"h{horizon:03d}"
    saves = run_dir / "saves"
    source = run_dir / "source" / "source_stage1.pth"
    source_manifest_path = run_dir / "source" / "source_manifest.json"
    expected_sha = hparams.get("stage2_source_checkpoint_sha256")

    if hparams.get("stage2_train_modules") != "position_only":
        errors.append("stage2_train_modules is not position_only")
    if not hparams.get("stage2_require_single_horizon"):
        errors.append("stage2_require_single_horizon is false")
    if not hparams.get("stage2_validate_before_training"):
        errors.append("stage2_validate_before_training is false")
    if not hparams.get("stage2_save_every_epoch"):
        errors.append("stage2_save_every_epoch is false")
    if not hparams.get("stage2_require_fresh_optimizer"):
        errors.append("stage2_require_fresh_optimizer is false")
    if hparams.get("stage2_resume_checkpoint"):
        errors.append("unexpected Stage-2 resume checkpoint")
    if (saves / "stage2_rollout_best.pth").exists():
        errors.append("unexpected cross-horizon stage2_rollout_best.pth")
    if (saves / "stage2_rollout_last.pth").exists():
        errors.append("unexpected generic stage2_rollout_last.pth")

    if not source.is_file():
        errors.append("missing run-local source snapshot")
    elif expected_sha and _sha256_file(source) != expected_sha:
        errors.append("run-local source snapshot SHA-256 mismatch")
    if not source_manifest_path.is_file():
        errors.append("missing source_manifest.json")

    init_path = saves / f"stage2_rollout_{tag}_init.pth"
    best_path = saves / f"stage2_rollout_{tag}_best.pth"
    last_path = saves / f"stage2_rollout_{tag}_last.pth"
    for path in (init_path, best_path, last_path):
        if not path.is_file():
            errors.append(f"missing {path.name}")

    expected_lr = float(hparams["stage2_lr"])
    expected_epochs = int(hparams["stage2_num_epochs"])
    for epoch in range(expected_epochs):
        path = saves / f"stage2_rollout_{tag}_epoch{epoch:03d}.pth"
        if not path.is_file():
            errors.append(f"missing {path.name}")

    if not history:
        errors.append("empty rollout training history")
    else:
        initial = history[0]
        if initial.get("epoch") != -1:
            errors.append("first history record is not the pre-update epoch")
        if initial.get("checkpoint_kind") != "init":
            errors.append("first history record is not checkpoint_kind=init")
        if float(initial.get("update_norm", math.nan)) != 0.0:
            errors.append("initial update_norm is not zero")
        for item in history:
            if item.get("source_checkpoint_sha256") != expected_sha:
                errors.append(
                    f"source hash mismatch in history epoch {item.get('epoch')}"
                )
            if not math.isclose(
                float(item.get("learning_rate", math.nan)),
                expected_lr,
                rel_tol=0.0,
                abs_tol=1e-15,
            ):
                errors.append(
                    f"learning-rate mismatch in history epoch {item.get('epoch')}"
                )

    if (
        check_state_equality
        and source.is_file()
        and init_path.is_file()
    ):
        try:
            _assert_equal_model_states(source, init_path)
        except AssertionError as exc:
            errors.append(str(exc))

    return errors, {
        "source_sha256": expected_sha,
        "horizon": horizon,
        "initial_validation": (
            history[0].get("validation_rollout_loss")
            if history
            else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--check-state-equality",
        action="store_true",
        help="Load every source/init pair and require tensor-wise equality.",
    )
    args = parser.parse_args()

    output_root = args.output_root.expanduser().resolve()
    run_dirs = sorted(
        path.parent
        for path in output_root.glob("**/hparams.json")
        if "stage2_independent_ablation" in path.as_posix()
        or output_root.name == "stage2_independent_ablation"
    )
    if not run_dirs:
        raise SystemExit(f"No independent Stage-2 runs found under {output_root}")

    failures = []
    source_hashes = set()
    initial_validation_by_horizon = {}
    for run_dir in run_dirs:
        errors, details = _validate_run(
            run_dir,
            check_state_equality=args.check_state_equality,
        )
        source_hash = details.get("source_sha256")
        if source_hash:
            source_hashes.add(source_hash)
        horizon = details.get("horizon")
        initial_validation = details.get("initial_validation")
        if horizon is not None and initial_validation is not None:
            initial_validation_by_horizon.setdefault(horizon, []).append(
                (run_dir, float(initial_validation))
            )
        if errors:
            failures.append((run_dir, errors))
            print(f"[failed] {run_dir}")
            for error in errors:
                print(f"  {error}")
        else:
            print(f"[ok] {run_dir}")

    suite_errors = []
    if len(source_hashes) != 1:
        suite_errors.append(
            f"expected one shared source hash, found {len(source_hashes)}"
        )
    for horizon, values in initial_validation_by_horizon.items():
        reference = values[0][1]
        mismatches = [
            (run_dir, value)
            for run_dir, value in values[1:]
            if not math.isclose(
                value,
                reference,
                rel_tol=0.0,
                abs_tol=1e-8,
            )
        ]
        if mismatches:
            suite_errors.append(
                "initial validation differs across learning-rate "
                f"runs for horizon {horizon}: "
                f"reference={reference}, mismatches={mismatches}"
            )
    if suite_errors:
        print(f"[failed] {output_root}")
        for error in suite_errors:
            print(f"  {error}")
        failures.append((output_root, suite_errors))
    if failures:
        raise SystemExit(f"Validation failed for {len(failures)} item(s)")
    print(
        f"Validated {len(run_dirs)} runs with shared source "
        f"SHA-256 {next(iter(source_hashes))}"
    )


if __name__ == "__main__":
    main()
