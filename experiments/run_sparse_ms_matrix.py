#!/usr/bin/env python3
"""Run selected sparse multiple-shooting A/G-absolute experiments."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path


def _selected(run, args):
    return (
        (not args.models or run["model"] in args.models)
        and (not args.paradigms or run["paradigm"] in args.paradigms)
        and (
            not args.anchor_spacings
            or run["anchor_spacing"] in args.anchor_spacings
        )
        and (not args.seeds or run["seed"] in args.seeds)
    )


def _label(run):
    spacing = (
        ""
        if run["anchor_spacing"] is None
        else f'/L{run["anchor_spacing"]}'
    )
    return (
        f'{run["paradigm"]}/{run["model"]}'
        f'{spacing}/seed_{run["seed"]}'
    )


def _run_one(run, repository, python, gpu, capture_log):
    output_dir = Path(run["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to reuse non-empty output directory: {output_dir}"
        )
    command = [python, str(repository / "train_ddlp.py"), "-d", run["config"]]
    environment = os.environ.copy()
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        environment["DDLP_DEVICE"] = "cuda:0"
    label = _label(run)
    print(f"[start] {label}: {' '.join(command)}", flush=True)
    log_handle = None
    try:
        if capture_log:
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            log_handle = output_dir.with_suffix(".runner.log").open("a")
        subprocess.run(
            command,
            cwd=repository,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT if log_handle else None,
            check=True,
        )
    finally:
        if log_handle is not None:
            log_handle.close()
    print(f"[done] {label}", flush=True)
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", choices=["A", "G_absolute_position"]
    )
    parser.add_argument(
        "--paradigms",
        nargs="+",
        choices=["training", "refinement", "native_42_control"],
    )
    parser.add_argument(
        "--anchor-spacings",
        nargs="+",
        type=int,
        choices=[2, 3, 4, 8, 16, 32],
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--gpus", nargs="+")
    parser.add_argument("--allow-gpu-sharing", action="store_true")
    parser.add_argument("--capture-log", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    if (
        args.gpus
        and args.jobs > len(args.gpus)
        and not args.allow_gpu_sharing
    ):
        parser.error(
            "--jobs exceeds --gpus; reduce --jobs or explicitly allow sharing"
        )

    registry = json.loads(args.registry.read_text())
    repository = Path(registry["repository"])
    runs = [run for run in registry["runs"] if _selected(run, args)]
    if not runs:
        raise SystemExit("No sparse multiple-shooting runs matched")

    for run in runs:
        label = _label(run)
        print(f"[selected] {label} config={run['config']}")
    if args.dry_run:
        return

    gpus = args.gpus or [None]
    futures = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.jobs
    ) as executor:
        for index, run in enumerate(runs):
            futures.append(
                executor.submit(
                    _run_one,
                    run,
                    repository,
                    args.python,
                    gpus[index % len(gpus)],
                    args.capture_log,
                )
            )
        for future in concurrent.futures.as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()
