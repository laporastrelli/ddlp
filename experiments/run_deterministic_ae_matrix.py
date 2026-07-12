#!/usr/bin/env python3
"""Run deterministic AE ablation jobs from an explicit registry."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
from pathlib import Path


def _parse_json_dict(value, *, argument_name):
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            f"{argument_name} must be valid JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(
            f"{argument_name} must decode to a JSON object"
        )
    return parsed


def _materialize_config(run, repository, *, dataset_kwargs=None):
    if not dataset_kwargs:
        return run
    config_path = Path(run["config"])
    config = json.loads(config_path.read_text())
    existing_dataset_kwargs = config.get("dataset_kwargs") or {}
    if not isinstance(existing_dataset_kwargs, dict):
        raise ValueError(
            f"Existing dataset_kwargs in {config_path} must be a dict or null"
        )
    config["dataset_kwargs"] = {
        **existing_dataset_kwargs,
        **dataset_kwargs,
    }

    materialized_path = (
        repository
        / "outputs"
        / "deterministic_ae_runner_configs"
        / run["dataset"]
        / run["variant"]
        / f"seed_{run['seed']}.json"
    )
    materialized_path.parent.mkdir(parents=True, exist_ok=True)
    materialized_path.write_text(json.dumps(config, indent=2) + "\n")

    materialized_run = dict(run)
    materialized_run["config"] = str(materialized_path)
    return materialized_run


def _build_command(run, python, repository, *, num_epochs=None):
    command = [
        python,
        str(repository / "train_ddlp.py"),
        "-d",
        run["config"],
    ]
    if num_epochs is not None:
        command.extend(["--num-epochs", str(num_epochs)])
    return command


def _run_job(run, command, repository, *, gpu, capture_log):
    name = f"{run['dataset']}/{run['variant']}/seed_{run['seed']}"
    environment = os.environ.copy()
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        environment["DDLP_DEVICE"] = "cuda:0"
    print(f"[start] {name}" + (f" gpu={gpu}" if gpu is not None else ""), flush=True)
    log_handle = None
    log_path = None
    try:
        if capture_log:
            log_path = Path(run["stage1_dir"]) / "deterministic_ae_runner.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("a")
            log_handle.write(f"\n=== starting {name} gpu={gpu} ===\n")
            log_handle.flush()
        print(f"[command] {name}: {' '.join(command)}", flush=True)
        subprocess.run(
            command,
            cwd=repository,
            env=environment,
            stdout=log_handle,
            stderr=(subprocess.STDOUT if log_handle is not None else None),
            check=True,
        )
        print(f"[done] {name}", flush=True)
        return name
    except Exception:
        if log_path is not None:
            print(f"[log] {name}: {log_path}", flush=True)
        raise
    finally:
        if log_handle is not None:
            log_handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--dataset", default="balls", choices=["balls"])
    parser.add_argument("--variant")
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--num-epochs", type=int)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--gpus", nargs="+")
    parser.add_argument("--allow-gpu-sharing", action="store_true")
    parser.add_argument(
        "--dataset-kwargs",
        type=lambda value: _parse_json_dict(
            value, argument_name="--dataset-kwargs"
        ),
        help=(
            "JSON object merged into each selected config's dataset_kwargs, "
            "for example '{\"train_window_mode\":\"random\"}'."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    if args.num_epochs is not None and args.num_epochs <= 0:
        parser.error("--num-epochs must be positive")
    if args.variant and args.variants:
        parser.error("Use either --variant or --variants, not both")
    if args.seed is not None and args.seeds:
        parser.error("Use either --seed or --seeds, not both")
    if args.gpus and args.jobs > len(args.gpus) and not args.allow_gpu_sharing:
        parser.error(
            "--jobs exceeds the number of --gpus. Reduce --jobs or pass "
            "--allow-gpu-sharing explicitly."
        )

    registry = json.loads(args.registry.read_text())
    repository = args.registry.resolve().parents[3]
    requested_variants = (
        {args.variant}
        if args.variant
        else set(args.variants)
        if args.variants
        else None
    )
    requested_seeds = (
        {args.seed}
        if args.seed is not None
        else set(args.seeds)
        if args.seeds
        else None
    )
    selected = []
    for run in registry["runs"]:
        if run["dataset"] != args.dataset:
            continue
        if requested_variants and run["variant"] not in requested_variants:
            continue
        if requested_seeds and run["seed"] not in requested_seeds:
            continue
        selected.append(
            _materialize_config(
                run,
                repository,
                dataset_kwargs=args.dataset_kwargs,
            )
        )
    if not selected:
        raise SystemExit("No deterministic AE runs matched the selection")

    assignment_gpus = (
        args.gpus
        if args.allow_gpu_sharing
        else args.gpus[: args.jobs]
        if args.gpus
        else None
    )
    jobs = [
        (
            run,
            _build_command(
                run,
                args.python,
                repository,
                num_epochs=args.num_epochs,
            ),
            (
                assignment_gpus[index % len(assignment_gpus)]
                if assignment_gpus
                else None
            ),
        )
        for index, run in enumerate(selected)
    ]
    print(f"Selected {len(jobs)} deterministic AE jobs; jobs={args.jobs}", flush=True)
    if args.dry_run:
        for run, command, gpu in jobs:
            name = f"{run['dataset']}/{run['variant']}/seed_{run['seed']}"
            print(f"[job] {name}" + (f" gpu={gpu}" if gpu is not None else ""))
            print("  " + " ".join(command))
        return

    if args.jobs == 1:
        for run, command, gpu in jobs:
            _run_job(run, command, repository, gpu=gpu, capture_log=False)
        return

    worker_count = min(args.jobs, len(jobs))
    groups = [[] for _ in range(worker_count)]
    for index, job in enumerate(jobs):
        groups[index % worker_count].append(job)

    stop_requested = threading.Event()

    def run_worker(group):
        completed = []
        for run, command, gpu in group:
            if stop_requested.is_set():
                break
            name = f"{run['dataset']}/{run['variant']}/seed_{run['seed']}"
            try:
                completed.append(
                    _run_job(
                        run,
                        command,
                        repository,
                        gpu=gpu,
                        capture_log=True,
                    )
                )
            except Exception as exc:
                stop_requested.set()
                raise RuntimeError(f"{name} failed: {exc}") from exc
        return completed

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_worker = {
            executor.submit(run_worker, group): f"worker={index}"
            for index, group in enumerate(groups)
        }
        for future in concurrent.futures.as_completed(future_to_worker):
            worker_name = future_to_worker[future]
            try:
                future.result()
            except Exception as exc:
                failures.append((worker_name, exc))
                print(f"[failed] {worker_name}: {exc}", flush=True)
    if failures:
        names = ", ".join(name for name, _ in failures)
        raise SystemExit(f"{len(failures)} workers failed: {names}")


if __name__ == "__main__":
    main()
