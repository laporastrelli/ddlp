#!/usr/bin/env python3
"""Run Stage 1 and/or Stage 2 jobs from the explicit matrix registry."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
from pathlib import Path


def _build_commands(
    run,
    stage,
    python,
    repository,
    *,
    num_epochs=None,
):
    commands = []
    if stage in {"stage1", "all"}:
        command = [
            python,
            str(repository / "train_ddlp.py"),
            "-d",
            run["config"],
        ]
        if num_epochs is not None:
            command.extend(["--num-epochs", str(num_epochs)])
        commands.append(command)
    if stage in {"stage2", "all"}:
        commands.append(
            [
                python,
                str(repository / "train_prior_rollout.py"),
                "-d",
                run["config"],
                "--stage1-checkpoint",
                run["stage1_checkpoint"],
                "--output-dir",
                run["stage2_dir"],
            ]
        )
    if stage in {"evaluation", "all"}:
        for stage_name in ("stage1", "stage2"):
            checkpoint_key = f"{stage_name}_checkpoint"
            run_dir_key = f"{stage_name}_dir"
            command = [
                python,
                str(repository / "eval" / "eval_full_rollout_mse.py"),
                "--repo-dir",
                str(repository),
                "--run-dir",
                run[run_dir_key],
                "--checkpoint",
                run[checkpoint_key],
                "--output",
                str(
                    Path(run[run_dir_key])
                    / "evaluation"
                    / "full_rollout_mse.json"
                ),
                "--label",
                (
                    f"{run['dataset']}-{run['cell']}-"
                    f"seed{run['seed']}-{stage_name}"
                ),
                "--matrix-dataset",
                run["dataset"],
                "--matrix-cell",
                run["cell"],
                "--matrix-stage",
                stage_name,
                "--matrix-seed",
                str(run["seed"]),
            ]
            validation_cond_steps = run.get("validation_cond_steps")
            if validation_cond_steps is not None:
                command.extend(["--cond-steps", str(validation_cond_steps)])
            commands.append(command)
    return commands


def _run_pipeline(
    run,
    commands,
    repository,
    *,
    gpu,
    capture_log,
):
    run_name = f"{run['dataset']}/{run['cell']}/seed_{run['seed']}"
    environment = os.environ.copy()
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # Only one physical GPU is exposed to this worker, so it is always
        # addressed as cuda:0 inside the child process. This overrides device
        # indices inherited from the base dataset configuration.
        environment["DDLP_DEVICE"] = "cuda:0"
    print(
        f"[start] {run_name}"
        + (f" gpu={gpu}" if gpu is not None else ""),
        flush=True,
    )
    log_handle = None
    log_path = None
    try:
        if capture_log:
            log_path = Path(run["stage1_dir"]).parent / "matrix_runner.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("a")
            log_handle.write(
                f"\n=== starting {run_name} gpu={gpu} ===\n"
            )
            log_handle.flush()
        for command in commands:
            print(
                f"[command] {run_name}: {' '.join(command)}",
                flush=True,
            )
            subprocess.run(
                command,
                cwd=repository,
                env=environment,
                stdout=log_handle,
                stderr=(
                    subprocess.STDOUT if log_handle is not None else None
                ),
                check=True,
            )
        print(f"[done] {run_name}", flush=True)
        return run_name
    except Exception:
        if log_path is not None:
            print(f"[log] {run_name}: {log_path}", flush=True)
        raise
    finally:
        if log_handle is not None:
            log_handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        help=(
            "Matrix dataset label from the registry. Omit to select all "
            "registry datasets."
        ),
    )
    cell_group = parser.add_mutually_exclusive_group()
    cell_group.add_argument("--cell", choices=list("ABCDEFG"))
    cell_group.add_argument(
        "--cells",
        nargs="+",
        choices=list("ABCDEFG"),
        help="Run several cells. Omit both --cell and --cells for all A-G.",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int)
    seed_group.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Run several seeds. Omit both --seed and --seeds for all seeds.",
    )
    parser.add_argument(
        "--stage",
        choices=["stage1", "stage2", "evaluation", "all"],
        default="all",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        help="Override Stage-1 num_epochs without modifying resolved configs.",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of independent cell-seed pipelines to run concurrently.",
    )
    parser.add_argument(
        "--gpus",
        nargs="+",
        help=(
            "Physical GPU identifiers assigned round-robin through "
            "CUDA_VISIBLE_DEVICES, for example --gpus 0 1."
        ),
    )
    parser.add_argument(
        "--allow-gpu-sharing",
        action="store_true",
        help="Allow --jobs to exceed the number of supplied GPUs.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    if args.num_epochs is not None and args.num_epochs <= 0:
        parser.error("--num-epochs must be positive")
    if (
        args.num_epochs is not None
        and args.stage not in {"stage1", "all"}
    ):
        parser.error(
            "--num-epochs only applies when --stage is stage1 or all"
        )
    if (
        args.gpus
        and args.jobs > len(args.gpus)
        and not args.allow_gpu_sharing
    ):
        parser.error(
            "--jobs exceeds the number of --gpus. Reduce --jobs or pass "
            "--allow-gpu-sharing explicitly."
        )
    registry = json.loads(args.registry.read_text())
    repository = args.registry.resolve().parents[3]
    requested_cells = (
        {args.cell}
        if args.cell
        else set(args.cells)
        if args.cells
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
        if args.dataset and run["dataset"] != args.dataset:
            continue
        if requested_cells and run["cell"] not in requested_cells:
            continue
        if requested_seeds and run["seed"] not in requested_seeds:
            continue
        selected.append(run)
    if not selected:
        raise SystemExit("No matrix runs matched the selection")

    assignment_gpus = (
        args.gpus
        if args.allow_gpu_sharing
        else args.gpus[: args.jobs]
        if args.gpus
        else None
    )
    pipelines = [
        (
            run,
            _build_commands(
                run,
                args.stage,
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
    print(
        f"Selected {len(pipelines)} pipelines; jobs={args.jobs}; "
        f"stage={args.stage}",
        flush=True,
    )
    if args.dry_run:
        for run, commands, gpu in pipelines:
            name = f"{run['dataset']}/{run['cell']}/seed_{run['seed']}"
            print(
                f"[pipeline] {name}"
                + (f" gpu={gpu}" if gpu is not None else "")
            )
            for command in commands:
                print("  " + " ".join(command))
        return

    if args.jobs == 1:
        for run, commands, gpu in pipelines:
            _run_pipeline(
                run,
                commands,
                repository,
                gpu=gpu,
                capture_log=False,
            )
        return

    if args.gpus and not args.allow_gpu_sharing:
        grouped = {gpu: [] for gpu in assignment_gpus}
        for pipeline in pipelines:
            grouped[pipeline[2]].append(pipeline)
        worker_groups = [
            (f"gpu={gpu}", group) for gpu, group in grouped.items()
        ]
    else:
        worker_count = min(args.jobs, len(pipelines))
        groups = [[] for _ in range(worker_count)]
        for index, pipeline in enumerate(pipelines):
            groups[index % worker_count].append(pipeline)
        worker_groups = [
            (f"worker={index}", group)
            for index, group in enumerate(groups)
        ]

    stop_requested = threading.Event()

    def run_worker(group):
        completed = []
        for run, commands, gpu in group:
            if stop_requested.is_set():
                break
            run_name = (
                f"{run['dataset']}/{run['cell']}/seed_{run['seed']}"
            )
            try:
                completed.append(
                    _run_pipeline(
                        run,
                        commands,
                        repository,
                        gpu=gpu,
                        capture_log=True,
                    )
                )
            except Exception as exc:
                stop_requested.set()
                raise RuntimeError(
                    f"{run_name} failed: {exc}"
                ) from exc
        return completed

    failures = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(worker_groups)
    ) as executor:
        future_to_worker = {
            executor.submit(run_worker, group): name
            for name, group in worker_groups
        }
        for future in concurrent.futures.as_completed(future_to_worker):
            worker_name = future_to_worker[future]
            try:
                future.result()
            except Exception as exc:
                failures.append((worker_name, exc))
                print(
                    f"[failed] {worker_name}: {exc}",
                    flush=True,
                )
    if failures:
        names = ", ".join(name for name, _ in failures)
        raise SystemExit(
            f"{len(failures)} parallel workers failed: {names}; "
            "no additional pipelines were started after the first failure"
        )


if __name__ == "__main__":
    main()
