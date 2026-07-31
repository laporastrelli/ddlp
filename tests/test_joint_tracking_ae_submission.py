from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMIT_SCRIPT = (
    REPO_ROOT / "experiments" / "submit_joint_tracking_ae_jobs.sh"
)


def _dry_run(cell: str, *extra_args: str) -> str:
    completed = subprocess.run(
        [
            "bash",
            str(SUBMIT_SCRIPT),
            "--cell",
            cell,
            "--dry-run",
            "--mail-user",
            "",
            *extra_args,
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def test_j0_submission_matches_existing_two_dataset_gpu_allocations():
    output = _dry_run("J0")

    assert output.count("[dry-run]") == 2
    assert output.count("--partition=a40") == 1
    assert output.count("--gres=gpu:2") == 1
    assert output.count("--cpus-per-task=12") == 1
    assert output.count("--mem=64G") == 1
    assert output.count("--partition=a30") == 1
    assert output.count("--gres=gpu:1") == 1
    assert output.count("--cpus-per-task=8") == 1
    assert output.count("--mem=32G") == 1
    assert output.count("--time=3-00:00:00") == 2
    assert output.count("slurm_train_joint_tracking_ae_j0.sh") == 2
    assert "--profile stage2_k5" in output
    assert "--profile balls_k3" in output
    assert output.count("--resume never") == 2


def test_j1_submission_uses_the_j1_runner_and_can_select_stage2():
    output = _dry_run("J1", "--profile", "stage2_k5")

    assert output.count("[dry-run]") == 1
    assert "slurm_train_joint_tracking_ae_j1.sh" in output
    assert "--partition=a40" in output
    assert "--gres=gpu:2" in output
    assert "--profile stage2_k5" in output
    assert "--partition=a30" not in output


def test_copied_slurm_wrappers_resolve_common_runner_from_repo(
    tmp_path: Path,
):
    for cell in ("j0", "j1"):
        source = (
            REPO_ROOT
            / "scripts"
            / f"slurm_train_joint_tracking_ae_{cell}.sh"
        )
        copied = tmp_path / source.name
        shutil.copy2(source, copied)
        completed = subprocess.run(
            [
                "bash",
                str(copied),
                "--repo",
                str(REPO_ROOT),
                "--help",
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "slurm_train_joint_tracking_ae_j{0,1}.sh" in completed.stdout
