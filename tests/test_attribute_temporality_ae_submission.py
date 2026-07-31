from __future__ import annotations

import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMIT_SCRIPT = (
    REPO_ROOT / "experiments" / "submit_attribute_temporality_ae_jobs.sh"
)


def _dry_run(*extra_args: str) -> str:
    completed = subprocess.run(
        [
            "bash",
            str(SUBMIT_SCRIPT),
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


def test_submission_dry_run_builds_exactly_two_three_day_jobs():
    output = _dry_run()

    assert output.count("[dry-run]") == 2
    assert output.count("--partition=a40") == 1
    assert output.count("--partition=a30") == 1
    assert output.count("--cpus-per-task=12") == 1
    assert output.count("--cpus-per-task=8") == 1
    assert output.count("--time=3-00:00:00") == 2
    assert "--time=1-00:00:00" not in output
    assert "--dependency=" not in output
    assert "--export" not in output
    assert output.count("slurm_train_attribute_temporality_ae.sh") == 2
    assert output.count("--profile") == 2
    assert output.count("--profile stage2_k5") == 1
    assert output.count("--profile balls_k3") == 1
    assert output.count("--source-revision") == 2
    assert output.count("--source-diff-sha256") == 2
    assert "--job-name=ddlp_ae_s2k5" in output
    assert "--job-name=ddlp_ae_ballsk3" in output


def test_submission_can_select_only_failed_stage2_profile():
    output = _dry_run("--profile", "stage2_k5")

    assert output.count("[dry-run]") == 1
    assert "--partition=a40" in output
    assert "--cpus-per-task=12" in output
    assert "--profile stage2_k5" in output
    assert "--partition=a30" not in output
    assert "--profile balls_k3" not in output
    assert "--dependency=" not in output
    assert "--export" not in output
