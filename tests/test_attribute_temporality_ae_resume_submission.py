from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RESUME_SCRIPT = (
    REPO_ROOT
    / "experiments"
    / "resume_interrupted_attribute_temporality_ae_jobs.sh"
)


def _create_resume_inputs(output_root: Path) -> None:
    run_dirs = [
        output_root
        / "balls"
        / "ae_k3_framewise_attributes_controlled"
        / "seed_0",
        output_root
        / "stage2_balls_size1p5_vel1p5_dyn3"
        / "ae_k5_framewise_attributes_controlled"
        / "seed_0",
    ]
    for run_dir in run_dirs:
        (run_dir / "saves").mkdir(parents=True)
        (run_dir / "hparams.json").write_text("{}\n")
        (run_dir / "saves" / "stage1_native_last.pth").write_bytes(b"checkpoint")


def test_resume_launcher_requires_checkpoints_and_forces_complete_state_resume(
    tmp_path: Path,
):
    output_root = tmp_path / "outputs"
    _create_resume_inputs(output_root)

    validator = tmp_path / "validator.py"
    validator.write_text(
        "import sys\n"
        "print('[stub-validate] ' + ' '.join(sys.argv[1:]))\n"
    )
    submitter = tmp_path / "submitter.sh"
    submitter.write_text(
        "#!/usr/bin/env bash\n"
        "printf '[stub-submit]'\n"
        "printf ' %s' \"$@\"\n"
        "printf '\\n'\n"
    )
    submitter.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "PYTHON_BIN": sys.executable,
            "ATTRIBUTE_AE_VALIDATOR": str(validator),
            "ATTRIBUTE_AE_SUBMITTER": str(submitter),
        }
    )
    completed = subprocess.run(
        [
            "bash",
            str(RESUME_SCRIPT),
            "--output-root",
            str(output_root),
            "--config-root",
            str(tmp_path / "configs"),
            "--mail-user",
            "",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    output = completed.stdout
    assert output.count("[stub-validate]") == 2
    assert output.count("[resume-input]") == 2
    assert "[stub-submit]" in output
    assert "--profile both" in output
    assert "--seed 0" in output
    assert "--num-epochs 150" in output
    assert "--resume required" in output
    assert "--dry-run" in output


def test_resume_launcher_rejects_missing_complete_state_checkpoint(
    tmp_path: Path,
):
    output_root = tmp_path / "outputs"
    _create_resume_inputs(output_root)
    missing = (
        output_root
        / "balls"
        / "ae_k3_framewise_attributes_controlled"
        / "seed_0"
        / "saves"
        / "stage1_native_last.pth"
    )
    missing.unlink()

    completed = subprocess.run(
        [
            "bash",
            str(RESUME_SCRIPT),
            "--output-root",
            str(output_root),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2
    assert "required resume checkpoint is missing or empty" in completed.stderr
