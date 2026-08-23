from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from experiments.generate_ab_warmstart_2x4_configs import generate
from experiments.prepare_ab_warmstart_runtime_config import (
    prepare_runtime_config,
)
from experiments.select_distributed_interface import (
    select_distributed_interface,
)
from experiments.inspect_ab_warmstart_resume_checkpoint import (
    inspect_resume_config,
)
from experiments.validate_ab_warmstart_2x4 import (
    PAIR_IDENTITY_KEYS,
    different_keys,
    validate,
)
from utils.distributed_batch import (
    record_distributed_batch,
    resolve_accumulation_group,
    resolve_distributed_batch,
)
from utils.full_resume import validate_native_full_resume_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "experiments" / "ab_warmstart_2x4_manifest.json"
SUBMIT = REPO_ROOT / "experiments" / "submit_ab_warmstart_2x4_jobs.sh"
RESUME_BALLS_K3 = (
    REPO_ROOT / "experiments" / "resume_ab_warmstart_balls_k3_jobs.sh"
)
SLURM_AB_RUNNER = (
    REPO_ROOT / "scripts" / "slurm_train_ab_warmstart_2x4.sh"
)


def make_complete_checkpoint():
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1, gamma=0.95
    )
    loss = model(torch.ones(2, 4)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": 7,
        "iteration": 123,
        "training_stage": "native_ddlp",
    }


def test_full_resume_checkpoint_requires_all_optimization_state():
    checkpoint = make_complete_checkpoint()
    metadata = validate_native_full_resume_checkpoint(checkpoint)
    assert metadata["saved_epoch"] == 7
    assert metadata["resume_epoch"] == 8
    assert metadata["iteration"] == 123
    assert metadata["optimizer_lrs"] == [1.9e-4]
    assert metadata["scheduler_last_epoch"] == 1

    missing_optimizer = dict(checkpoint)
    del missing_optimizer["optimizer_state_dict"]
    with pytest.raises(ValueError, match="optimizer_state_dict"):
        validate_native_full_resume_checkpoint(missing_optimizer)

    missing_scheduler = dict(checkpoint)
    del missing_scheduler["scheduler_state_dict"]
    with pytest.raises(ValueError, match="scheduler_state_dict"):
        validate_native_full_resume_checkpoint(missing_scheduler)


def test_resume_inspector_matches_config_and_native_last(tmp_path):
    output_dir = tmp_path / "run"
    saves = output_dir / "saves"
    saves.mkdir(parents=True)
    config = {
        "output_dir": str(output_dir),
        "experiment_cell": "A_warmstart",
        "matrix_column": "balls_k3_best",
        "num_epochs": 150,
        "lr": 2e-4,
    }
    config_path = tmp_path / "seed_0.json"
    config_path.write_text(json.dumps(config))
    hparams = dict(config)
    hparams.update(
        {
            "source_revision": "revision",
            "source_diff_sha256": "diff",
            "run_initialization_mode": "ae_weights_only",
        }
    )
    (output_dir / "hparams.json").write_text(json.dumps(hparams))
    torch.save(
        make_complete_checkpoint(),
        saves / "stage1_native_last.pth",
    )

    metadata = inspect_resume_config(config_path)
    assert metadata["resume_epoch"] == 8
    assert metadata["iteration"] == 123
    assert metadata["num_epochs"] == 150

    completed = subprocess.run(
        [
            sys.executable,
            str(
                REPO_ROOT
                / "experiments"
                / "inspect_ab_warmstart_resume_checkpoint.py"
            ),
            "--config",
            str(config_path),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "[resume-checkpoint] balls_k3_best/A_warmstart" in completed.stdout


def test_dedicated_balls_k3_runner_forces_full_resume():
    script = RESUME_BALLS_K3.read_text()
    assert "--dataset balls" in script
    assert "--k 3" in script
    assert "--mode resume" in script
    assert "--validation full" in script


def _write_interface(root, name, state):
    interface = root / name
    interface.mkdir(parents=True)
    (interface / "operstate").write_text(state)


def test_distributed_interface_selection_is_node_aware(tmp_path):
    sys_class_net = tmp_path / "net"
    _write_interface(sys_class_net, "lo", "unknown")
    _write_interface(sys_class_net, "eno1np0", "up")
    _write_interface(sys_class_net, "enp65s0f0", "up")
    route_path = tmp_path / "route"
    route_path.write_text(
        "Iface Destination Gateway Flags RefCnt Use Metric Mask\n"
        "enp65s0f0 00000000 0100000A 0003 0 0 10 00000000\n"
    )
    assert (
        select_distributed_interface(
            sys_class_net=sys_class_net,
            route_path=route_path,
            ipv4_interfaces={"lo", "eno1np0", "enp65s0f0"},
        )
        == "eno1np0"
    )

    assert (
        select_distributed_interface(
            sys_class_net=sys_class_net,
            route_path=route_path,
            ipv4_interfaces={"lo", "enp65s0f0"},
        )
        == "enp65s0f0"
    )
    with pytest.raises(ValueError, match="lacks IPv4"):
        select_distributed_interface(
            override="eno1np0",
            sys_class_net=sys_class_net,
            route_path=route_path,
            ipv4_interfaces={"lo", "enp65s0f0"},
        )


def test_multigpu_runner_does_not_hardcode_cluster_interface():
    script = SLURM_AB_RUNNER.read_text()
    assert "select_distributed_interface.py" in script
    assert 'export NCCL_SOCKET_IFNAME="${DISTRIBUTED_IFNAME}"' in script
    assert 'export GLOO_SOCKET_IFNAME="${DISTRIBUTED_IFNAME}"' in script
    assert "export NCCL_SOCKET_IFNAME=eno1np0" not in script
    assert "export GLOO_SOCKET_IFNAME=eno1np0" not in script


def test_distributed_global_batch_is_explicit_and_opt_in():
    config = {
        "batch_size": 32,
        "accelerate_preserve_global_batch_size": True,
    }
    resolved = resolve_distributed_batch(config, 2)
    assert resolved.requested_global == 32
    assert resolved.per_process == 16
    assert resolved.num_processes == 2
    assert resolved.gradient_accumulation_steps == 1
    assert resolved.effective_global == 32
    record_distributed_batch(config, resolved)
    assert config["requested_global_batch_size"] == 32
    assert config["effective_per_process_batch_size"] == 16
    assert config["effective_global_batch_size"] == 32
    assert config["accelerate_num_processes"] == 2

    legacy = {"batch_size": 16}
    legacy_resolved = resolve_distributed_batch(legacy, 2)
    assert legacy_resolved.per_process == 16
    assert legacy_resolved.effective_global == 32
    record_distributed_batch(legacy, legacy_resolved)
    assert "effective_global_batch_size" not in legacy

    accumulated = resolve_distributed_batch(
        {
            "batch_size": 32,
            "accelerate_preserve_global_batch_size": True,
            "gradient_accumulation_steps": 2,
        },
        1,
    )
    assert accumulated.per_process == 16
    assert accumulated.num_processes == 1
    assert accumulated.gradient_accumulation_steps == 2
    assert accumulated.effective_global == 32


def test_accumulation_groups_handle_a_partial_final_group():
    assert [
        resolve_accumulation_group(index, 5, 2)
        for index in range(5)
    ] == [(2, False), (2, True), (2, False), (2, True), (1, True)]


def test_two_microbatch_update_matches_one_full_batch_update():
    torch.manual_seed(17)
    full_batch_model = torch.nn.Linear(4, 2)
    accumulated_model = torch.nn.Linear(4, 2)
    accumulated_model.load_state_dict(full_batch_model.state_dict())
    x = torch.randn(32, 4)
    target = torch.randn(32, 2)
    full_optimizer = torch.optim.Adam(full_batch_model.parameters(), lr=1e-3)
    accumulated_optimizer = torch.optim.Adam(
        accumulated_model.parameters(), lr=1e-3
    )

    full_optimizer.zero_grad()
    torch.nn.functional.mse_loss(full_batch_model(x), target).backward()
    full_optimizer.step()

    accumulated_optimizer.zero_grad()
    for start in (0, 16):
        loss = torch.nn.functional.mse_loss(
            accumulated_model(x[start:start + 16]),
            target[start:start + 16],
        )
        (loss / 2).backward()
    accumulated_optimizer.step()

    for full, accumulated in zip(
        full_batch_model.parameters(), accumulated_model.parameters()
    ):
        torch.testing.assert_close(full, accumulated, rtol=1e-6, atol=1e-7)


def test_distributed_global_batch_rejects_non_divisible_requests():
    with pytest.raises(ValueError, match="divisible"):
        resolve_distributed_batch(
            {
                "batch_size": 31,
                "accelerate_preserve_global_batch_size": True,
            },
            2,
        )


@pytest.fixture(scope="module")
def generated_matrix(tmp_path_factory):
    config_root = tmp_path_factory.mktemp("ab_matrix_configs")
    manifest = json.loads(MANIFEST.read_text())
    registry_path = generate(
        MANIFEST,
        config_root=config_root,
        output_root=Path(manifest["output_root"]),
        seed=0,
        verify_checkpoint_hashes=False,
    )
    return manifest, registry_path


def test_generator_creates_corrected_controlled_2x4_matrix(generated_matrix):
    manifest, registry_path = generated_matrix
    registry = json.loads(registry_path.read_text())
    assert len(registry["runs"]) == 8
    assert len({run["output_dir"] for run in registry["runs"]}) == 8

    by_key = {}
    for run in registry["runs"]:
        config = json.loads(Path(run["config"]).read_text())
        by_key[(run["column"], run["cell"])] = config
        assert config["attribute_prior_type"] == "all_native"
        assert config["n_proposal_candidates"] == 16
        assert "topkn_proposal_candidates" not in config
        assert config["start_dyn_epoch"] == 5
        assert config["sequence_encoder_mode"] == "tracking"
        assert config["batch_size"] == 32
        assert config["accelerate_preserve_global_batch_size"] is True
        assert config["effective_global_batch_size"] == 32
        if run["cell"] == "A_warmstart":
            assert config["accelerate_num_processes"] == 2
            assert config["effective_per_process_batch_size"] == 16
            assert config["gradient_accumulation_steps"] == 1
        else:
            assert config["accelerate_num_processes"] == 1
            assert config["effective_per_process_batch_size"] == 16
            assert config["gradient_accumulation_steps"] == 2
        assert config["checkpoint_load_mode"] == "weights_only"
        assert config["ignore_incompatible_checkpoint_shapes"] is False

    for column in manifest["columns"]:
        a = by_key[(column["name"], "A_warmstart")]
        b = by_key[(column["name"], "B_warmstart")]
        assert different_keys(a, b) == PAIR_IDENTITY_KEYS
        assert a["pretrained_path"] == b["pretrained_path"] == column["checkpoint"]
        assert a["n_kp_enc"] == b["n_kp_enc"] == column["n_kp_enc"]
        assert a["topk"] == b["topk"] == column["topk"]
        assert a["position_prior_type"] == "legacy"
        assert b["position_prior_type"] == "free_collision"

        if column["dataset"] == "balls":
            assert a["num_epochs"] == 150
            assert a["dataset_kwargs"] == {"train_window_mode": "random"}
        else:
            assert a["num_epochs"] == 75
            assert a["dataset_kwargs"] == {"train_window_mode": "sliding"}


def test_quick_validator_checks_all_eight_semantic_contracts(
    generated_matrix, tmp_path
):
    _, registry_path = generated_matrix
    report_path = tmp_path / "validation_report.json"
    result = validate(
        MANIFEST,
        registry_path,
        verify_checkpoint_hashes=False,
        audit_checkpoint_tensors=False,
        report_path=report_path,
    )
    assert result["status"] == "passed"
    assert result["columns"] == 4
    assert result["configs"] == 8
    assert result["checkpoint_tensor_audits"] == 0
    assert json.loads(report_path.read_text()) == result


def test_runtime_config_separates_fresh_warmstart_from_full_resume(tmp_path):
    checkpoint = tmp_path / "ae_best.pth"
    checkpoint.write_bytes(b"ae")
    output_dir = tmp_path / "run" / "stage1"
    canonical = {
        "dataset_label": "balls",
        "matrix_column": "balls_k3_best",
        "experiment_cell": "A_warmstart",
        "seed": 0,
        "output_dir": str(output_dir),
        "load_model": True,
        "pretrained_path": str(checkpoint),
        "checkpoint_load_mode": "weights_only",
        "checkpoint_exclude_prefixes": ["dyn_module."],
        "ignore_incompatible_checkpoint_shapes": False,
        "reset_posterior_logvar_on_load": True,
    }
    canonical_path = tmp_path / "canonical.json"
    canonical_path.write_text(json.dumps(canonical))

    fresh_path = prepare_runtime_config(
        canonical_path,
        mode="fresh",
        runtime_root=tmp_path / "runtime",
        source_revision="revision",
        source_diff_sha256="diff",
    )
    fresh = json.loads(fresh_path.read_text())
    assert fresh["pretrained_path"] == str(checkpoint)
    assert fresh["checkpoint_load_mode"] == "weights_only"
    assert fresh["reset_posterior_logvar_on_load"] is True
    assert fresh["run_initialization_mode"] == "ae_weights_only"

    last = output_dir / "saves" / "stage1_native_last.pth"
    last.parent.mkdir(parents=True)
    last.write_bytes(b"full-state")
    resume_path = prepare_runtime_config(
        canonical_path,
        mode="resume",
        runtime_root=tmp_path / "runtime",
        source_revision="revision",
        source_diff_sha256="diff",
    )
    resume = json.loads(resume_path.read_text())
    assert resume["pretrained_path"] == str(last)
    assert resume["checkpoint_load_mode"] == "resume"
    assert resume["checkpoint_exclude_prefixes"] == []
    assert resume["reset_posterior_logvar_on_load"] is False
    assert resume["run_initialization_mode"] == "full_state_resume"


def test_fresh_runtime_config_rejects_output_collision(tmp_path):
    checkpoint = tmp_path / "ae_best.pth"
    checkpoint.write_bytes(b"ae")
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    (output_dir / "existing.txt").write_text("collision")
    canonical = {
        "dataset_label": "balls",
        "matrix_column": "balls_k3_best",
        "experiment_cell": "A_warmstart",
        "seed": 0,
        "output_dir": str(output_dir),
        "pretrained_path": str(checkpoint),
        "checkpoint_load_mode": "weights_only",
    }
    canonical_path = tmp_path / "canonical.json"
    canonical_path.write_text(json.dumps(canonical))
    with pytest.raises(FileExistsError, match="output collision"):
        prepare_runtime_config(
            canonical_path,
            mode="fresh",
            runtime_root=tmp_path / "runtime",
            source_revision="revision",
            source_diff_sha256="diff",
        )


@pytest.mark.parametrize(
    ("cell", "expected_gpus", "expected_cpus"),
    [("A_warmstart", 2, 12), ("B_warmstart", 1, 8)],
)
def test_submission_filters_to_one_resource_matched_job(
    tmp_path, cell, expected_gpus, expected_cpus
):
    generator = tmp_path / "generator.py"
    validator = tmp_path / "validator.py"
    preparer = tmp_path / "preparer.py"
    provenance = tmp_path / "provenance.py"
    generator.write_text(
        "import argparse,json\n"
        "from pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--manifest'); p.add_argument('--config-root')\n"
        "p.add_argument('--output-root'); p.add_argument('--seed')\n"
        "p.add_argument('--skip-checkpoint-hashes',action='store_true')\n"
        "a=p.parse_args(); root=Path(a.config_root); root.mkdir(parents=True,exist_ok=True)\n"
        "runs=[]\n"
        "for dataset,k,column in [('balls',3,'balls_k3_best'),('balls',6,'balls_k6_best'),('stage2',5,'stage2_k5_best'),('stage2',8,'stage2_k8_best')]:\n"
        "  for cell in ('A_warmstart','B_warmstart'):\n"
        "    c=root/f'{column}_{cell}.json'; c.write_text('{}')\n"
        "    processes=2 if cell=='A_warmstart' else 1\n"
        "    runs.append({'column':column,'dataset':dataset,'k':k,'cell':cell,'config':str(c),'output_dir':str(Path(a.output_root)/column/cell),'accelerate_num_processes':processes})\n"
        "r=root/'run_registry.json'; r.write_text(json.dumps({'runs':runs})); print(r)\n"
    )
    validator.write_text("print('validated')\n")
    preparer.write_text("print('/tmp/runtime.json')\n")
    provenance.write_text("print('revision')\nprint('diff')\n")

    env = os.environ.copy()
    env.update(
        {
            "PYTHON_BIN": sys.executable,
            "AB_MATRIX_GENERATOR": str(generator),
            "AB_MATRIX_VALIDATOR": str(validator),
            "AB_RUNTIME_PREPARER": str(preparer),
            "AB_SOURCE_PROVENANCE": str(provenance),
        }
    )
    completed = subprocess.run(
        [
            "bash",
            str(SUBMIT),
            "--dataset",
            "balls",
            "--k",
            "6",
            "--cell",
            cell,
            "--validation",
            "quick",
            "--config-root",
            str(tmp_path / "configs"),
            "--output-root",
            str(tmp_path / "outputs"),
            "--runtime-root",
            str(tmp_path / "runtime"),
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
    assert output.count("[dry-run]") == 1
    assert "--partition=a30" in output
    assert f"--gres=gpu:{expected_gpus}" in output
    assert f"--cpus-per-task={expected_cpus}" in output
    assert "--mode fresh" in output
    assert "balls_k6_best" in output
    assert "[selection] 1 run(s)" in output
