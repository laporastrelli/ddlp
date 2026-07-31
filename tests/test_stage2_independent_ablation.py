import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

from eval.eval_ab_prior_rollout import _batch_episode_ids, _load_episode_ids
from eval.build_ab_finetune_checkpoint_manifest import build_manifest
from train_prior_rollout import (
    _checkpoint_state,
    _clone_parameters,
    _parameter_l2_norm,
    _set_prior_only_trainable,
    _sha256_file,
    _snapshot_checkpoint,
    _update_l2_norm,
)


def test_source_snapshot_is_byte_identical_and_hashed(tmp_path):
    source = tmp_path / "source.pth"
    destination = tmp_path / "run" / "source" / "source_stage1.pth"
    source.write_bytes(b"immutable-stage1-checkpoint")

    digest = _snapshot_checkpoint(source, destination)

    assert destination.read_bytes() == source.read_bytes()
    assert digest == hashlib.sha256(source.read_bytes()).hexdigest()
    assert _sha256_file(destination) == digest


def test_checkpoint_state_records_source_provenance():
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    source = Path("/tmp/run/source/source_stage1.pth")
    metadata = {
        "original_path": "/tmp/original/stage1_native_best_lpips.pth",
        "sha256": "abc123",
        "epoch": 52,
    }

    state = _checkpoint_state(
        model,
        optimizer,
        scheduler,
        epoch=-1,
        source=source,
        metrics={"checkpoint_kind": "init"},
        source_metadata=metadata,
    )

    assert state["stage1_checkpoint"] == str(source)
    assert state["stage1_checkpoint_original"] == metadata["original_path"]
    assert state["stage1_checkpoint_sha256"] == "abc123"
    assert state["stage1_checkpoint_epoch"] == 52


def test_parameter_update_norm_detects_changes():
    model = torch.nn.Linear(2, 1, bias=False)
    parameters = list(model.parameters())
    initial = _clone_parameters(parameters)
    initial_norm = _parameter_l2_norm(parameters)

    with torch.no_grad():
        parameters[0].add_(0.5)

    assert initial_norm > 0
    assert _update_l2_norm(parameters, initial) > 0


def test_position_only_mode_freezes_every_other_module():
    class FactorizedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(2, 2)
            self.position_dyn_module = torch.nn.Linear(2, 2)
            self.attribute_dyn_module = torch.nn.Linear(2, 2)
            self.uses_factorized_position_prior = True

    model = FactorizedModel()
    modules, parameters = _set_prior_only_trainable(
        model,
        train_modules="position_only",
        require_factorized_position_prior=True,
    )

    assert modules == [model.position_dyn_module]
    assert [id(parameter) for parameter in parameters] == [
        id(parameter) for parameter in model.position_dyn_module.parameters()
    ]
    assert all(parameter.requires_grad for parameter in parameters)
    assert not any(
        parameter.requires_grad for parameter in model.encoder.parameters()
    )
    assert not any(
        parameter.requires_grad
        for parameter in model.attribute_dyn_module.parameters()
    )


def test_manifest_discovers_nested_independent_checkpoints(tmp_path):
    run_root = tmp_path / "runs"
    sweep_root = tmp_path / "sweep"
    stage = (
        run_root
        / "G_v4_warmstart"
        / "seed_0"
        / "stage2_independent_ablation"
        / "learning_rate"
        / "latent_position"
        / "h005"
        / "lr_2.5e-5"
        / "run_seed0"
    )
    saves = stage / "saves"
    saves.mkdir(parents=True)
    with (stage / "hparams.json").open("w") as handle:
        json.dump(
            {
                "stage2_loss_mode": "latent_position",
                "stage2_train_modules": "position_only",
                "stage2_rollout_horizons": [5],
                "stage2_lr": 2.5e-5,
                "stage2_run_seed": 0,
                "stage2_source_checkpoint_original": "/tmp/stage1.pth",
                "stage2_source_checkpoint_sha256": "source-sha",
            },
            handle,
        )
    for name in (
        "stage2_rollout_h005_init.pth",
        "stage2_rollout_h005_epoch000.pth",
        "stage2_rollout_h005_best.pth",
        "stage2_rollout_h005_last.pth",
    ):
        (saves / name).write_bytes(name.encode("ascii"))

    manifest = build_manifest(
        run_root,
        sweep_root,
        ["G_v4_warmstart"],
        ["stage2_independent_ablation/**/run_seed*"],
        hash_checkpoints=True,
    )

    entries = manifest["entries"]
    assert manifest["schema_version"] == 2
    assert len(entries) == 4
    assert [entry["checkpoint_kind"] for entry in entries] == [
        "init",
        "epoch",
        "best",
        "last",
    ]
    assert entries[1]["checkpoint_epoch_index"] == 0
    assert entries[0]["stage"].endswith("lr_2.5e-5/run_seed0")
    assert entries[0]["checkpoint_sha256"]
    assert entries[0]["source_checkpoint_sha256"] == "source-sha"
    assert entries[0]["stage2_lr"] == 2.5e-5


def test_manifest_can_filter_to_init_and_best(tmp_path):
    run_root = tmp_path / "runs"
    sweep_root = tmp_path / "sweep"
    stage = (
        run_root
        / "G_v4_warmstart"
        / "seed_0"
        / "stage2_independent_ablation"
        / "learning_rate"
        / "latent_position"
        / "h005"
        / "lr_2.5e-5"
        / "run_seed0"
    )
    saves = stage / "saves"
    saves.mkdir(parents=True)
    (stage / "hparams.json").write_text("{}")
    for name in (
        "stage2_rollout_h005_init.pth",
        "stage2_rollout_h005_epoch000.pth",
        "stage2_rollout_h005_best.pth",
        "stage2_rollout_h005_last.pth",
    ):
        (saves / name).write_bytes(name.encode("ascii"))

    manifest = build_manifest(
        run_root,
        sweep_root,
        ["G_v4_warmstart"],
        ["stage2_independent_ablation/**/run_seed*"],
        checkpoint_kinds=["init", "best"],
    )

    assert manifest["checkpoint_kinds"] == ["init", "best"]
    assert [
        entry["checkpoint_kind"] for entry in manifest["entries"]
    ] == ["init", "best"]


def test_episode_cohort_can_reuse_oob_filter_manifest(tmp_path):
    manifest_path = tmp_path / "oob_filtered_manifest.json"
    with manifest_path.open("w") as handle:
        json.dump(
            {
                "total_samples": 5,
                "removed_episode_ids": [1, 3],
            },
            handle,
        )

    episode_ids = _load_episode_ids(manifest_path, total_episodes=5)

    assert episode_ids.tolist() == [0, 2, 4]


def test_episode_cohort_batching_preserves_original_ids():
    episode_ids = torch.tensor([0, 2, 4, 7]).numpy()

    assert _batch_episode_ids(episode_ids, 1, 2).tolist() == [2, 4]


def test_paired_launcher_targets_only_the_two_g_formulations(tmp_path):
    fake_launcher = tmp_path / "fake_single_cell_launcher.sh"
    fake_launcher.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\"\n"
    )
    fake_launcher.chmod(0o755)
    repo_dir = Path(__file__).resolve().parents[1]
    paired_launcher = (
        repo_dir
        / "experiments"
        / "run_g_pair_stage2_independent_horizon_lr_ablation.sh"
    )
    environment = dict(os.environ)
    environment["SINGLE_CELL_LAUNCHER"] = str(fake_launcher)

    result = subprocess.run(
        [
            str(paired_launcher),
            "--phase",
            "pipeline-control",
            "--horizons",
            "5",
            "--devices",
            "cuda:1",
            "cuda:3",
            "--jobs",
            "2",
            "--dry-run",
        ],
        cwd=str(repo_dir),
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--cell G_v4_warmstart " in result.stdout
    assert (
        "--cell G_v4_warmstart_position_only_native_delta_prior "
        in result.stdout
    )
    assert "--cell A " not in result.stdout
    assert "--cell B " not in result.stdout
