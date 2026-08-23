from __future__ import annotations

import copy
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from experiments.attribute_temporality_ae_profiles import PROFILES, get_profile
from experiments.generate_attribute_temporality_ae_profile_config import (
    generate_profile_config,
)
from experiments.generate_stage2_deterministic_ae_config import generate
from experiments.validate_k5_attribute_temporality_pipeline import (
    validate_profile_config,
)
from train_ddlp import build_model_from_config as build_native_model
from train_ddlp_accelerate import (
    build_model_from_config as build_accelerate_model,
)
from utils.stage1_schedule import resolve_stage1_epoch_state


def _write_dataset(root: Path, splits: tuple[str, ...], frames: int) -> None:
    root.mkdir(parents=True)
    for split in splits:
        with h5py.File(root / f"{split}.hdf5", "w") as h5:
            h5.create_dataset(
                "imgs",
                data=np.zeros((1, frames, 2, 2, 3), dtype=np.uint8),
            )
            h5.create_dataset(
                "positions",
                data=np.zeros((1, frames, 3, 2), dtype=np.float32),
            )


def test_profile_contracts_match_the_training_plan():
    stage2 = get_profile("stage2_k5")
    balls = get_profile("balls_k3")

    assert (
        stage2.n_kp_enc,
        stage2.input_frames,
        stage2.timestep_horizon,
        stage2.num_static_frames,
        stage2.train_window_mode,
        stage2.train_window_stride,
        stage2.batch_size,
        stage2.scale_min,
        stage2.scale_max,
    ) == (5, 31, 30, 10, "sliding", 1, 16, 0.10, 0.35)
    assert (
        balls.n_kp_enc,
        balls.input_frames,
        balls.timestep_horizon,
        balls.num_static_frames,
        balls.train_window_mode,
        balls.train_window_stride,
        balls.batch_size,
        balls.scale_min,
        balls.scale_max,
    ) == (3, 11, 10, 4, "strided", 3, 32, 0.15, 0.35)
    assert stage2.required_splits == ("train", "val")
    assert balls.required_splits == ("train", "val", "test")


@pytest.mark.parametrize("profile_name", sorted(PROFILES))
@pytest.mark.parametrize("attribute_mode", ["fixed", "framewise"])
def test_generated_profile_config_passes_its_contract(
    tmp_path: Path,
    profile_name: str,
    attribute_mode: str,
):
    profile = get_profile(profile_name)
    data_root = tmp_path / "data" / profile.data_subdir
    _write_dataset(data_root, profile.required_splits, profile.input_frames)
    repo_dir = Path(__file__).resolve().parents[1]
    variant = f"ae_k{profile.n_kp_enc}_{attribute_mode}_attributes_controlled"
    config_path = generate(
        base_config=repo_dir / "configs" / "balls.json",
        config_root=tmp_path / "configs",
        output_root=tmp_path / "outputs",
        data_root=data_root,
        dataset_label=profile.dataset_label,
        ds_name=profile.ds_name,
        n_kp_enc=profile.n_kp_enc,
        num_dynamic_objects=profile.num_dynamic_objects,
        proposal_scale_head_init=profile.proposal_scale_head_init,
        scale_min=profile.scale_min,
        scale_max=profile.scale_max,
        num_static_frames=profile.num_static_frames,
        timestep_horizon=profile.timestep_horizon,
        cond_steps=profile.timestep_horizon,
        seed=0,
        attribute_mode=attribute_mode,
        variant_name=variant,
        proposal_freeze_epoch=30,
        train_window_mode=profile.train_window_mode,
        train_window_stride=profile.train_window_stride,
        batch_size=profile.batch_size,
        num_epochs=150,
        source_revision="test-revision",
        source_diff_sha256="test-diff",
        profile_name=profile.name,
    )

    config = validate_profile_config(
        config_path,
        profile.name,
        attribute_mode,
        data_root=data_root,
    )
    assert config["source_revision"] == "test-revision"
    assert config["source_diff_sha256"] == "test-diff"
    assert config["load_model"] is False
    assert config["pretrained_path"] is None
    states = {
        epoch: resolve_stage1_epoch_state(
            config,
            epoch,
            sequence_length=profile.input_frames,
        )
        for epoch in (19, 20, 24, 29, 30, 149)
    }
    assert states[19].offset_scale == 0.0
    assert states[19].use_tracking_encoder is False
    assert states[20].offset_scale == pytest.approx(0.2)
    assert states[20].use_tracking_encoder is True
    assert states[24].offset_scale == 1.0
    assert states[29].proposal_freeze_active is False
    assert states[30].proposal_freeze_active is True
    assert all(state.deterministic for state in states.values())
    assert all(not state.run_dynamics for state in states.values())

    if attribute_mode == "framewise":
        tiny = copy.deepcopy(config)
        tiny.update(
            {
                "enc_channels": [8, 8, 16],
                "prior_channels": [8, 8, 16],
                "image_size": 32,
                "patch_size": 8,
                "pint_layers": 1,
                "pint_heads": 1,
                "pint_dim": 16,
                "proposal_slot_attention_dim": 16,
                "n_proposal_candidates": max(8, profile.n_kp_enc),
            }
        )
        torch.manual_seed(83)
        native = build_native_model(tiny)
        torch.manual_seed(83)
        accelerated = build_accelerate_model(tiny)
        assert native.state_dict().keys() == accelerated.state_dict().keys()
        assert native.n_kp_enc == profile.n_kp_enc
        assert native.content_mode == "framewise_debug"
        assert native.background_mode == "framewise_debug"
        assert native.scale_mode == "proposal_local_head_framewise"
        for key, value in native.state_dict().items():
            assert torch.equal(value, accelerated.state_dict()[key]), key


def test_resume_checkpoint_is_recorded_as_full_resume(tmp_path: Path):
    profile = get_profile("balls_k3")
    data_root = tmp_path / "data"
    _write_dataset(data_root, profile.required_splits, profile.input_frames)
    checkpoint = tmp_path / "stage1_native_last.pth"
    checkpoint.touch()
    repo_dir = Path(__file__).resolve().parents[1]

    config_path = generate(
        base_config=repo_dir / "configs" / "balls.json",
        config_root=tmp_path / "configs",
        output_root=tmp_path / "outputs",
        data_root=data_root,
        dataset_label=profile.dataset_label,
        ds_name=profile.ds_name,
        n_kp_enc=profile.n_kp_enc,
        num_dynamic_objects=profile.num_dynamic_objects,
        proposal_scale_head_init=profile.proposal_scale_head_init,
        scale_min=profile.scale_min,
        scale_max=profile.scale_max,
        num_static_frames=profile.num_static_frames,
        timestep_horizon=profile.timestep_horizon,
        cond_steps=profile.timestep_horizon,
        seed=0,
        attribute_mode="framewise",
        variant_name="ae_k3_framewise_attributes_controlled",
        proposal_freeze_epoch=30,
        train_window_mode=profile.train_window_mode,
        train_window_stride=profile.train_window_stride,
        batch_size=profile.batch_size,
        num_epochs=150,
        source_revision="test-revision",
        source_diff_sha256="test-diff",
        resume_checkpoint=checkpoint,
        profile_name=profile.name,
    )
    config = json.loads(config_path.read_text())
    assert config["load_model"] is True
    assert config["pretrained_path"] == str(checkpoint.resolve())
    assert config["checkpoint_load_mode"] == "resume"


def test_profile_wrapper_auto_resumes_from_last_checkpoint(tmp_path: Path):
    profile = get_profile("balls_k3")
    data_root = tmp_path / "data"
    _write_dataset(data_root, profile.required_splits, profile.input_frames)
    output_root = tmp_path / "outputs"
    checkpoint = (
        output_root
        / profile.dataset_label
        / profile.variant_name("framewise")
        / "seed_0"
        / "saves"
        / "stage1_native_last.pth"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    repo_dir = Path(__file__).resolve().parents[1]

    config_path = generate_profile_config(
        repo_dir=repo_dir,
        profile_name=profile.name,
        attribute_mode="framewise",
        config_root=tmp_path / "configs",
        output_root=output_root,
        data_root=data_root,
        seed=0,
        num_epochs=150,
        resume_mode="auto",
        source_revision="test-revision",
        source_diff_sha256="test-diff",
    )
    config = json.loads(config_path.read_text())
    assert config["load_model"] is True
    assert config["pretrained_path"] == str(checkpoint.resolve())
    assert config["checkpoint_load_mode"] == "resume"


@pytest.mark.parametrize(
    ("profile_name", "slot_count", "profile_label"),
    [
        ("stage2_k5", 8, "stage2_k8"),
        ("balls_k3", 6, "balls_k6"),
    ],
)
def test_slot_count_override_changes_only_slot_count_and_identity(
    tmp_path: Path,
    profile_name: str,
    slot_count: int,
    profile_label: str,
):
    profile = get_profile(profile_name)
    data_root = tmp_path / "data"
    _write_dataset(data_root, profile.required_splits, profile.input_frames)
    repo_dir = Path(__file__).resolve().parents[1]
    common = {
        "repo_dir": repo_dir,
        "profile_name": profile.name,
        "attribute_mode": "framewise",
        "config_root": tmp_path / "configs",
        "output_root": tmp_path / "outputs",
        "data_root": data_root,
        "seed": 0,
        "num_epochs": 150,
        "resume_mode": "never",
        "source_revision": "test-revision",
        "source_diff_sha256": "test-diff",
    }

    k5_path = generate_profile_config(**common)
    k8_path = generate_profile_config(
        **common,
        n_kp_enc_override=slot_count,
        profile_label=profile_label,
    )
    k5 = json.loads(k5_path.read_text())
    k8 = validate_profile_config(
        k8_path,
        profile.name,
        "framewise",
        data_root=data_root,
        n_kp_enc_override=slot_count,
        profile_label=profile_label,
    )

    assert k8["n_kp_enc"] == slot_count
    assert k8["topk"] == k5["topk"] == profile.n_kp_enc
    assert k8["n_active"] == k5["n_active"] == 3
    assert k8["num_dynamic_objects"] == k5["num_dynamic_objects"] == 3
    differences = {
        key
        for key in set(k5) | set(k8)
        if k5.get(key) != k8.get(key)
    }
    assert differences == {
        "ae_profile",
        "deterministic_ae_variant",
        "n_kp_enc",
        "output_dir",
        "run_prefix",
    }
