from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from experiments.attribute_temporality_ae_profiles import PROFILES, get_profile
from experiments.generate_joint_tracking_ae_profile_config import (
    generate_joint_tracking_config,
)
from experiments.joint_tracking_ae_contract import proposal_context_spec
from experiments.validate_joint_tracking_ae_pipeline import (
    validate_joint_tracking_config,
)
from utils.stage1_schedule import resolve_stage1_epoch_state


PAIR_IDENTITY_KEYS = {
    "deterministic_ae_variant",
    "joint_tracking_cell",
    "output_dir",
    "proposal_context_mode",
    "run_prefix",
}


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


@pytest.mark.parametrize(
    ("profile_name", "expected_indices"),
    [
        ("balls_k3", [0, 1, 2, 3]),
        ("stage2_k5", [0, 2, 4, 6, 8]),
    ],
)
def test_joint_tracking_pair_is_controlled_and_epoch_invariant(
    tmp_path: Path,
    profile_name: str,
    expected_indices: list[int],
):
    profile = get_profile(profile_name)
    data_root = tmp_path / "data" / profile.data_subdir
    _write_dataset(data_root, profile.required_splits, profile.input_frames)
    repo_dir = Path(__file__).resolve().parents[1]
    configs = {}

    for cell in ("J0", "J1"):
        config_path = generate_joint_tracking_config(
            repo_dir=repo_dir,
            profile_name=profile_name,
            cell=cell,
            config_root=tmp_path / "configs",
            output_root=tmp_path / "outputs",
            data_root=data_root,
            seed=0,
            num_epochs=150,
            resume_mode="never",
            source_revision="test-revision",
            source_diff_sha256="test-diff",
        )
        configs[cell] = validate_joint_tracking_config(
            config_path,
            profile_name,
            cell,
            data_root=data_root,
        )

    differences = {
        key
        for key in set(configs["J0"]) | set(configs["J1"])
        if configs["J0"].get(key) != configs["J1"].get(key)
    }
    assert differences == PAIR_IDENTITY_KEYS
    assert proposal_context_spec(profile).indices == expected_indices

    for epoch in (0, 20, 149):
        j0_state = resolve_stage1_epoch_state(
            configs["J0"], epoch, sequence_length=profile.input_frames
        )
        j1_state = resolve_stage1_epoch_state(
            configs["J1"], epoch, sequence_length=profile.input_frames
        )
        assert j0_state.use_tracking_encoder
        assert j1_state.use_tracking_encoder
        assert j0_state.offset_scale == 1.0
        assert j1_state.offset_scale == 1.0
        assert not j0_state.run_dynamics
        assert not j1_state.run_dynamics
        assert j0_state.proposal_context_indices is None
        assert j1_state.proposal_context_indices == expected_indices


def test_joint_tracking_profiles_preserve_dataset_and_resource_contracts():
    assert sorted(PROFILES) == ["balls_k3", "stage2_k5"]
    balls = get_profile("balls_k3")
    stage2 = get_profile("stage2_k5")
    assert (balls.slurm_partition, balls.slurm_gpus) == ("a30", 1)
    assert (stage2.slurm_partition, stage2.slurm_gpus) == ("a40", 2)


def test_joint_tracking_auto_resume_is_self_scoped(tmp_path: Path):
    profile = get_profile("balls_k3")
    data_root = tmp_path / "data"
    _write_dataset(data_root, profile.required_splits, profile.input_frames)
    output_root = tmp_path / "outputs"
    variant = "ae_k3_j0_joint_tracking_first_frame_framewise"
    checkpoint = (
        output_root
        / profile.dataset_label
        / variant
        / "seed_0"
        / "saves"
        / "stage1_native_last.pth"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()

    config_path = generate_joint_tracking_config(
        repo_dir=Path(__file__).resolve().parents[1],
        profile_name=profile.name,
        cell="J0",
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
