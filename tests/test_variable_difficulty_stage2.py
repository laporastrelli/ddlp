from collections import defaultdict

import h5py
import numpy as np
import pytest

from datasets.balls_ds import Balls
from train_prior_rollout import (
    _dataset_split_fingerprint,
    _finalize_contact_window_counts,
    _update_contact_window_counts,
)


def _write_balls_split(path):
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "imgs", data=np.zeros((1, 5, 4, 4, 3), dtype=np.uint8)
        )
        handle.create_dataset(
            "positions", data=np.zeros((1, 5, 3, 2), dtype=np.float64)
        )
        handle.create_dataset(
            "sizes", data=np.ones((1, 5, 3), dtype=np.float64)
        )
        handle.create_dataset(
            "ids", data=np.zeros((1, 5, 3), dtype=np.int64)
        )
        handle.create_dataset(
            "in_camera", data=np.ones((1, 5, 3), dtype=np.bool_)
        )
        object_events = np.zeros((1, 4, 3), dtype=np.bool_)
        object_events[0, 3, :2] = True
        wall_events = np.zeros((1, 4, 3), dtype=np.bool_)
        wall_events[0, 0, 0] = True
        handle.create_dataset(
            "object_collision_by_transition", data=object_events
        )
        handle.create_dataset(
            "wall_bounce_by_transition", data=wall_events
        )


def test_balls_physics_metadata_is_opt_in_and_aligned(tmp_path):
    _write_balls_split(tmp_path / "train.hdf5")

    ordinary = Balls(tmp_path, "train", sample_length=5)
    diagnostic = Balls(
        tmp_path,
        "train",
        sample_length=5,
        return_physics_metadata=True,
    )

    assert len(ordinary[0]) == 5
    sample = diagnostic[0]
    assert len(sample) == 6
    metadata = sample[-1]
    assert metadata["episode_index"] == 0
    assert metadata["window_offset"] == 0
    assert metadata["object_collision_by_transition"].shape == (4, 3)
    assert metadata["wall_bounce_by_transition"].shape == (4, 3)


def test_contact_window_accounting_separates_context_and_prediction(tmp_path):
    _write_balls_split(tmp_path / "train.hdf5")
    dataset = Balls(
        tmp_path,
        "train",
        sample_length=5,
        return_physics_metadata=True,
    )
    metadata = dataset[0][-1]
    batched = {
        key: np.expand_dims(value, axis=0)
        for key, value in metadata.items()
        if key.endswith("by_transition")
    }
    counts = defaultdict(int)

    _update_contact_window_counts(counts, batched, cond_steps=3)
    metrics = _finalize_contact_window_counts(counts)

    assert metrics["train_contact_full_ball_ball_fraction"] == 1.0
    assert metrics["train_contact_conditioning_wall_only_fraction"] == 1.0
    assert metrics["train_contact_prediction_ball_ball_fraction"] == 1.0
    assert metrics["train_contact_prediction_wall_only_fraction"] == 0.0


def test_dataset_split_fingerprint_records_schema(tmp_path):
    _write_balls_split(tmp_path / "train.hdf5")

    manifest = _dataset_split_fingerprint(tmp_path, "train")

    assert manifest["fields"]["imgs"]["shape"] == [1, 5, 4, 4, 3]
    assert len(manifest["schema_fingerprint_sha256"]) == 64


def test_physics_metadata_requires_event_fields(tmp_path):
    with h5py.File(tmp_path / "train.hdf5", "w") as handle:
        handle.create_dataset(
            "imgs", data=np.zeros((1, 5, 4, 4, 3), dtype=np.uint8)
        )

    with pytest.raises(ValueError, match="missing"):
        Balls(
            tmp_path,
            "train",
            sample_length=5,
            return_physics_metadata=True,
        )
