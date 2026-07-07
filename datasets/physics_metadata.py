"""Evaluation-only access to physical HDF5 annotations."""

from pathlib import Path

import h5py
import numpy as np


class PhysicsMetadataReader:
    """Read annotations without exposing them to the DDLP training model."""

    AVAILABLE_FIELDS = (
        "positions",
        "velocities",
        "sizes",
        "masses",
        "ids",
        "in_camera",
    )

    def __init__(self, root, mode="val"):
        mode = "val" if mode == "valid" else mode
        self.path = Path(root) / f"{mode}.hdf5"
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        with h5py.File(self.path, "r") as handle:
            self.length = int(handle["imgs"].shape[0])
            self.episode_length = int(handle["imgs"].shape[1])
            self.fields = tuple(
                field
                for field in self.AVAILABLE_FIELDS
                if field in handle
            )

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        with h5py.File(self.path, "r") as handle:
            return {
                field: np.asarray(handle[field][index])
                for field in self.fields
            }
