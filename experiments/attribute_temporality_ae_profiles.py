"""Shared contracts for deterministic attribute-temporality AE experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AEProfile:
    name: str
    dataset_label: str
    ds_name: str
    data_subdir: str
    required_splits: tuple[str, ...]
    n_kp_enc: int
    num_dynamic_objects: int
    timestep_horizon: int
    num_static_frames: int
    train_window_mode: str
    train_window_stride: int
    batch_size: int
    proposal_scale_head_init: float
    scale_min: float
    scale_max: float
    slurm_partition: str
    slurm_gpus: int
    slurm_cpus: int
    slurm_memory_gb: int

    @property
    def input_frames(self) -> int:
        return self.timestep_horizon + 1

    def variant_name(self, attribute_mode: str) -> str:
        mode = normalize_attribute_mode(attribute_mode)
        return f"ae_k{self.n_kp_enc}_{mode}_attributes_controlled"

    def data_root(self, repo_dir: Path) -> Path:
        return repo_dir / "data" / self.data_subdir


PROFILES = {
    "stage2_k5": AEProfile(
        name="stage2_k5",
        dataset_label="stage2_balls_size1p5_vel1p5_dyn3",
        ds_name="stage2_balls",
        data_subdir="stage2_balls_size1p5_vel1p5_dyn3_hdf5",
        required_splits=("train", "val"),
        n_kp_enc=5,
        num_dynamic_objects=3,
        timestep_horizon=30,
        num_static_frames=10,
        train_window_mode="sliding",
        train_window_stride=1,
        batch_size=16,
        proposal_scale_head_init=0.20,
        scale_min=0.10,
        scale_max=0.35,
        slurm_partition="a40",
        slurm_gpus=2,
        slurm_cpus=16,
        slurm_memory_gb=64,
    ),
    "balls_k3": AEProfile(
        name="balls_k3",
        dataset_label="balls",
        ds_name="balls",
        data_subdir="BALLS_INTERACTION",
        required_splits=("train", "val", "test"),
        n_kp_enc=3,
        num_dynamic_objects=3,
        timestep_horizon=10,
        num_static_frames=4,
        train_window_mode="strided",
        train_window_stride=3,
        batch_size=32,
        proposal_scale_head_init=0.25,
        scale_min=0.15,
        scale_max=0.35,
        slurm_partition="a30",
        slurm_gpus=1,
        slurm_cpus=8,
        slurm_memory_gb=32,
    ),
}


def get_profile(name: str) -> AEProfile:
    try:
        return PROFILES[str(name).strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown AE profile {name!r}; expected one of {sorted(PROFILES)}"
        ) from exc


def normalize_attribute_mode(value: str) -> str:
    value = str(value).strip().lower()
    if value not in {"fixed", "framewise"}:
        raise ValueError("attribute_mode must be 'fixed' or 'framewise'")
    return value


def validate_dataset_files(profile: AEProfile, data_root: Path) -> None:
    data_root = Path(data_root)
    missing = [
        data_root / f"{split}.hdf5"
        for split in profile.required_splits
        if not (data_root / f"{split}.hdf5").is_file()
    ]
    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(
            f"{profile.name} is missing required dataset files:\n{formatted}"
        )
