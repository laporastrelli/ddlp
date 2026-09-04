"""Diagnostics for non-finite values in sequential object tracking."""

from __future__ import annotations

from typing import Iterable, Optional

import torch


class NonFiniteTrackingError(RuntimeError):
    """A non-finite tracking tensor annotated with trajectory locations."""

    def __init__(self, tensor_name, timestep, locations):
        self.tensor_name = str(tensor_name)
        self.timestep = int(timestep)
        self.locations = tuple(locations)
        self.invalid_batch_indices = tuple(
            sorted({int(location["batch_index"]) for location in locations})
        )
        detail = "; ".join(
            "video_index={video_index}, batch_index={batch_index}, "
            "timestep={timestep}, slot={slot}".format(**location)
            for location in self.locations[:32]
        )
        if len(self.locations) > 32:
            detail += f"; ... ({len(self.locations) - 32} more slots)"
        super().__init__(
            f"Non-finite {self.tensor_name} during sequential tracking: "
            f"{detail}"
        )


def _video_index_list(
    video_indices: Optional[Iterable[int]],
    batch_size: int,
):
    if video_indices is None:
        return list(range(batch_size))
    if torch.is_tensor(video_indices):
        video_indices = video_indices.detach().cpu().reshape(-1).tolist()
    else:
        video_indices = list(video_indices)
    if len(video_indices) != batch_size:
        raise ValueError(
            "video_indices must contain one value per batch item; got "
            f"{len(video_indices)} indices for batch size {batch_size}"
        )
    return [int(index) for index in video_indices]


def check_tracking_tensor(
    value,
    *,
    tensor_name,
    timestep,
    video_indices=None,
):
    """Raise a location-rich error if ``value[B,K,...]`` is non-finite."""
    if value is None or not torch.is_tensor(value):
        return
    if value.ndim < 2:
        raise ValueError(
            f"{tensor_name} must have batch and slot dimensions, got "
            f"shape {tuple(value.shape)}"
        )
    finite = torch.isfinite(value)
    if bool(finite.all()):
        return
    invalid_slots = ~finite
    if invalid_slots.ndim > 2:
        invalid_slots = invalid_slots.reshape(
            invalid_slots.shape[0], invalid_slots.shape[1], -1
        ).any(dim=-1)
    indices = _video_index_list(video_indices, value.shape[0])
    locations = [
        {
            "video_index": indices[int(batch_index)],
            "batch_index": int(batch_index),
            "timestep": int(timestep),
            "slot": int(slot),
        }
        for batch_index, slot in invalid_slots.nonzero(
            as_tuple=False
        ).detach().cpu().tolist()
    ]
    raise NonFiniteTrackingError(
        tensor_name=tensor_name,
        timestep=timestep,
        locations=locations,
    )
