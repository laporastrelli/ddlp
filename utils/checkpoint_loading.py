"""Shared tensor filtering and compatibility reporting for warm starts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


DYNAMICS_MISSING_PREFIXES = (
    "position_dyn_module.",
    "dyn_module.",
    "attribute_dyn_module.",
)


@dataclass(frozen=True)
class CheckpointCompatibility:
    missing_keys: Tuple[str, ...]
    expected_missing_keys: Tuple[str, ...]
    unexpected_missing_keys: Tuple[str, ...]
    unexpected_keys: Tuple[str, ...]

    @property
    def compatible(self):
        return not self.unexpected_missing_keys and not self.unexpected_keys


def filter_checkpoint_state_dict_for_weights_only(
    state_dict,
    model,
    *,
    ignore_shape_mismatch=False,
    exclude_prefixes=(),
):
    """Filter source tensors for an architecture-changing warm start."""
    skipped_shape_mismatch = []
    skipped_missing_target = []
    if getattr(model, "uses_factorized_position_prior", False):
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("dyn_module.")
        }
    exclude_prefixes = tuple(exclude_prefixes)
    if exclude_prefixes:
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith(exclude_prefixes)
        }
    if ignore_shape_mismatch:
        target_state = model.state_dict()
        filtered = {}
        for key, value in state_dict.items():
            if key not in target_state:
                skipped_missing_target.append(
                    {
                        "key": key,
                        "checkpoint_shape": tuple(value.shape),
                    }
                )
                continue
            if tuple(value.shape) == tuple(target_state[key].shape):
                filtered[key] = value
            else:
                skipped_shape_mismatch.append(
                    {
                        "key": key,
                        "checkpoint_shape": tuple(value.shape),
                        "model_shape": tuple(target_state[key].shape),
                    }
                )
        state_dict = filtered
    return state_dict, skipped_shape_mismatch, skipped_missing_target


def classify_weights_only_compatibility(
    incompatible,
    *,
    allowed_missing_prefixes=(),
):
    """Classify ``load_state_dict(strict=False)`` results consistently."""
    prefixes = DYNAMICS_MISSING_PREFIXES + tuple(allowed_missing_prefixes)
    missing_keys = tuple(incompatible.missing_keys)
    expected_missing = tuple(
        key for key in missing_keys if key.startswith(prefixes)
    )
    unexpected_missing = tuple(
        key for key in missing_keys if not key.startswith(prefixes)
    )
    return CheckpointCompatibility(
        missing_keys=missing_keys,
        expected_missing_keys=expected_missing,
        unexpected_missing_keys=unexpected_missing,
        unexpected_keys=tuple(incompatible.unexpected_keys),
    )
