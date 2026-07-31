from collections import namedtuple

import torch

from train_ddlp import (
    _filter_checkpoint_state_dict_for_weights_only as native_filter,
)
from train_ddlp_accelerate import (
    _filter_checkpoint_state_dict_for_weights_only as accelerate_filter,
)
from utils.checkpoint_loading import (
    classify_weights_only_compatibility,
    filter_checkpoint_state_dict_for_weights_only,
)


Incompatible = namedtuple("Incompatible", "missing_keys unexpected_keys")


class TinyModel(torch.nn.Module):
    def __init__(self, factorized=False):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 3)
        self.dyn_module = torch.nn.Linear(2, 2)
        self.position_dyn_module = torch.nn.Linear(2, 2)
        self.uses_factorized_position_prior = factorized


def test_both_trainers_export_the_shared_checkpoint_filter():
    assert native_filter is filter_checkpoint_state_dict_for_weights_only
    assert accelerate_filter is filter_checkpoint_state_dict_for_weights_only


def test_factorized_warmstart_drops_legacy_dynamics_and_explicit_prefixes():
    model = TinyModel(factorized=True)
    state = {key: value.clone() for key, value in model.state_dict().items()}
    filtered, shape_skips, target_skips = (
        filter_checkpoint_state_dict_for_weights_only(
            state,
            model,
            exclude_prefixes=("position_dyn_module.",),
        )
    )
    assert all(not key.startswith("dyn_module.") for key in filtered)
    assert all(
        not key.startswith("position_dyn_module.") for key in filtered
    )
    assert shape_skips == []
    assert target_skips == []


def test_shape_and_source_only_skips_are_reported():
    model = TinyModel()
    state = {key: value.clone() for key, value in model.state_dict().items()}
    state["encoder.weight"] = torch.zeros(4, 2)
    state["source_only.weight"] = torch.zeros(1)
    filtered, shape_skips, target_skips = (
        filter_checkpoint_state_dict_for_weights_only(
            state,
            model,
            ignore_shape_mismatch=True,
        )
    )
    assert "encoder.weight" not in filtered
    assert shape_skips == [
        {
            "key": "encoder.weight",
            "checkpoint_shape": (4, 2),
            "model_shape": (3, 2),
        }
    ]
    assert target_skips == [
        {"key": "source_only.weight", "checkpoint_shape": (1,)}
    ]


def test_compatibility_report_separates_expected_and_unexpected_keys():
    incompatible = Incompatible(
        missing_keys=["dyn_module.weight", "encoder.weight"],
        unexpected_keys=["obsolete.weight"],
    )
    report = classify_weights_only_compatibility(incompatible)
    assert report.expected_missing_keys == ("dyn_module.weight",)
    assert report.unexpected_missing_keys == ("encoder.weight",)
    assert report.unexpected_keys == ("obsolete.weight",)
    assert report.compatible is False


def test_explicit_exclusion_is_an_expected_missing_prefix():
    incompatible = Incompatible(
        missing_keys=["custom_prior.weight"],
        unexpected_keys=[],
    )
    report = classify_weights_only_compatibility(
        incompatible,
        allowed_missing_prefixes=("custom_prior.",),
    )
    assert report.expected_missing_keys == ("custom_prior.weight",)
    assert report.compatible is True
