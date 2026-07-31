"""Independent regression oracles for the trainer-parity refactor."""

from __future__ import annotations

import hashlib
import json
from collections import namedtuple
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from utils.checkpoint_loading import (
    classify_weights_only_compatibility,
    filter_checkpoint_state_dict_for_weights_only,
)
from utils.model_config import object_dynamics_model_kwargs
from utils.stage1_schedule import resolve_stage1_epoch_state


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "A": "configs/experiments/matrix_a_g/balls/A/seed_0.json",
    "B": "configs/experiments/matrix_a_g/balls/B/seed_0.json",
    "G": (
        "configs/experiments/matrix_a_g_row_g_v4_warmstart/balls/"
        "G_v4_warmstart/seed_0.json"
    ),
    "G_end_to_end": (
        "configs/experiments/matrix_a_g_row_g_v4_warmstart/balls/"
        "G_v4_end_to_end/seed_0.json"
    ),
    "G_native_delta": (
        "configs/experiments/matrix_a_g_row_g_v4_warmstart/balls/"
        "G_v4_warmstart_position_only_native_delta_prior/seed_0.json"
    ),
    "G_overshooting": (
        "configs/experiments/matrix_a_g_row_g_v4_warmstart/balls/"
        "G_v4_warmstart_latent_overshooting_beta0p1_start20_ramp5_strided_s3/"
        "seed_0.json"
    ),
    "fixed_ae": (
        "configs/experiments/stage2_deterministic_ae_controlled/"
        "stage2_balls_size1p5_vel1p5_dyn3/"
        "ae_k5_fixed_attributes_controlled/seed_0.json"
    ),
    "framewise_ae": (
        "configs/experiments/stage2_deterministic_ae_controlled/"
        "stage2_balls_size1p5_vel1p5_dyn3/"
        "ae_k5_framewise_attributes/seed_0.json"
    ),
}

# These fingerprints freeze the complete pre-refactor Accelerate/evaluation
# constructor contract, including all 116 resolved ObjectDynamicsDLP kwargs.
CONTRACT_SHA256 = {
    "A": "ef44ab809a409f3b1a17940aacbd52de72ff10054d6efd52745649e838a017b2",
    "B": "8bc5e2cc7194cf588b23651d5773cc7f7d973414eaa48d29491e0e7ae7cadd22",
    "G": "c2c0f9acad7d9157bcb40930c72e233a4868e53cce9b85d37723e11f7c023d1e",
    "G_end_to_end": (
        "c2c0f9acad7d9157bcb40930c72e233a4868e53cce9b85d37723e11f7c023d1e"
    ),
    "G_native_delta": (
        "e245df15d91438a6abb2b6e51bf0f0c26c3d5b3ed8bd7aed8ed08faccc8ba2a2"
    ),
    "G_overshooting": (
        "c2c0f9acad7d9157bcb40930c72e233a4868e53cce9b85d37723e11f7c023d1e"
    ),
    "fixed_ae": (
        "69c691bc03a6fdcba75fe349204427126babc6d699b4751f7a941de0c69c0c2b"
    ),
    "framewise_ae": (
        "d7079e00a767f3e3559baead400b29fb3299175d14738c9478176738f460e4d2"
    ),
}


def load_config(name):
    with (REPO_ROOT / CONFIGS[name]).open() as handle:
        return json.load(handle)


def contract_sha256(config):
    payload = json.dumps(
        object_dynamics_model_kwargs(config),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@pytest.mark.parametrize("name", CONFIGS)
def test_complete_constructor_contract_matches_frozen_pre_refactor_snapshot(name):
    config = load_config(name)
    kwargs = object_dynamics_model_kwargs(config)
    assert len(kwargs) == 116
    assert contract_sha256(config) == CONTRACT_SHA256[name]


def legacy_offset_scale(epoch, disabled_epochs, ramp_epochs):
    disabled_epochs = max(0, int(disabled_epochs))
    ramp_epochs = max(0, int(ramp_epochs))
    if epoch < disabled_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return float(min(1.0, (epoch - disabled_epochs + 1) / ramp_epochs))


def legacy_dynamics_beta(epoch, beta_max, start_epoch, ramp_epochs):
    if epoch < int(start_epoch):
        return 0.0
    ramp_epochs = max(0, int(ramp_epochs))
    if ramp_epochs == 0:
        return float(beta_max)
    progress = (float(epoch) - float(start_epoch)) / float(ramp_epochs)
    return float(beta_max) * min(max(progress, 0.0), 1.0)


def legacy_context_indices(config, epoch, sequence_length):
    mode = str(config.get("proposal_context_mode", "none")).strip().lower()
    disabled = {
        "",
        "none",
        "off",
        "false",
        "disabled",
        "legacy",
        "first_frame",
    }
    if mode in disabled:
        return None
    if mode not in {"strided", "strided_warmup"}:
        raise ValueError(f"Unknown proposal_context_mode: {mode}")
    if mode == "strided_warmup":
        until_epoch = config.get("proposal_context_until_epoch")
        if until_epoch is not None and epoch >= int(until_epoch):
            return None

    stride = max(1, int(config.get("proposal_context_stride", 1)))
    num_frames = config.get("proposal_context_num_frames")
    if num_frames is not None:
        num_frames = max(1, int(num_frames))
    max_frame = sequence_length - 1
    configured_max = config.get("proposal_context_max_frame")
    if configured_max is not None:
        max_frame = min(int(configured_max), sequence_length - 1)
    max_frame = max(0, max_frame)
    indices = list(range(0, max_frame + 1, stride))
    if num_frames is not None:
        indices = indices[:num_frames]
    return indices or [0]


def legacy_overshooting_weight(config, epoch, run_dynamics, beta_dyn):
    if not bool(config.get("latent_overshooting_enabled", False)):
        return 0.0
    if not run_dynamics:
        return 0.0
    effective_start = max(
        int(config["start_dyn_epoch"]),
        int(config.get("latent_overshooting_start_epoch", 10)),
    )
    if epoch < effective_start:
        return 0.0
    beta = float(config.get("latent_overshooting_beta", 0.0)) * beta_dyn
    ramp_epochs = max(
        0, int(config.get("latent_overshooting_ramp_epochs", 5))
    )
    if ramp_epochs <= 0:
        return beta
    ramp = min(1.0, float(epoch - effective_start + 1) / ramp_epochs)
    return beta * ramp


def legacy_epoch_state(config, epoch, sequence_length):
    start_epoch = int(config["start_dyn_epoch"])
    warmup_epoch = int(config["warmup_epoch"])
    stochastic_start = config.get("posterior_stochastic_start_epoch")
    if stochastic_start is None:
        deterministic = bool(config.get("deterministic_model", False))
    else:
        deterministic = epoch < int(stochastic_start)
    noisy = (
        bool(config.get("noisy_warmup_enabled", True))
        and not deterministic
        and epoch < warmup_epoch + 1
    )

    sequence_mode = str(
        config.get("sequence_encoder_mode", "legacy")
    ).strip().lower()
    if sequence_mode == "tracking":
        tracking = True
    elif sequence_mode == "framewise":
        tracking = False
    else:
        tracking = epoch >= start_epoch

    offset_warmup = int(config.get("offset_warmup_epochs", 0))
    offset_ramp = int(config.get("offset_warmup_ramp_epochs", 0))
    offset_scale = legacy_offset_scale(epoch, offset_warmup, offset_ramp)
    if bool(config.get("offset_warmup_force_framewise", True)):
        if epoch < offset_warmup:
            tracking = False
        elif (
            bool(
                config.get(
                    "offset_warmup_force_framewise_during_ramp", True
                )
            )
            and offset_scale < 1.0
        ):
            tracking = False

    dynamics_mode = str(
        config.get("dynamics_mode", "scheduled")
    ).strip().lower()
    if dynamics_mode == "none":
        run_dynamics = False
    elif dynamics_mode in {"always", "on", "true"}:
        run_dynamics = True
    else:
        run_dynamics = epoch >= start_epoch
    beta_dyn = legacy_dynamics_beta(
        epoch,
        config["beta_dyn"],
        start_epoch,
        int(config.get("beta_dyn_ramp_epochs", 0)),
    )

    freeze_epoch = config.get("proposal_freeze_epoch")
    if freeze_epoch is not None:
        freeze_epoch = int(freeze_epoch)
    return {
        "deterministic": deterministic,
        "warmup_active": epoch < warmup_epoch,
        "noisy": noisy,
        "run_dynamics": run_dynamics,
        "beta_dyn": beta_dyn,
        "use_tracking_encoder": tracking,
        "offset_scale": offset_scale,
        "proposal_freeze_active": (
            freeze_epoch is not None and epoch >= freeze_epoch
        ),
        "proposal_freeze_target": str(
            config.get("proposal_freeze_target", "full")
        ).strip().lower(),
        "proposal_context_indices": legacy_context_indices(
            config, epoch, sequence_length
        ),
        "latent_overshooting_weight": legacy_overshooting_weight(
            config, epoch, run_dynamics, beta_dyn
        ),
    }


@pytest.mark.parametrize("name", CONFIGS)
def test_every_configured_epoch_matches_the_independent_legacy_schedule(name):
    config = load_config(name)
    sequence_length = int(config["timestep_horizon"]) + 1
    for epoch in range(int(config["num_epochs"])):
        expected = legacy_epoch_state(config, epoch, sequence_length)
        actual = asdict(
            resolve_stage1_epoch_state(
                config,
                epoch,
                sequence_length=sequence_length,
            )
        )
        assert actual == expected, f"{name} diverged at epoch {epoch}"


def test_synthetic_schedule_exercises_ramps_context_and_always_on_dynamics():
    config = load_config("G")
    config.update(
        {
            "num_epochs": 12,
            "deterministic_model": False,
            "posterior_stochastic_start_epoch": 3,
            "warmup_epoch": 4,
            "sequence_encoder_mode": "tracking",
            "offset_warmup_epochs": 2,
            "offset_warmup_ramp_epochs": 4,
            "offset_warmup_force_framewise": True,
            "offset_warmup_force_framewise_during_ramp": True,
            "dynamics_mode": "always",
            "start_dyn_epoch": 5,
            "beta_dyn": 0.2,
            "beta_dyn_ramp_epochs": 4,
            "proposal_freeze_epoch": 7,
            "proposal_context_mode": "strided_warmup",
            "proposal_context_until_epoch": 6,
            "proposal_context_stride": 2,
            "proposal_context_num_frames": 3,
            "latent_overshooting_enabled": True,
            "latent_overshooting_start_epoch": 6,
            "latent_overshooting_ramp_epochs": 3,
            "latent_overshooting_beta": 0.5,
        }
    )
    for epoch in range(config["num_epochs"]):
        assert asdict(
            resolve_stage1_epoch_state(config, epoch, sequence_length=11)
        ) == legacy_epoch_state(config, epoch, sequence_length=11)


class TinyModel(torch.nn.Module):
    def __init__(self, factorized):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 3)
        self.dyn_module = torch.nn.Linear(2, 2)
        self.position_dyn_module = torch.nn.Linear(2, 2)
        self.uses_factorized_position_prior = factorized


def legacy_filter(
    state_dict,
    model,
    *,
    ignore_shape_mismatch,
    exclude_prefixes,
):
    shape_skips = []
    target_skips = []
    if getattr(model, "uses_factorized_position_prior", False):
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("dyn_module.")
        }
    if exclude_prefixes:
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith(tuple(exclude_prefixes))
        }
    if ignore_shape_mismatch:
        target = model.state_dict()
        filtered = {}
        for key, value in state_dict.items():
            if key not in target:
                target_skips.append(
                    {"key": key, "checkpoint_shape": tuple(value.shape)}
                )
            elif tuple(value.shape) == tuple(target[key].shape):
                filtered[key] = value
            else:
                shape_skips.append(
                    {
                        "key": key,
                        "checkpoint_shape": tuple(value.shape),
                        "model_shape": tuple(target[key].shape),
                    }
                )
        state_dict = filtered
    return state_dict, shape_skips, target_skips


@pytest.mark.parametrize("factorized", (False, True))
@pytest.mark.parametrize("ignore_shape_mismatch", (False, True))
@pytest.mark.parametrize("exclude_prefixes", ((), ("position_dyn_module.",)))
def test_checkpoint_filter_matches_independent_legacy_implementation(
    factorized, ignore_shape_mismatch, exclude_prefixes
):
    model = TinyModel(factorized)
    state = {key: value.clone() for key, value in model.state_dict().items()}
    state["encoder.weight"] = torch.zeros(4, 2)
    state["source_only.weight"] = torch.zeros(1)
    expected = legacy_filter(
        state,
        model,
        ignore_shape_mismatch=ignore_shape_mismatch,
        exclude_prefixes=exclude_prefixes,
    )
    actual = filter_checkpoint_state_dict_for_weights_only(
        state,
        model,
        ignore_shape_mismatch=ignore_shape_mismatch,
        exclude_prefixes=exclude_prefixes,
    )
    assert actual[0].keys() == expected[0].keys()
    for key in actual[0]:
        assert torch.equal(actual[0][key], expected[0][key])
    assert actual[1:] == expected[1:]


Incompatible = namedtuple("Incompatible", "missing_keys unexpected_keys")


@pytest.mark.parametrize(
    "missing,unexpected,extra_prefixes",
    (
        ([], [], ()),
        (["dyn_module.weight"], [], ()),
        (["position_dyn_module.bias", "attribute_dyn_module.weight"], [], ()),
        (["custom.weight"], [], ("custom.",)),
        (["encoder.weight"], [], ()),
        ([], ["obsolete.weight"], ()),
    ),
)
def test_compatibility_classification_matches_historical_allowlist(
    missing, unexpected, extra_prefixes
):
    report = classify_weights_only_compatibility(
        Incompatible(missing, unexpected),
        allowed_missing_prefixes=extra_prefixes,
    )
    allowed = (
        "position_dyn_module.",
        "dyn_module.",
        "attribute_dyn_module.",
    ) + extra_prefixes
    expected_unexpected_missing = tuple(
        key for key in missing if not key.startswith(allowed)
    )
    assert report.unexpected_missing_keys == expected_unexpected_missing
    assert report.unexpected_keys == tuple(unexpected)
    assert report.compatible == (
        not expected_unexpected_missing and not unexpected
    )
