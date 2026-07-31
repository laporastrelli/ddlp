import json
from pathlib import Path

import pytest

from train_ddlp import resolve_stage1_epoch_state as native_resolver
from train_ddlp_accelerate import (
    resolve_stage1_epoch_state as accelerate_resolver,
)
from utils.stage1_schedule import resolve_stage1_epoch_state


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "A": "configs/experiments/matrix_a_g/balls/A/seed_0.json",
    "B": "configs/experiments/matrix_a_g/balls/B/seed_0.json",
    "G": (
        "configs/experiments/matrix_a_g_row_g_v4_warmstart/balls/"
        "G_v4_warmstart/seed_0.json"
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


def load_config(name):
    with (REPO_ROOT / CONFIGS[name]).open() as handle:
        return json.load(handle)


def test_both_trainers_export_the_shared_resolver():
    assert native_resolver is resolve_stage1_epoch_state
    assert accelerate_resolver is resolve_stage1_epoch_state


@pytest.mark.parametrize("name", ("A", "B"))
def test_a_and_b_enable_legacy_tracking_and_dynamics_at_epoch_15(name):
    config = load_config(name)
    before = resolve_stage1_epoch_state(config, 14, sequence_length=11)
    active = resolve_stage1_epoch_state(config, 15, sequence_length=11)
    assert before.run_dynamics is False
    assert before.use_tracking_encoder is False
    assert before.beta_dyn == 0.0
    assert active.run_dynamics is True
    assert active.use_tracking_encoder is True
    assert active.beta_dyn == pytest.approx(0.1)


def test_g_schedule_preserves_immediate_tracking_and_epoch_5_dynamics():
    config = load_config("G")
    epoch_0 = resolve_stage1_epoch_state(config, 0, sequence_length=11)
    epoch_5 = resolve_stage1_epoch_state(config, 5, sequence_length=11)
    assert epoch_0.deterministic is False
    assert epoch_0.warmup_active is False
    assert epoch_0.noisy is False
    assert epoch_0.use_tracking_encoder is True
    assert epoch_0.offset_scale == 1.0
    assert epoch_0.proposal_freeze_active is True
    assert epoch_0.run_dynamics is False
    assert epoch_5.run_dynamics is True
    assert epoch_5.beta_dyn == pytest.approx(0.1)


@pytest.mark.parametrize("name", ("fixed_ae", "framewise_ae"))
def test_ae_offset_and_freeze_boundaries(name):
    config = load_config(name)
    states = {
        epoch: resolve_stage1_epoch_state(config, epoch, sequence_length=31)
        for epoch in (19, 20, 24, 25, 29, 30, 149)
    }
    assert states[19].offset_scale == 0.0
    assert states[19].use_tracking_encoder is False
    assert states[20].offset_scale == pytest.approx(0.2)
    assert states[20].use_tracking_encoder is True
    assert states[24].offset_scale == 1.0
    assert states[25].offset_scale == 1.0
    assert states[29].proposal_freeze_active is False
    assert states[30].proposal_freeze_active is True
    assert states[30].proposal_freeze_target == "heatmap"
    assert all(state.deterministic for state in states.values())
    assert all(not state.run_dynamics for state in states.values())


def test_stochastic_warmup_keeps_the_historical_extra_noisy_epoch():
    config = load_config("A")
    epoch_0 = resolve_stage1_epoch_state(config, 0)
    epoch_1 = resolve_stage1_epoch_state(config, 1)
    epoch_2 = resolve_stage1_epoch_state(config, 2)
    assert epoch_0.warmup_active is True and epoch_0.noisy is True
    assert epoch_1.warmup_active is False and epoch_1.noisy is True
    assert epoch_2.warmup_active is False and epoch_2.noisy is False


def test_overshooting_weight_uses_effective_dynamics_beta_and_ramp():
    config = load_config("G")
    config.update(
        {
            "latent_overshooting_enabled": True,
            "latent_overshooting_start_epoch": 5,
            "latent_overshooting_ramp_epochs": 2,
            "latent_overshooting_beta": 0.5,
        }
    )
    epoch_4 = resolve_stage1_epoch_state(config, 4)
    epoch_5 = resolve_stage1_epoch_state(config, 5)
    epoch_6 = resolve_stage1_epoch_state(config, 6)
    assert epoch_4.latent_overshooting_weight == 0.0
    assert epoch_5.latent_overshooting_weight == pytest.approx(0.025)
    assert epoch_6.latent_overshooting_weight == pytest.approx(0.05)
