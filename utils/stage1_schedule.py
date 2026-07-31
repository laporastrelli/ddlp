"""Pure epoch-state resolution shared by Stage-1 training entry points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from utils.latent_overshooting import latent_overshooting_weight_for_epoch
from utils.model_config import proposal_context_indices_for_epoch


def offset_scale_for_epoch(epoch, disabled_epochs=0, ramp_epochs=0):
    disabled_epochs = max(0, int(disabled_epochs))
    ramp_epochs = max(0, int(ramp_epochs))
    if epoch < disabled_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return float(min(1.0, (epoch - disabled_epochs + 1) / ramp_epochs))


def dynamics_beta_for_epoch(epoch, beta_max, start_epoch=0, ramp_epochs=0):
    if epoch < int(start_epoch):
        return 0.0
    ramp_epochs = max(0, int(ramp_epochs))
    if ramp_epochs == 0:
        return float(beta_max)
    progress = (float(epoch) - float(start_epoch)) / float(ramp_epochs)
    return float(beta_max) * min(max(progress, 0.0), 1.0)


def parse_optional_epoch(value, *, key):
    if value is None:
        return None
    value = int(value)
    if value < 0:
        raise ValueError(f"{key} must be non-negative or null")
    return value


@dataclass(frozen=True)
class Stage1EpochState:
    deterministic: bool
    warmup_active: bool
    noisy: bool
    run_dynamics: bool
    beta_dyn: float
    use_tracking_encoder: bool
    offset_scale: float
    proposal_freeze_active: bool
    proposal_freeze_target: str
    proposal_context_indices: Optional[List[int]]
    latent_overshooting_weight: float


def resolve_stage1_epoch_state(config, epoch, *, sequence_length=None):
    """Resolve all deterministic Stage-1 schedule decisions for one epoch."""
    epoch = int(epoch)
    start_dyn_epoch = int(config["start_dyn_epoch"])
    warmup_epoch = int(config["warmup_epoch"])

    stochastic_start = config.get("posterior_stochastic_start_epoch")
    if stochastic_start is None:
        deterministic = bool(config.get("deterministic_model", False))
    else:
        deterministic = epoch < int(stochastic_start)

    warmup_active = epoch < warmup_epoch
    noisy = (
        bool(config.get("noisy_warmup_enabled", True))
        and not deterministic
        and epoch < warmup_epoch + 1
    )

    sequence_mode = str(
        config.get("sequence_encoder_mode", "legacy")
    ).strip().lower()
    if sequence_mode == "tracking":
        use_tracking_encoder = True
    elif sequence_mode == "framewise":
        use_tracking_encoder = False
    else:
        use_tracking_encoder = epoch >= start_dyn_epoch

    offset_warmup_epochs = int(config.get("offset_warmup_epochs", 0))
    offset_ramp_epochs = int(config.get("offset_warmup_ramp_epochs", 0))
    offset_scale = offset_scale_for_epoch(
        epoch,
        disabled_epochs=offset_warmup_epochs,
        ramp_epochs=offset_ramp_epochs,
    )
    if bool(config.get("offset_warmup_force_framewise", True)):
        if epoch < offset_warmup_epochs:
            use_tracking_encoder = False
        elif (
            bool(
                config.get(
                    "offset_warmup_force_framewise_during_ramp", True
                )
            )
            and offset_scale < 1.0
        ):
            use_tracking_encoder = False

    dynamics_mode = str(
        config.get("dynamics_mode", "scheduled")
    ).strip().lower()
    if dynamics_mode == "none":
        run_dynamics = False
    elif dynamics_mode in {"always", "on", "true"}:
        run_dynamics = True
    else:
        run_dynamics = epoch >= start_dyn_epoch

    beta_dyn = dynamics_beta_for_epoch(
        epoch,
        config["beta_dyn"],
        start_epoch=start_dyn_epoch,
        ramp_epochs=int(config.get("beta_dyn_ramp_epochs", 0)),
    )

    proposal_freeze_epoch = parse_optional_epoch(
        config.get("proposal_freeze_epoch"),
        key="proposal_freeze_epoch",
    )
    proposal_freeze_active = (
        proposal_freeze_epoch is not None and epoch >= proposal_freeze_epoch
    )
    proposal_freeze_target = str(
        config.get("proposal_freeze_target", "full")
    ).strip().lower()
    context_indices = proposal_context_indices_for_epoch(
        config,
        epoch,
        sequence_length=sequence_length,
    )

    overshooting_weight = 0.0
    if bool(config.get("latent_overshooting_enabled", False)) and run_dynamics:
        overshooting_weight = latent_overshooting_weight_for_epoch(
            epoch,
            start_dyn_epoch=start_dyn_epoch,
            latent_overshooting_start_epoch=int(
                config.get("latent_overshooting_start_epoch", 10)
            ),
            latent_overshooting_ramp_epochs=int(
                config.get("latent_overshooting_ramp_epochs", 5)
            ),
            latent_overshooting_beta=float(
                config.get("latent_overshooting_beta", 0.0)
            ),
            beta_dyn_effective=beta_dyn,
        )

    return Stage1EpochState(
        deterministic=deterministic,
        warmup_active=warmup_active,
        noisy=noisy,
        run_dynamics=run_dynamics,
        beta_dyn=beta_dyn,
        use_tracking_encoder=use_tracking_encoder,
        offset_scale=offset_scale,
        proposal_freeze_active=proposal_freeze_active,
        proposal_freeze_target=proposal_freeze_target,
        proposal_context_indices=context_indices,
        latent_overshooting_weight=overshooting_weight,
    )
