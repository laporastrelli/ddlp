"""Utilities for latent overshooting losses.

The first supported route is deliberately narrow and conservative: a
position-only overshooting KL for factorized DDLP position priors.  It keeps
the posterior/decoder architecture unchanged and trains the same position
prior that is already used for one-step dynamics.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch

from utils.loss_functions import calc_kl_diag_gaussians


def parse_latent_overshooting_horizons(value) -> list[int]:
    """Parse a JSON/list/string horizon specification into positive ints."""
    if value is None:
        return []
    if isinstance(value, str):
        pieces = [piece.strip() for piece in value.split(",")]
        horizons = [int(piece) for piece in pieces if piece]
    elif isinstance(value, Iterable):
        horizons = [int(horizon) for horizon in value]
    else:
        horizons = [int(value)]
    horizons = sorted(set(horizons))
    if any(horizon <= 0 for horizon in horizons):
        raise ValueError(
            "latent_overshooting_horizons must contain positive integers"
        )
    return horizons


def latent_overshooting_weight_for_epoch(
    epoch: int,
    *,
    start_dyn_epoch: int,
    latent_overshooting_start_epoch: int,
    latent_overshooting_ramp_epochs: int,
    latent_overshooting_beta: float,
    beta_dyn_effective: float = 1.0,
) -> float:
    """Return the epoch-specific scalar multiplying the overshooting KL.

    Overshooting never turns on before the ordinary dynamics KL.  The explicit
    overshooting start is therefore interpreted as:

        max(start_dyn_epoch, latent_overshooting_start_epoch)

    The ramp reaches one after ``latent_overshooting_ramp_epochs`` epochs.
    With start=10 and ramp=5, epochs 10..14 receive 0.2, 0.4, ..., 1.0.
    """
    effective_start = max(
        int(start_dyn_epoch),
        int(latent_overshooting_start_epoch),
    )
    if epoch < effective_start:
        return 0.0
    beta = float(latent_overshooting_beta) * float(beta_dyn_effective)
    ramp_epochs = max(0, int(latent_overshooting_ramp_epochs))
    if ramp_epochs <= 0:
        return beta
    ramp = min(1.0, float(epoch - effective_start + 1) / float(ramp_epochs))
    return beta * ramp


def _sequence_view(tensor: torch.Tensor, batch: int, time: int, slots: int):
    return tensor.view(batch, time, slots, *tensor.shape[1:])


def _static_slot_tensor(
    output: dict,
    *,
    static_key: str,
    sequence_key: str,
    batch: int,
    time: int,
    num_static: int,
):
    value = output.get(static_key, None)
    if value is not None:
        return value
    value = output.get(sequence_key, None)
    if value is None:
        return None
    value = value.view(batch, time, *value.shape[1:])
    return value[:, :num_static].mean(dim=1)


def _background_masks_from_alpha(
    output: dict,
    *,
    batch: int,
    time: int,
) -> torch.Tensor | None:
    alpha_masks = output.get("alpha_masks", None)
    if alpha_masks is None:
        return None
    if alpha_masks.ndim == 5:
        # [B*T,K,1,H,W]
        if alpha_masks.shape[0] != batch * time:
            return None
        alpha_masks = alpha_masks.view(batch, time, *alpha_masks.shape[1:])
    elif alpha_masks.ndim != 6:
        return None
    # [B,T,K,1,H,W] -> [B,T,1,H,W]
    return (1.0 - alpha_masks.sum(dim=2)).clamp(0.0, 1.0)


def _rollout_position_prior(
    position_prior,
    q_context: torch.Tensor,
    *,
    steps: int,
    block_size: int,
    scale,
    content,
    environment_tokens,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Roll out the position prior deterministically for ``steps``.

    Returns:
        q_rollout: context plus generated means.
        mu_next: final predicted mean [B,K,2].
        logvar_next: final predicted logvar [B,K,2].
    """
    q_rollout = q_context
    mu_next = None
    logvar_next = None
    for _ in range(int(steps)):
        prior_context = q_rollout[:, -block_size:]
        prior = position_prior(
            prior_context,
            scale=scale,
            content=content,
            environment_tokens=environment_tokens,
        )
        mu_next = prior["mu"][:, -1]
        logvar_next = prior["logvar"][:, -1]
        q_rollout = torch.cat([q_rollout, mu_next[:, None]], dim=1)
    return q_rollout, mu_next, logvar_next


def calc_position_latent_overshooting_kl(
    model,
    x_full: torch.Tensor,
    posterior_output: dict,
    *,
    horizons: Sequence[int],
    num_static: int,
    position_prior_lag: int,
    detach_posterior_anchor: bool = True,
    detach_posterior_target: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Route-A latent overshooting KL for position latents.

    The overshooting prior is rolled forward from posterior-inferred context
    positions, and compared against posterior position distributions at future
    horizons.  Detaching the anchor/target turns this into a clean auxiliary
    prior-learning term rather than a second posterior-shaping term.
    """
    horizons = parse_latent_overshooting_horizons(horizons)
    if not horizons:
        zero = torch.zeros((), device=x_full.device, dtype=x_full.dtype)
        return zero, {"latent_overshooting_kl": zero}
    if not getattr(model, "uses_factorized_position_prior", False):
        raise ValueError(
            "Position latent overshooting currently requires a factorized "
            "position prior."
        )
    if getattr(model, "position_dyn_module", None) is None:
        raise ValueError("Model has no position_dyn_module to overshoot.")

    batch, time = x_full.shape[:2]
    slots = int(model.n_kp_enc)
    max_horizon = max(horizons)
    num_static = int(num_static)
    if time <= num_static + max_horizon:
        raise ValueError(
            "Extended sequence is too short for latent overshooting: "
            f"time={time}, num_static={num_static}, max_horizon={max_horizon}"
        )

    mu_q = posterior_output["mu_q"].view(batch, time, slots, 2)
    logvar_q = posterior_output["logvar_offset"].view_as(mu_q)
    if detach_posterior_anchor:
        context_mu_q = mu_q.detach()
    else:
        context_mu_q = mu_q
    if detach_posterior_target:
        target_mu_q = mu_q.detach()
        target_logvar_q = logvar_q.detach()
    else:
        target_mu_q = mu_q
        target_logvar_q = logvar_q

    scale_for_prior = _static_slot_tensor(
        posterior_output,
        static_key="z_scale_static",
        sequence_key="z_scale_decode",
        batch=batch,
        time=time,
        num_static=num_static,
    )
    if detach_posterior_anchor and scale_for_prior is not None:
        scale_for_prior = scale_for_prior.detach()

    content_for_prior = _static_slot_tensor(
        posterior_output,
        static_key="z_features_static",
        sequence_key="z_features",
        batch=batch,
        time=time,
        num_static=num_static,
    )
    if detach_posterior_anchor and content_for_prior is not None:
        content_for_prior = content_for_prior.detach()

    environment_tokens = None
    position_prior = model.position_dyn_module
    if hasattr(position_prior, "encode_environment"):
        background_masks = _background_masks_from_alpha(
            posterior_output,
            batch=batch,
            time=time,
        )
        if background_masks is not None and detach_posterior_anchor:
            background_masks = background_masks.detach()
        environment_tokens = position_prior.encode_environment(
            x_full[:, :num_static],
            None
            if background_masks is None
            else background_masks[:, :num_static],
        )

    position_prior_lag = max(2, int(position_prior_lag))
    block_size = int(getattr(position_prior, "block_size", position_prior_lag))
    context_len = max(block_size, position_prior_lag)
    losses = []
    logs = {}
    anchors = range(num_static - 1, time - max_horizon)
    for horizon in horizons:
        horizon_losses = []
        for anchor in anchors:
            start = max(0, anchor - context_len + 1)
            q_context = context_mu_q[:, start : anchor + 1]
            if q_context.shape[1] < block_size:
                continue
            _, mu_pred, logvar_pred = _rollout_position_prior(
                position_prior,
                q_context,
                steps=horizon,
                block_size=block_size,
                scale=scale_for_prior,
                content=content_for_prior,
                environment_tokens=environment_tokens,
            )
            kl_slot = calc_kl_diag_gaussians(
                target_mu_q[:, anchor + horizon],
                target_logvar_q[:, anchor + horizon],
                mu_pred,
                logvar_pred,
            )
            horizon_losses.append(kl_slot.sum(dim=-1).mean())
        if horizon_losses:
            loss_h = torch.stack(horizon_losses).mean()
            losses.append(loss_h)
            logs[f"latent_overshooting_kl_h{horizon}"] = loss_h.detach()
    if not losses:
        zero = torch.zeros((), device=x_full.device, dtype=x_full.dtype)
        return zero, {"latent_overshooting_kl": zero}
    loss = torch.stack(losses).mean()
    logs["latent_overshooting_kl"] = loss.detach()
    return loss, logs
