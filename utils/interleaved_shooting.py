"""Sparse variational multiple-shooting utilities for DDLP.

The native DDLP objective is retained for the first ``cond_steps + 1``
frames.  The final frame of that prefix is the first posterior shooting
anchor.  Later frames are either filtering-posterior anchors or samples from
the learned prior.  In particular, non-anchor images are used only as
reconstruction targets and are never passed to the encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping

import torch
from torch.distributions import Beta

from utils.loss_functions import (
    calc_kl_beta_dist,
    calc_kl_diag_gaussians,
    calc_reconstruction_loss,
)


NATIVE_REGIMES = {"native", "native_ddlp"}
INTERLEAVED_REGIMES = {
    "interleaved",
    "sparse_variational_multiple_shooting",
}

A_SHOOTING_FIELDS = (
    "position",
    "scale",
    "presence",
    "depth",
    "content",
    "background",
)
G_POSITION_SHOOTING_FIELDS = ("position",)
B_DYNAMIC_SHOOTING_FIELDS = (
    "position",
    "scale",
    "content",
    "background",
)
V2_POSITION_SHOOTING_FIELDS = ("position",)


def normalize_probabilistic_regime(value) -> str:
    value = "native" if value is None else str(value).strip().lower()
    if value in NATIVE_REGIMES:
        return "native"
    if value in INTERLEAVED_REGIMES:
        return "interleaved"
    raise ValueError(
        "probabilistic_regime must be 'native' or 'interleaved', "
        f"got {value!r}"
    )


def expected_shooting_state_fields(config: Mapping) -> tuple[str, ...]:
    prior = str(
        config.get(
            "resolved_position_prior_type",
            config.get("position_prior_type", config.get("dynamics_prior_type", "legacy")),
        )
    ).strip().lower()
    if prior == "legacy":
        return A_SHOOTING_FIELDS
    attribute_prior = str(
        config.get("attribute_prior_type", "static_broadcast")
    ).strip().lower()
    if attribute_prior in {"static_broadcast", "static", "none"}:
        return G_POSITION_SHOOTING_FIELDS
    fields = ["position", "content", "background"]
    if attribute_prior in {"all_native", "all", "legacy_all"}:
        if bool(config.get("use_scale", True)):
            fields.insert(1, "scale")
        if bool(config.get("use_transparency", True)):
            fields.insert(-2, "presence")
        if bool(config.get("use_depth", True)):
            fields.insert(-2, "depth")
    return tuple(fields)


def _normalize_schedule_mode(value) -> str:
    value = str(value or "regular_anchors").strip().lower()
    aliases = {
        "regular": "regular_anchors",
        "regular_anchors": "regular_anchors",
        "fixed": "regular_anchors",
        "random": "random_prior_blocks",
        "random_blocks": "random_prior_blocks",
        "random_prior_blocks": "random_prior_blocks",
    }
    if value not in aliases:
        raise ValueError(
            "shooting_schedule_mode must be 'regular_anchors' or "
            f"'random_prior_blocks', got {value!r}"
        )
    return aliases[value]


def _as_positive_int_tuple(value, *, name):
    if isinstance(value, (int, float)):
        value = [value]
    values = tuple(int(item) for item in value)
    if not values or any(item <= 0 for item in values):
        raise ValueError(f"{name} must contain positive integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates")
    return values


def enumerate_prior_block_placements(
    dynamic_start: int,
    dynamic_stop: int,
    block_lengths,
    *,
    min_posterior_gap: int = 1,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Enumerate ordered, non-overlapping prior-block placements.

    ``dynamic_stop`` is exclusive.  Blocks are represented as ``(start,
    length)`` pairs and consecutive blocks contain at least
    ``min_posterior_gap`` posterior frames between them.
    """
    dynamic_start = int(dynamic_start)
    dynamic_stop = int(dynamic_stop)
    min_posterior_gap = int(min_posterior_gap)
    lengths = tuple(int(length) for length in block_lengths)
    if dynamic_stop <= dynamic_start:
        raise ValueError("dynamic_stop must exceed dynamic_start")
    if min_posterior_gap < 0:
        raise ValueError("min_posterior_gap must be non-negative")
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("block_lengths must contain positive integers")

    placements = []

    def extend(block_index, earliest_start, blocks):
        if block_index == len(lengths):
            placements.append(tuple(blocks))
            return
        length = lengths[block_index]
        latest_start = dynamic_stop - length
        for start in range(earliest_start, latest_start + 1):
            extend(
                block_index + 1,
                start + length + min_posterior_gap,
                blocks + [(start, length)],
            )

    extend(0, dynamic_start, [])
    return tuple(placements)


def sample_random_prior_block_schedule(
    resolved_config: Mapping,
    *,
    schedule_seed: int,
) -> dict:
    """Draw one deterministic-from-seed randomized prior-block schedule."""
    if resolved_config.get("shooting_schedule_mode") != "random_prior_blocks":
        raise ValueError("Random block sampling requires random_prior_blocks mode")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(schedule_seed))
    counts = tuple(resolved_config["shooting_num_blocks"])
    probabilities = torch.tensor(
        resolved_config["shooting_num_blocks_prob"], dtype=torch.float64
    )
    count_index = int(
        torch.multinomial(probabilities, 1, generator=generator).item()
    )
    num_blocks = counts[count_index]
    lengths = tuple(resolved_config["shooting_block_lengths"])
    dynamic_start = int(resolved_config["shooting_dynamic_start"])
    dynamic_stop = int(resolved_config["shooting_dynamic_stop"])
    min_gap = int(resolved_config["shooting_min_posterior_gap"])

    feasible = []
    for selected_lengths in product(lengths, repeat=num_blocks):
        placements = enumerate_prior_block_placements(
            dynamic_start,
            dynamic_stop,
            selected_lengths,
            min_posterior_gap=min_gap,
        )
        if placements:
            feasible.append((selected_lengths, placements))
    if not feasible:
        raise RuntimeError(
            f"No feasible random shooting schedule for {num_blocks} blocks"
        )
    length_index = int(
        torch.randint(len(feasible), (1,), generator=generator).item()
    )
    selected_lengths, placements = feasible[length_index]
    placement_index = int(
        torch.randint(len(placements), (1,), generator=generator).item()
    )
    blocks = placements[placement_index]
    prior_indices = tuple(
        index
        for start, length in blocks
        for index in range(start, start + length)
    )
    return {
        "blocks": blocks,
        "block_lengths": selected_lengths,
        "prior_indices": prior_indices,
        "num_blocks": num_blocks,
        "schedule_seed": int(schedule_seed),
    }


def empty_prior_block_schedule(*, schedule_seed: int) -> dict:
    """Return the empty schedule used by v2 teacher-forced batches."""
    return {
        "blocks": (),
        "block_lengths": (),
        "prior_indices": (),
        "num_blocks": 0,
        "schedule_seed": int(schedule_seed),
    }


def shooting_activation_fraction(resolved_config: Mapping, epoch: int) -> float:
    """Resolve the v2 fraction of batches that receive a shooting schedule."""
    if int(resolved_config.get("shooting_objective_version", 1)) < 2:
        return 1.0
    epoch = int(epoch)
    mode = str(resolved_config["shooting_activation_mode"])
    start = int(resolved_config["shooting_activation_start_epoch"])
    if mode == "none":
        return 0.0
    if mode == "abrupt":
        return 1.0 if epoch >= start else 0.0
    full = int(resolved_config["shooting_activation_full_epoch"])
    if epoch <= start:
        return 0.0
    return min(1.0, float(epoch - start) / float(full - start))


def stratified_shooting_batch_mask(
    num_batches: int,
    shooting_fraction: float,
) -> tuple[bool, ...]:
    """Select an exact, evenly spaced number of shooting batches."""
    num_batches = int(num_batches)
    shooting_fraction = float(shooting_fraction)
    if num_batches < 0:
        raise ValueError("num_batches must be non-negative")
    if not 0.0 <= shooting_fraction <= 1.0:
        raise ValueError("shooting_fraction must lie in [0, 1]")
    if num_batches == 0:
        return ()
    count = int(round(shooting_fraction * num_batches))
    count = min(num_batches, max(0, count))
    mask = [False] * num_batches
    if count:
        for selected_index in range(count):
            batch_index = int(
                (selected_index + 0.5) * num_batches / float(count)
            )
            mask[min(batch_index, num_batches - 1)] = True
    if sum(mask) != count:
        raise RuntimeError("Stratified mask failed to select the target count")
    return tuple(mask)


def validate_interleaved_config(config: Mapping) -> dict:
    """Validate and return the resolved sparse-shooting configuration."""
    regime = normalize_probabilistic_regime(
        config.get("probabilistic_regime", "native")
    )
    if regime == "native":
        return {
            "probabilistic_regime": "native",
            "training_stage": "native_ddlp",
        }

    objective_version = int(config.get("shooting_objective_version", 1))
    if objective_version not in {1, 2}:
        raise ValueError("shooting_objective_version must be 1 or 2")

    redundant_keys = {
        "training_stage",
        "shooting_enabled",
        "shooting_future_frames",
        "shooting_context_frames",
        "shooting_anchor_start",
    }
    present_redundant = sorted(redundant_keys.intersection(config))
    if present_redundant:
        raise ValueError(
            "Interleaved configs derive stage and shooting boundaries from "
            "probabilistic_regime, cond_steps, and train_sequence_length; "
            f"remove redundant keys {present_redundant}"
        )

    if bool(config.get("latent_overshooting_enabled", False)):
        raise ValueError(
            "latent_overshooting_enabled cannot be combined with the "
            "interleaved probabilistic regime"
        )
    train_length = int(config.get("train_sequence_length", 0))
    cond_steps = int(config.get("cond_steps", 0))
    prior_history = int(config.get("timestep_horizon", 0))
    schedule_mode = _normalize_schedule_mode(
        config.get("shooting_schedule_mode", "regular_anchors")
    )
    if train_length <= cond_steps:
        raise ValueError(
            "train_sequence_length must be greater than cond_steps for "
            f"interleaved training, got {train_length} <= {cond_steps}"
        )
    if cond_steps != prior_history:
        raise ValueError(
            "The current interleaved implementation requires cond_steps "
            "to equal timestep_horizon so its native prefix and dynamics "
            "discounts align"
        )
    if str(config.get("recon_loss_type", "mse")).strip().lower() != "mse":
        raise ValueError(
            "The interleaved regime currently supports recon_loss_type='mse'"
        )
    if float(config.get("beta_dyn_rec", 1.0)) != 1.0:
        raise ValueError(
            "The interleaved regime currently requires beta_dyn_rec=1.0"
        )
    future_frames = train_length - cond_steps
    posterior = str(
        config.get("shooting_anchor_posterior", "filtering")
    ).strip().lower()
    if posterior != "filtering":
        raise ValueError(
            "Only filtering shooting anchors are implemented; got "
            f"{posterior!r}"
        )
    sample_mode = str(
        config.get("shooting_sample_mode", "rsample")
    ).strip().lower()
    if sample_mode not in {"rsample", "mean"}:
        raise ValueError(
            "shooting_sample_mode must be 'rsample' or 'mean', got "
            f"{sample_mode!r}"
        )
    tracking_seed = str(
        config.get(
            "shooting_anchor_tracking_seed", "predictive_prior_mean"
        )
    ).strip().lower()
    if objective_version == 1 and tracking_seed != "predictive_prior_mean":
        raise ValueError(
            "Only predictive_prior_mean anchor tracking is implemented"
        )
    bptt_mode = str(
        config.get("shooting_bptt_mode", "within_segment")
    ).strip().lower()
    if bptt_mode != "within_segment":
        raise ValueError("Only within_segment shooting BPTT is implemented")
    normalization = str(
        config.get("shooting_loss_normalization", "per_frame")
    ).strip().lower()
    if normalization != "per_frame":
        raise ValueError("Only per_frame shooting loss normalization is implemented")
    fields = tuple(
        str(field).strip().lower()
        for field in config.get(
            "shooting_state_fields", expected_shooting_state_fields(config)
        )
    )
    expected_fields = expected_shooting_state_fields(config)
    if objective_version == 1 and fields != expected_fields:
        raise ValueError(
            "shooting_state_fields do not match the selected prior: "
            f"expected={list(expected_fields)}, got={list(fields)}"
        )
    multiplier = float(config.get("shooting_anchor_kl_multiplier", 1.0))
    if multiplier < 0:
        raise ValueError("shooting_anchor_kl_multiplier must be non-negative")
    if objective_version == 2 and multiplier != 1.0:
        raise ValueError("shooting objective v2 requires anchor KL multiplier 1")
    resolved = {
        "probabilistic_regime": "interleaved",
        "training_stage": "sparse_variational_multiple_shooting",
        "train_sequence_length": train_length,
        "cond_steps": cond_steps,
        "future_frames": future_frames,
        "shooting_schedule_mode": schedule_mode,
        "shooting_anchor_posterior": posterior,
        "shooting_sample_mode": sample_mode,
        "shooting_detach_tracking_seed": bool(
            config.get("shooting_detach_tracking_seed", True)
        ),
        "shooting_bptt_mode": bptt_mode,
        "shooting_loss_normalization": normalization,
        "shooting_anchor_kl_multiplier": multiplier,
        "shooting_state_fields": fields,
        "shooting_objective_version": objective_version,
    }
    if objective_version == 1:
        resolved["shooting_anchor_tracking_seed"] = tracking_seed
    if objective_version == 2:
        if "shooting_anchor_tracking_seed" in config:
            raise ValueError(
                "shooting_anchor_tracking_seed is obsolete for v2; use the "
                "prior-frame, re-entry, and consecutive-anchor policies"
            )
        if schedule_mode != "random_prior_blocks":
            raise ValueError(
                "shooting_objective_version=2 requires random_prior_blocks"
            )
        prior_type = str(
            config.get(
                "resolved_position_prior_type",
                config.get("position_prior_type", "legacy"),
            )
        ).strip().lower()
        if prior_type == "legacy" or str(
            config.get("attribute_prior_type", "static_broadcast")
        ).strip().lower() != "all_native":
            raise ValueError(
                "shooting objective v2 currently implements factorized B "
                "with attribute_prior_type='all_native'"
            )
        if fields == V2_POSITION_SHOOTING_FIELDS:
            latent_scope = "position_only"
            expected_attribute_source = "posterior"
            expected_attribute_kl_scope = "all_dynamic_frames"
        elif fields == expected_fields:
            latent_scope = "full_state"
            expected_attribute_source = "prior"
            expected_attribute_kl_scope = "posterior_anchors"
        else:
            raise ValueError(
                "v2 shooting_state_fields must select either position-only "
                f"{list(V2_POSITION_SHOOTING_FIELDS)} or full B state "
                f"{list(expected_fields)}, got {list(fields)}"
            )

        def require_policy(key, expected):
            actual = str(config.get(key, expected)).strip().lower()
            if actual != expected:
                raise ValueError(f"{key} must be {expected!r}, got {actual!r}")
            return actual

        prior_seed = require_policy(
            "shooting_prior_frame_tracking_seed", "predictive_prior_mean"
        )
        reentry_seed = require_policy(
            "shooting_reentry_anchor_tracking_seed", "predictive_prior_mean"
        )
        consecutive_seed = require_policy(
            "shooting_consecutive_anchor_tracking_seed", "previous_posterior"
        )
        attribute_source = require_policy(
            "shooting_attribute_source", expected_attribute_source
        )
        attribute_kl_scope = require_policy(
            "shooting_attribute_kl_scope", expected_attribute_kl_scope
        )
        reconstruction_normalization = require_policy(
            "shooting_reconstruction_normalization", "fixed_sequence_length"
        )
        anchor_normalization = require_policy(
            "shooting_anchor_kl_normalization", "discounted_anchor_mean"
        )
        if not bool(config.get("shooting_apply_dynamic_discount", True)):
            raise ValueError("v2 requires shooting_apply_dynamic_discount=true")
        if not bool(config.get("shooting_position_bound_loss", True)):
            raise ValueError("v2 requires shooting_position_bound_loss=true")
        bound_weight = float(config.get("position_bound_loss_weight", 0.0))
        if abs(bound_weight - 0.01) > 1e-12:
            raise ValueError(
                "v2 B experiments require position_bound_loss_weight=0.01"
            )
        if not bool(config.get("shooting_empty_schedule_matches_native", True)):
            raise ValueError(
                "v2 requires shooting_empty_schedule_matches_native=true"
            )
        if latent_scope == "position_only":
            require_policy(
                "shooting_attribute_stop_gradient",
                "prior_frame_reconstruction_only",
            )
            require_policy(
                "shooting_attribute_history_source", "posterior"
            )
            require_policy(
                "shooting_attribute_position_conditioning", "hybrid"
            )
        activation = str(
            config.get("shooting_activation_mode", "abrupt")
        ).strip().lower()
        if activation not in {"none", "abrupt", "stratified_linear"}:
            raise ValueError(
                "shooting_activation_mode must be none, abrupt, or "
                "stratified_linear"
            )
        activation_start = int(
            config.get(
                "shooting_activation_start_epoch",
                config.get("start_dyn_epoch", 15),
            )
        )
        activation_full = int(
            config.get("shooting_activation_full_epoch", activation_start + 20)
        )
        if activation_start < 0:
            raise ValueError("shooting_activation_start_epoch must be non-negative")
        if activation == "stratified_linear" and activation_full <= activation_start:
            raise ValueError(
                "shooting_activation_full_epoch must exceed the start epoch"
            )
        resolved.update(
            {
                "shooting_latent_scope": latent_scope,
                "shooting_prior_frame_tracking_seed": prior_seed,
                "shooting_reentry_anchor_tracking_seed": reentry_seed,
                "shooting_consecutive_anchor_tracking_seed": consecutive_seed,
                "shooting_attribute_source": attribute_source,
                "shooting_attribute_kl_scope": attribute_kl_scope,
                "shooting_attribute_stop_gradient": (
                    "prior_frame_reconstruction_only"
                    if latent_scope == "position_only"
                    else "not_applicable"
                ),
                "shooting_attribute_history_source": (
                    "posterior"
                    if latent_scope == "position_only"
                    else "prior"
                ),
                "shooting_attribute_position_conditioning": "hybrid",
                "shooting_reconstruction_normalization": reconstruction_normalization,
                "shooting_anchor_kl_normalization": anchor_normalization,
                "shooting_apply_dynamic_discount": True,
                "shooting_position_bound_loss": True,
                "shooting_empty_schedule_matches_native": True,
                "shooting_activation_mode": activation,
                "shooting_activation_start_epoch": activation_start,
                "shooting_activation_full_epoch": activation_full,
            }
        )
    if schedule_mode == "regular_anchors":
        spacing = int(config.get("shooting_anchor_spacing", 0))
        if spacing < 1 or spacing > future_frames:
            raise ValueError(
                "shooting_anchor_spacing must lie in [1, future_frames], got "
                f"spacing={spacing}, future_frames={future_frames}"
            )
        resolved["shooting_anchor_spacing"] = spacing
        return resolved

    if "shooting_anchor_spacing" in config:
        raise ValueError(
            "shooting_anchor_spacing is mutually exclusive with "
            "shooting_schedule_mode='random_prior_blocks'"
        )
    if train_length != prior_history + 1:
        raise ValueError(
            "random_prior_blocks requires train_sequence_length == "
            "timestep_horizon + 1, got "
            f"{train_length} != {prior_history + 1}"
        )
    num_static = int(config.get("num_static_frames", 0))
    dynamic_start = num_static
    # The final native frame is a mandatory posterior reset.  Consequently,
    # [num_static_frames, timestep_horizon) is the randomized mask domain.
    dynamic_stop = prior_history
    if dynamic_start < 1 or dynamic_stop <= dynamic_start:
        raise ValueError(
            "random_prior_blocks requires at least one maskable dynamic "
            f"frame, got num_static_frames={num_static}, "
            f"timestep_horizon={prior_history}"
        )
    block_lengths = _as_positive_int_tuple(
        config.get("shooting_block_lengths", (2, 3)),
        name="shooting_block_lengths",
    )
    num_blocks = _as_positive_int_tuple(
        config.get("shooting_num_blocks", (1, 2)),
        name="shooting_num_blocks",
    )
    probabilities = tuple(
        float(value)
        for value in config.get(
            "shooting_num_blocks_prob",
            [1.0 / len(num_blocks)] * len(num_blocks),
        )
    )
    if len(probabilities) != len(num_blocks):
        raise ValueError(
            "shooting_num_blocks_prob must match shooting_num_blocks"
        )
    if any(value < 0 for value in probabilities):
        raise ValueError("shooting_num_blocks_prob must be non-negative")
    probability_sum = sum(probabilities)
    if probability_sum <= 0 or abs(probability_sum - 1.0) > 1e-6:
        raise ValueError("shooting_num_blocks_prob must sum to 1")
    min_gap = int(config.get("shooting_min_posterior_gap", 1))
    if min_gap < 1:
        raise ValueError(
            "random_prior_blocks requires shooting_min_posterior_gap >= 1"
        )
    if not bool(config.get("shooting_terminal_posterior", True)):
        raise ValueError(
            "The randomized implementation requires a terminal posterior"
        )
    scope = str(config.get("shooting_schedule_scope", "batch")).lower()
    if scope != "batch":
        raise ValueError("Only batch-scoped random shooting is implemented")
    for count in num_blocks:
        feasible = any(
            enumerate_prior_block_placements(
                dynamic_start,
                dynamic_stop,
                lengths,
                min_posterior_gap=min_gap,
            )
            for lengths in product(block_lengths, repeat=count)
        )
        if not feasible:
            raise ValueError(
                f"No feasible placement for shooting_num_blocks={count}"
            )
    resolved.update(
        {
            "shooting_block_lengths": block_lengths,
            "shooting_num_blocks": num_blocks,
            "shooting_num_blocks_prob": probabilities,
            "shooting_min_posterior_gap": min_gap,
            "shooting_terminal_posterior": True,
            "shooting_schedule_scope": scope,
            "shooting_schedule_seed": int(
                config.get("shooting_schedule_seed", config.get("seed", 0))
            ),
            "shooting_dynamic_start": dynamic_start,
            "shooting_dynamic_stop": dynamic_stop,
            "shooting_terminal_index": prior_history,
        }
    )
    return resolved


def shooting_anchor_indices(
    train_sequence_length: int,
    cond_steps: int,
    anchor_spacing: int,
) -> tuple[int, ...]:
    train_sequence_length = int(train_sequence_length)
    cond_steps = int(cond_steps)
    anchor_spacing = int(anchor_spacing)
    if train_sequence_length <= cond_steps:
        raise ValueError("train_sequence_length must exceed cond_steps")
    if anchor_spacing < 1:
        raise ValueError("anchor_spacing must be positive")
    return tuple(range(cond_steps, train_sequence_length, anchor_spacing))


def shooting_frame_masks(
    train_sequence_length: int,
    cond_steps: int,
    anchor_spacing: int,
    *,
    device=None,
) -> dict[str, torch.Tensor]:
    anchors = shooting_anchor_indices(
        train_sequence_length, cond_steps, anchor_spacing
    )
    anchor_mask = torch.zeros(
        int(train_sequence_length), dtype=torch.bool, device=device
    )
    anchor_mask[list(anchors)] = True
    context_mask = torch.arange(
        int(train_sequence_length), device=device
    ) < int(cond_steps)
    prior_mask = (~context_mask) & (~anchor_mask)
    return {
        "context": context_mask,
        "anchor": anchor_mask,
        "prior_generated": prior_mask,
    }


def _reshape_sequence(value, batch: int, time: int):
    if value is None:
        return None
    return value.view(batch, time, *value.shape[1:])


def _last_time(value):
    return None if value is None else value[:, -1:]


def _sample_gaussian(mu, logvar, *, deterministic: bool, sample_mode: str):
    if deterministic or sample_mode == "mean":
        return mu
    return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)


def _sample_beta(alpha, beta, *, deterministic: bool, sample_mode: str):
    distribution = Beta(alpha.clamp_min(1e-5), beta.clamp_min(1e-5))
    if deterministic or sample_mode == "mean":
        return distribution.mean
    return distribution.rsample()


def _gaussian_kl_mean(mu_q, logvar_q, mu_p, logvar_p):
    kl = calc_kl_diag_gaussians(mu_q, logvar_q, mu_p, logvar_p)
    return kl.reshape(kl.shape[0], -1).sum(dim=1).mean()


def _beta_kl_mean(a_q, b_q, a_p, b_p):
    kl = calc_kl_beta_dist(a_q, b_q, a_p, b_p)
    return kl.reshape(kl.shape[0], -1).sum(dim=1).mean()


@dataclass
class _State:
    position: torch.Tensor
    scale: torch.Tensor
    presence: torch.Tensor
    depth: torch.Tensor
    content: torch.Tensor
    background: torch.Tensor


def _detach_state(state: _State) -> _State:
    return _State(
        position=state.position.detach(),
        scale=state.scale.detach(),
        presence=state.presence.detach(),
        depth=state.depth.detach(),
        content=state.content.detach(),
        background=state.background.detach(),
    )


def _detach_mapping_tensors(values: Mapping) -> dict:
    return {
        key: value.detach() if torch.is_tensor(value) else value
        for key, value in values.items()
    }


def _append(history: _State, state: _State) -> _State:
    return _State(
        position=torch.cat([history.position, state.position], dim=1),
        scale=torch.cat([history.scale, state.scale], dim=1),
        presence=torch.cat([history.presence, state.presence], dim=1),
        depth=torch.cat([history.depth, state.depth], dim=1),
        content=torch.cat([history.content, state.content], dim=1),
        background=torch.cat([history.background, state.background], dim=1),
    )


def _decode_state(model, state: _State):
    batch = state.position.shape[0]
    decoded = model.decode_all(
        state.position[:, -1],
        state.content[:, -1],
        state.background[:, -1],
        state.presence[:, -1],
        z_depth=state.depth[:, -1],
        z_scale=state.scale[:, -1],
    )
    decoded["rec"] = decoded["rec"].view(
        batch, 1, *decoded["rec"].shape[1:]
    )
    return decoded


def _context_state(model, output, batch: int, time: int):
    position = _reshape_sequence(output["z"], batch, time)
    if model.uses_factorized_position_prior:
        # Preserve the factorized prior's native posterior-mean history.
        position = _reshape_sequence(output["mu_q"], batch, time)
    return _State(
        position=position,
        scale=_reshape_sequence(output["z_scale_decode"], batch, time),
        presence=_reshape_sequence(output["obj_on"], batch, time),
        depth=_reshape_sequence(output["z_depth"], batch, time),
        content=_reshape_sequence(output["z_features"], batch, time),
        background=_reshape_sequence(output["z_bg"], batch, time),
    )


def _static_g_state(model, context_output, history: _State, num_static: int):
    content = context_output.get("z_features_static")
    if content is None:
        content = history.content[:, :num_static].mean(dim=1)
    scale = context_output.get("z_scale_static")
    if scale is None:
        scale = history.scale[:, :num_static].mean(dim=1)
    background = context_output.get("z_bg_static")
    if background is None:
        background = history.background[:, :num_static].mean(dim=1)
    return {
        "content": content,
        "scale": scale,
        "background": background,
        "presence": history.presence[:, -1],
        "depth": history.depth[:, -1],
    }


def _predict_factorized(model, history, static, environment_tokens):
    block = int(model.position_dyn_module.block_size)
    prior = model.position_dyn_module(
        history.position[:, -block:],
        scale=static["scale"],
        content=static["content"],
        environment_tokens=environment_tokens,
    )
    return {
        "mu": prior["mu"][:, -1:],
        "logvar": prior["logvar"][:, -1:],
        "diagnostics": prior.get("diagnostics", {}),
    }


def _predict_factorized_attributes(model, history, next_position):
    module = model.attribute_dyn_module
    if module is None:
        return None
    end = history.position.shape[1]
    start = max(0, end - int(module.history_length))
    positions = torch.cat([history.position, next_position], dim=1)
    output = module(
        positions[:, start + 1 : end + 1],
        history.scale[:, start:end],
        history.presence[:, start:end],
        history.depth[:, start:end],
        history.content[:, start:end],
        history.background[:, start:end],
    )
    return {
        "mu_features": output["mu_features"][:, -1:],
        "logvar_features": output["logvar_features"][:, -1:],
        "mu_background": output["mu_bg_features"][:, -1:],
        "logvar_background": output["logvar_bg_features"][:, -1:],
        "mu_scale": (
            None
            if output["mu_scale"] is None
            else output["mu_scale"][:, -1:]
        ),
        "logvar_scale": (
            None
            if output["logvar_scale"] is None
            else output["logvar_scale"][:, -1:]
        ),
        "mu_depth": (
            None
            if output["mu_depth"] is None
            else output["mu_depth"][:, -1:]
        ),
        "logvar_depth": (
            None
            if output["logvar_depth"] is None
            else output["logvar_depth"][:, -1:]
        ),
        "presence_alpha": (
            None
            if output["obj_on_a"] is None
            else output["obj_on_a"][:, -1:]
        ),
        "presence_beta": (
            None
            if output["obj_on_b"] is None
            else output["obj_on_b"][:, -1:]
        ),
    }


def _predict_legacy(model, history):
    block = int(model.dyn_module.particle_transformer.get_block_size())
    prior = model.dyn_module(
        history.position[:, -block:],
        history.scale[:, -block:],
        history.presence[:, -block:],
        history.depth[:, -block:],
        history.content[:, -block:],
        history.background[:, -block:],
    )
    return {
        key: _last_time(value)
        for key, value in prior.items()
    }


def _prior_state_factorized(
    prior,
    static,
    *,
    deterministic,
    sample_mode,
):
    position = _sample_gaussian(
        prior["mu"], prior["logvar"],
        deterministic=deterministic, sample_mode=sample_mode,
    )
    return _State(
        position=position,
        scale=static["scale"][:, None],
        presence=static["presence"][:, None],
        depth=static["depth"][:, None],
        content=static["content"][:, None],
        background=static["background"][:, None],
    )


def _prior_state_factorized_dynamic_attributes(
    position,
    attributes,
    history,
    *,
    deterministic,
    sample_mode,
):
    content = _sample_gaussian(
        attributes["mu_features"],
        attributes["logvar_features"],
        deterministic=deterministic,
        sample_mode=sample_mode,
    )
    background = _sample_gaussian(
        attributes["mu_background"],
        attributes["logvar_background"],
        deterministic=deterministic,
        sample_mode=sample_mode,
    )
    scale = (
        history.scale[:, -1:]
        if attributes["mu_scale"] is None
        else _sample_gaussian(
            attributes["mu_scale"],
            attributes["logvar_scale"],
            deterministic=deterministic,
            sample_mode=sample_mode,
        )
    )
    depth = (
        history.depth[:, -1:]
        if attributes["mu_depth"] is None
        else _sample_gaussian(
            attributes["mu_depth"],
            attributes["logvar_depth"],
            deterministic=deterministic,
            sample_mode=sample_mode,
        )
    )
    presence = (
        history.presence[:, -1:]
        if attributes["presence_alpha"] is None
        else _sample_beta(
            attributes["presence_alpha"],
            attributes["presence_beta"],
            deterministic=deterministic,
            sample_mode=sample_mode,
        )
    )
    return _State(
        position=position,
        scale=scale,
        presence=presence,
        depth=depth,
        content=content,
        background=background,
    )


def _prior_state_legacy(model, prior, *, deterministic, sample_mode):
    position = _sample_gaussian(
        prior["mu"], prior["logvar"],
        deterministic=deterministic, sample_mode=sample_mode,
    )
    scale = _sample_gaussian(
        prior["mu_scale"], prior["logvar_scale"],
        deterministic=deterministic, sample_mode=sample_mode,
    )
    depth = _sample_gaussian(
        prior["mu_depth"], prior["logvar_depth"],
        deterministic=deterministic, sample_mode=sample_mode,
    )
    content = _sample_gaussian(
        prior["mu_features"], prior["logvar_features"],
        deterministic=deterministic, sample_mode=sample_mode,
    )
    background = _sample_gaussian(
        prior["mu_bg_features"], prior["logvar_bg_features"],
        deterministic=deterministic, sample_mode=sample_mode,
    )
    presence = _sample_beta(
        prior["obj_on_a"], prior["obj_on_b"],
        deterministic=deterministic, sample_mode=sample_mode,
    )
    if not model.use_scale:
        scale = model.dyn_module._constant_scale_like(scale)
    if not model.use_depth:
        depth = torch.zeros_like(depth)
    if not model.use_transparency:
        presence = torch.ones_like(presence)
    return _State(position, scale, presence, depth, content, background)


def _anchor_kl_factorized(anchor_output, prior):
    return _gaussian_kl_mean(
        anchor_output["mu_q"],
        anchor_output["logvar_offset"],
        prior["mu"][:, 0],
        prior["logvar"][:, 0],
    )


def _anchor_kl_factorized_dynamic_attributes(
    model,
    anchor_output,
    position_prior,
    attribute_prior,
):
    loss = _anchor_kl_factorized(anchor_output, position_prior)
    loss = loss + _gaussian_kl_mean(
        anchor_output["mu_features"],
        anchor_output["logvar_features"],
        attribute_prior["mu_features"][:, 0],
        attribute_prior["logvar_features"][:, 0],
    )
    loss = loss + _gaussian_kl_mean(
        anchor_output["mu_bg"],
        anchor_output["logvar_bg"],
        attribute_prior["mu_background"][:, 0],
        attribute_prior["logvar_background"][:, 0],
    )
    if attribute_prior["mu_scale"] is not None:
        loss = loss + _gaussian_kl_mean(
            anchor_output["mu_scale"],
            anchor_output["logvar_scale"],
            attribute_prior["mu_scale"][:, 0],
            attribute_prior["logvar_scale"][:, 0],
        )
    if attribute_prior["mu_depth"] is not None:
        loss = loss + _gaussian_kl_mean(
            anchor_output["mu_depth"],
            anchor_output["logvar_depth"],
            attribute_prior["mu_depth"][:, 0],
            attribute_prior["logvar_depth"][:, 0],
        )
    if attribute_prior["presence_alpha"] is not None:
        loss = loss + _beta_kl_mean(
            anchor_output["obj_on_a"],
            anchor_output["obj_on_b"],
            attribute_prior["presence_alpha"][:, 0],
            attribute_prior["presence_beta"][:, 0],
        )
    return loss


def _anchor_kl_legacy(model, anchor_output, prior):
    loss = _gaussian_kl_mean(
        anchor_output["mu_q"], anchor_output["logvar_offset"],
        prior["mu"][:, 0], prior["logvar"][:, 0],
    )
    loss = loss + _gaussian_kl_mean(
        anchor_output["mu_features"], anchor_output["logvar_features"],
        prior["mu_features"][:, 0], prior["logvar_features"][:, 0],
    )
    loss = loss + _gaussian_kl_mean(
        anchor_output["mu_bg"], anchor_output["logvar_bg"],
        prior["mu_bg_features"][:, 0],
        prior["logvar_bg_features"][:, 0],
    )
    if model.use_scale:
        loss = loss + _gaussian_kl_mean(
            anchor_output["mu_scale"], anchor_output["logvar_scale"],
            prior["mu_scale"][:, 0], prior["logvar_scale"][:, 0],
        )
    if model.use_depth:
        loss = loss + _gaussian_kl_mean(
            anchor_output["mu_depth"], anchor_output["logvar_depth"],
            prior["mu_depth"][:, 0], prior["logvar_depth"][:, 0],
        )
    if model.use_transparency:
        loss = loss + _beta_kl_mean(
            anchor_output["obj_on_a"], anchor_output["obj_on_b"],
            prior["obj_on_a"][:, 0], prior["obj_on_b"][:, 0],
        )
    return loss


def _anchor_state(
    model,
    anchor_output,
    static,
    *,
    factorized,
):
    if factorized:
        # The posterior mean is the native history source for factorized
        # position priors.  The posterior sample is still used for decoding.
        history_position = anchor_output["mu_q"][:, None]
        decode_position = anchor_output["z"][:, None]
        history_state = _State(
            history_position,
            static["scale"][:, None],
            static["presence"][:, None],
            static["depth"][:, None],
            static["content"][:, None],
            static["background"][:, None],
        )
        decode_state = _State(
            decode_position,
            history_state.scale,
            history_state.presence,
            history_state.depth,
            history_state.content,
            history_state.background,
        )
        return history_state, decode_state
    state = _State(
        anchor_output["z"][:, None],
        anchor_output["z_scale_decode"][:, None],
        anchor_output["obj_on"][:, None],
        anchor_output["z_depth"][:, None],
        anchor_output["z_features"][:, None],
        anchor_output["z_bg"][:, None],
    )
    return state, state


def _anchor_state_factorized_dynamic_attributes(anchor_output):
    history_state = _State(
        position=anchor_output["mu_q"][:, None],
        scale=anchor_output["z_scale_decode"][:, None],
        presence=anchor_output["obj_on"][:, None],
        depth=anchor_output["z_depth"][:, None],
        content=anchor_output["z_features"][:, None],
        background=anchor_output["z_bg"][:, None],
    )
    decode_state = _State(
        position=anchor_output["z"][:, None],
        scale=history_state.scale,
        presence=history_state.presence,
        depth=history_state.depth,
        content=history_state.content,
        background=history_state.background,
    )
    return history_state, decode_state


def _attribute_kl_components(anchor_output, attribute_prior):
    components = {
        "content": _gaussian_kl_mean(
            anchor_output["mu_features"],
            anchor_output["logvar_features"],
            attribute_prior["mu_features"][:, 0],
            attribute_prior["logvar_features"][:, 0],
        ),
        "background": _gaussian_kl_mean(
            anchor_output["mu_bg"],
            anchor_output["logvar_bg"],
            attribute_prior["mu_background"][:, 0],
            attribute_prior["logvar_background"][:, 0],
        ),
    }
    if attribute_prior["mu_scale"] is not None:
        components["scale"] = _gaussian_kl_mean(
            anchor_output["mu_scale"],
            anchor_output["logvar_scale"],
            attribute_prior["mu_scale"][:, 0],
            attribute_prior["logvar_scale"][:, 0],
        )
    if attribute_prior["mu_depth"] is not None:
        components["depth"] = _gaussian_kl_mean(
            anchor_output["mu_depth"],
            anchor_output["logvar_depth"],
            attribute_prior["mu_depth"][:, 0],
            attribute_prior["logvar_depth"][:, 0],
        )
    if attribute_prior["presence_alpha"] is not None:
        components["presence"] = _beta_kl_mean(
            anchor_output["obj_on_a"],
            anchor_output["obj_on_b"],
            attribute_prior["presence_alpha"][:, 0],
            attribute_prior["presence_beta"][:, 0],
        )
    return components


def _sum_tensors(values, *, like):
    values = list(values)
    if not values:
        return torch.zeros((), device=like.device, dtype=like.dtype)
    return torch.stack(values).sum()


def _v2_discount(dynamic_discount, *, count, like):
    if dynamic_discount is None:
        return torch.ones(count, device=like.device, dtype=like.dtype)
    discount = torch.as_tensor(
        dynamic_discount, device=like.device, dtype=like.dtype
    ).flatten()[:count]
    if discount.numel() != count:
        raise ValueError(
            f"Expected at least {count} dynamic discounts, got "
            f"{torch.as_tensor(dynamic_discount).numel()}"
        )
    return discount


def _position_bound_violation(position_prior, *, include_history):
    value = position_prior.get("diagnostics", {}).get(
        "position_bound_violation"
    )
    if value is None:
        return None
    if value.ndim >= 4 and not include_history:
        value = value[:, -1:]
    return value


def _posterior_frame(
    model,
    frame,
    *,
    tracking_cache,
    tracking_seed,
    refinement_iter,
    detach_tracking_seed,
    deterministic,
    warmup,
    noisy,
    train_enc_prior,
    offset_scale,
):
    continuation = (
        _detach_mapping_tensors(tracking_cache)
        if detach_tracking_seed
        else dict(tracking_cache)
    )
    if tracking_seed is not None:
        continuation["kp_init"] = (
            tracking_seed.detach()
            if detach_tracking_seed
            else tracking_seed
        )
    return model(
        frame,
        x_prior=frame,
        deterministic=deterministic,
        warmup=warmup,
        noisy=noisy,
        bg_masks_from_fg=False,
        forward_dyn=False,
        train_enc_prior=train_enc_prior,
        num_static_frames=1,
        continuation_state=continuation,
        continuation_refinement_iter=bool(refinement_iter),
        apply_bg_shuffle=False,
        use_tracking_encoder=True,
        run_dynamics=False,
        offset_scale=offset_scale,
    )


def _position_only_states(anchor_output, rollout_position):
    history_state, posterior_decode_state = (
        _anchor_state_factorized_dynamic_attributes(anchor_output)
    )
    history_state = _State(
        position=rollout_position,
        scale=history_state.scale,
        presence=history_state.presence,
        depth=history_state.depth,
        content=history_state.content,
        background=history_state.background,
    )
    decode_state = _State(
        position=rollout_position,
        scale=posterior_decode_state.scale.detach(),
        presence=posterior_decode_state.presence.detach(),
        depth=posterior_decode_state.depth.detach(),
        content=posterior_decode_state.content.detach(),
        background=posterior_decode_state.background.detach(),
    )
    return history_state, decode_state


def _random_prior_blocks_v2_forward_and_loss(
    model,
    x,
    *,
    resolved_config,
    schedule_seed,
    shooting_active,
    dynamic_discount,
    deterministic,
    warmup,
    noisy,
    train_enc_prior,
    num_static_frames,
    apply_bg_shuffle,
    offset_scale,
    beta_kl,
    beta_dyn,
    beta_rec,
    beta_dyn_rec,
    kl_balance,
    recon_loss_type,
    recon_loss_func,
    proposal_context_indices,
    proposal_context_aggregate,
    proposal_context_scale_source,
):
    """Corrected v2 full-state or position-only randomized shooting ELBO."""
    batch, total_time = x.shape[:2]
    expected_time = int(resolved_config["train_sequence_length"])
    if total_time != expected_time:
        raise ValueError(
            f"Expected randomized shooting length {expected_time}, "
            f"got {total_time}"
        )
    prefix_time = int(num_static_frames)
    if prefix_time != int(resolved_config["shooting_dynamic_start"]):
        raise ValueError(
            "num_static_frames must equal the resolved randomized dynamic start"
        )
    if not model.uses_factorized_position_prior:
        raise ValueError("v2 randomized shooting requires a factorized position prior")
    if model.attribute_dyn_module is None:
        raise ValueError("v2 randomized shooting requires an attribute prior")

    schedule = (
        sample_random_prior_block_schedule(
            resolved_config, schedule_seed=int(schedule_seed)
        )
        if shooting_active
        else empty_prior_block_schedule(schedule_seed=int(schedule_seed))
    )
    prior_indices = set(schedule["prior_indices"])
    terminal_index = int(resolved_config["shooting_terminal_index"])
    if terminal_index in prior_indices:
        raise RuntimeError("The terminal posterior was sampled as a prior frame")
    position_only = (
        resolved_config["shooting_latent_scope"] == "position_only"
    )

    prefix_x = x[:, :prefix_time].contiguous()
    prefix_output = model(
        prefix_x,
        x_prior=prefix_x,
        deterministic=deterministic,
        warmup=warmup,
        noisy=noisy,
        bg_masks_from_fg=False,
        forward_dyn=False,
        train_enc_prior=train_enc_prior,
        num_static_frames=prefix_time,
        apply_bg_shuffle=apply_bg_shuffle,
        use_tracking_encoder=True,
        run_dynamics=False,
        offset_scale=offset_scale,
        proposal_context_indices=proposal_context_indices,
        proposal_context_aggregate=proposal_context_aggregate,
        proposal_context_scale_source=proposal_context_scale_source,
    )
    prefix_losses = model.calc_elbo_static(
        prefix_x,
        prefix_output,
        warmup=warmup,
        beta_kl=beta_kl,
        beta_rec=beta_rec,
        kl_balance=kl_balance,
        recon_loss_type=recon_loss_type,
        recon_loss_func=recon_loss_func,
        noisy=noisy,
    )
    history = _context_state(model, prefix_output, batch, prefix_time)
    static = _static_g_state(model, prefix_output, history, prefix_time)
    environment_tokens = None
    if hasattr(model.position_dyn_module, "encode_environment"):
        alpha = prefix_output.get("alpha_masks")
        background_masks = None
        if alpha is not None:
            alpha = alpha.view(batch, prefix_time, *alpha.shape[1:])
            background_masks = 1.0 - alpha.sum(dim=2).clamp(0.0, 1.0)
        environment_tokens = model.position_dyn_module.encode_environment(
            prefix_x,
            None if background_masks is None else background_masks,
        )

    tracking_cache = dict(prefix_output["continuation_state"])
    dynamic_recs = []
    position_kls = []
    position_kl_offsets = []
    attribute_kls = []
    attribute_kl_offsets = []
    attribute_components = {}
    anchor_displacements = []
    bound_violations = []
    posterior_indices = []
    shadow_posterior_indices = []
    tracking_seed_sources = {}
    tracking_seeds = {}
    position_prior_means = {}
    rollout_positions = {}
    shadow_posterior_positions = {}
    previous_was_prior = False
    detach_tracking_seed = bool(
        resolved_config["shooting_detach_tracking_seed"]
    )

    for time_index in range(prefix_time, total_time):
        dynamic_offset = time_index - prefix_time
        position_prior = _predict_factorized(
            model, history, static, environment_tokens
        )
        position_prior_means[time_index] = position_prior["mu"][:, 0].detach()
        bound_violation = _position_bound_violation(
            position_prior,
            include_history=(time_index == prefix_time),
        )
        if bound_violation is not None:
            bound_violations.append(bound_violation)
        frame = x[:, time_index : time_index + 1]

        if time_index in prior_indices:
            rollout_position = _sample_gaussian(
                position_prior["mu"],
                position_prior["logvar"],
                deterministic=deterministic,
                sample_mode=resolved_config["shooting_sample_mode"],
            )
            rollout_positions[time_index] = rollout_position.detach()
            if position_only:
                tracking_seed_sources[time_index] = "predictive_prior_mean"
                tracking_seeds[time_index] = position_prior["mu"][:, 0].detach()
                posterior_output = _posterior_frame(
                    model,
                    frame,
                    tracking_cache=tracking_cache,
                    tracking_seed=position_prior["mu"][:, 0],
                    refinement_iter=True,
                    detach_tracking_seed=detach_tracking_seed,
                    deterministic=deterministic,
                    warmup=warmup,
                    noisy=noisy,
                    train_enc_prior=train_enc_prior,
                    offset_scale=offset_scale,
                )
                shadow_posterior_indices.append(time_index)
                shadow_posterior_positions[time_index] = posterior_output[
                    "mu_q"
                ].detach()
                attribute_prior = _predict_factorized_attributes(
                    model, history, rollout_position
                )
                components = _attribute_kl_components(
                    posterior_output, attribute_prior
                )
                attribute_kls.append(_sum_tensors(
                    components.values(), like=position_prior["mu"]
                ))
                attribute_kl_offsets.append(dynamic_offset)
                for name, value in components.items():
                    attribute_components.setdefault(name, []).append(
                        (dynamic_offset, value)
                    )
                history_state, decode_state = _position_only_states(
                    posterior_output, rollout_position
                )
                history = _append(history, history_state)
                tracking_cache = dict(
                    posterior_output["continuation_state"]
                )
            else:
                attribute_prior = _predict_factorized_attributes(
                    model, history, rollout_position
                )
                prior_state = _prior_state_factorized_dynamic_attributes(
                    rollout_position,
                    attribute_prior,
                    history,
                    deterministic=deterministic,
                    sample_mode=resolved_config["shooting_sample_mode"],
                )
                history = _append(history, prior_state)
                decode_state = prior_state
            decoded = _decode_state(model, decode_state)
            previous_was_prior = True
        else:
            posterior_indices.append(time_index)
            if previous_was_prior:
                tracking_seed = position_prior["mu"][:, 0]
                tracking_seed_sources[time_index] = "predictive_prior_mean"
                refinement_iter = True
            else:
                tracking_seed = None
                tracking_seed_sources[time_index] = "previous_posterior"
                refinement_iter = False
            tracking_seeds[time_index] = (
                tracking_seed.detach()
                if tracking_seed is not None
                else tracking_cache["kp_init"].detach()
            )
            posterior_output = _posterior_frame(
                model,
                frame,
                tracking_cache=tracking_cache,
                tracking_seed=tracking_seed,
                refinement_iter=refinement_iter,
                detach_tracking_seed=detach_tracking_seed,
                deterministic=deterministic,
                warmup=warmup,
                noisy=noisy,
                train_enc_prior=train_enc_prior,
                offset_scale=offset_scale,
            )
            attribute_prior = _predict_factorized_attributes(
                model,
                history,
                posterior_output["mu_q"][:, None],
            )
            components = _attribute_kl_components(
                posterior_output, attribute_prior
            )
            attribute_kls.append(_sum_tensors(
                components.values(), like=position_prior["mu"]
            ))
            attribute_kl_offsets.append(dynamic_offset)
            for name, value in components.items():
                attribute_components.setdefault(name, []).append(
                    (dynamic_offset, value)
                )
            position_kls.append(
                _anchor_kl_factorized(posterior_output, position_prior)
            )
            position_kl_offsets.append(dynamic_offset)
            seed_for_displacement = (
                tracking_seed
                if tracking_seed is not None
                else tracking_cache["kp_init"]
            )
            anchor_displacements.append(
                (posterior_output["mu_q"] - seed_for_displacement)
                .pow(2)
                .sum(dim=-1)
                .sqrt()
                .mean()
            )
            history_state, decode_state = (
                _anchor_state_factorized_dynamic_attributes(posterior_output)
            )
            history = _detach_state(history)
            history = _append(history, history_state)
            tracking_cache = dict(posterior_output["continuation_state"])
            decoded = _decode_state(model, decode_state)
            previous_was_prior = False
        dynamic_recs.append(decoded["rec"])

    dynamic_rec_seq = torch.cat(dynamic_recs, dim=1)
    dynamic_target = x[:, prefix_time:]
    dynamic_rec_per_frame = calc_reconstruction_loss(
        dynamic_target.reshape(-1, *dynamic_target.shape[2:]),
        dynamic_rec_seq.reshape(-1, *dynamic_rec_seq.shape[2:]),
        loss_type="mse",
        reduction="none",
    ).view(batch, -1)
    discount = _v2_discount(
        dynamic_discount,
        count=total_time - prefix_time,
        like=dynamic_rec_per_frame,
    )
    dynamic_rec_weighted_sum = (
        dynamic_rec_per_frame * discount.unsqueeze(0)
    ).sum(dim=1).mean()
    loss_rec = (
        prefix_losses["loss_rec"] * float(prefix_time)
        + float(beta_dyn_rec) * dynamic_rec_weighted_sum
    ) / float(total_time)

    def discounted_mean(values, offsets):
        if not values:
            return torch.zeros(
                (), device=x.device, dtype=dynamic_rec_per_frame.dtype
            )
        weights = discount[torch.as_tensor(
            offsets, device=discount.device, dtype=torch.long
        )]
        numerator = torch.stack(values).mul(weights).sum()
        return numerator / weights.sum().clamp_min(1e-8)

    loss_kl_position = discounted_mean(position_kls, position_kl_offsets)
    loss_kl_attributes = discounted_mean(
        attribute_kls, attribute_kl_offsets
    )
    loss_kl_dyn = loss_kl_position + loss_kl_attributes
    component_means = {
        name: discounted_mean(
            [value for _, value in entries],
            [offset for offset, _ in entries],
        )
        for name, entries in attribute_components.items()
    }
    if bound_violations:
        loss_position_bound = torch.cat(
            [value.reshape(batch, -1) for value in bound_violations], dim=1
        ).square().mean()
    else:
        loss_position_bound = torch.zeros(
            (), device=x.device, dtype=loss_kl_dyn.dtype
        )
    loss = (
        float(beta_rec) * loss_rec
        + float(beta_kl) * prefix_losses["kl"]
        + float(beta_dyn) * loss_kl_dyn
        + float(model.position_bound_loss_weight) * loss_position_bound
        + prefix_losses["loss_proposal"]
    )

    full_rec = torch.cat(
        [
            prefix_output["rec"].view(
                batch,
                prefix_time,
                *prefix_output["rec"].shape[1:],
            ),
            dynamic_rec_seq,
        ],
        dim=1,
    )
    with torch.no_grad():
        psnr = -10.0 * torch.log10(
            torch.nn.functional.mse_loss(full_rec, x).clamp_min(1e-12)
        )
        prior_offsets = [index - prefix_time for index in sorted(prior_indices)]
        anchor_offsets = [
            index - prefix_time for index in posterior_indices
        ]
        prior_rec = (
            dynamic_rec_per_frame[:, prior_offsets].mean()
            if prior_offsets
            else torch.zeros((), device=x.device, dtype=x.dtype)
        )
        anchor_rec = dynamic_rec_per_frame[:, anchor_offsets].mean()
        anchor_displacement = (
            torch.stack(anchor_displacements).mean()
            if anchor_displacements
            else torch.zeros((), device=x.device, dtype=x.dtype)
        )
    losses = dict(prefix_losses)
    losses.update(
        {
            "loss": loss,
            "psnr": psnr,
            "loss_rec": loss_rec,
            "kl_dyn": loss_kl_dyn,
            "kl_dyn_position": loss_kl_position,
            "kl_dyn_attributes": loss_kl_attributes,
            "loss_position_bound": loss_position_bound,
            "shooting_anchor_kl": loss_kl_dyn,
            "shooting_position_anchor_kl": loss_kl_position,
            "shooting_attribute_kl": loss_kl_attributes,
            "shooting_anchor_displacement": anchor_displacement,
            "shooting_prior_frame_rec": prior_rec,
            "shooting_posterior_frame_rec": anchor_rec,
            "shooting_dynamic_discount_sum": discount.sum(),
            "shooting_anchor_discount_sum": discount[
                torch.as_tensor(
                    position_kl_offsets,
                    device=discount.device,
                    dtype=torch.long,
                )
            ].sum(),
            "shooting_attribute_discount_sum": discount[
                torch.as_tensor(
                    attribute_kl_offsets,
                    device=discount.device,
                    dtype=torch.long,
                )
            ].sum(),
            "shooting_reconstruction_denominator": torch.tensor(
                float(total_time), device=x.device, dtype=x.dtype
            ),
            "shooting_num_future_anchors": torch.tensor(
                len(posterior_indices), device=x.device, dtype=x.dtype
            ),
            "shooting_num_prior_frames": torch.tensor(
                len(prior_indices), device=x.device, dtype=x.dtype
            ),
            "shooting_num_blocks": torch.tensor(
                schedule["num_blocks"], device=x.device, dtype=x.dtype
            ),
            "shooting_num_position_kl_frames": torch.tensor(
                len(position_kls), device=x.device, dtype=x.dtype
            ),
            "shooting_num_attribute_kl_frames": torch.tensor(
                len(attribute_kls), device=x.device, dtype=x.dtype
            ),
            "shooting_schedule_active": torch.tensor(
                float(bool(shooting_active)), device=x.device, dtype=x.dtype
            ),
        }
    )
    for name, value in component_means.items():
        losses[f"shooting_attribute_kl_{name}"] = value
    output = dict(prefix_output)
    output["rec"] = full_rec.reshape(-1, *full_rec.shape[2:])
    output["shooting_anchor_indices"] = posterior_indices
    output["shooting_shadow_posterior_indices"] = shadow_posterior_indices
    output["shooting_prior_indices"] = sorted(prior_indices)
    output["shooting_blocks"] = list(schedule["blocks"])
    output["shooting_schedule_seed"] = int(schedule_seed)
    output["shooting_schedule_active"] = bool(shooting_active)
    output["shooting_tracking_seed_sources"] = tracking_seed_sources
    output["shooting_tracking_seeds"] = tracking_seeds
    output["shooting_position_prior_means"] = position_prior_means
    output["shooting_rollout_positions"] = rollout_positions
    output["shooting_shadow_posterior_positions"] = (
        shadow_posterior_positions
    )
    output["shooting_full_rec"] = full_rec
    output["dynamics_diagnostics"] = {
        "position_bound_violation": (
            torch.cat(bound_violations, dim=1)
            if bound_violations
            else None
        )
    }
    return output, losses


def _random_prior_blocks_forward_and_loss(
    model,
    x,
    *,
    resolved_config,
    schedule_seed,
    deterministic,
    warmup,
    noisy,
    train_enc_prior,
    num_static_frames,
    apply_bg_shuffle,
    offset_scale,
    beta_kl,
    beta_dyn,
    beta_rec,
    kl_balance,
    recon_loss_type,
    recon_loss_func,
    proposal_context_indices,
    proposal_context_aggregate,
    proposal_context_scale_source,
):
    batch, total_time = x.shape[:2]
    expected_time = int(resolved_config["train_sequence_length"])
    if total_time != expected_time:
        raise ValueError(
            f"Expected randomized shooting length {expected_time}, "
            f"got {total_time}"
        )
    prefix_time = int(num_static_frames)
    if prefix_time != int(resolved_config["shooting_dynamic_start"]):
        raise ValueError(
            "num_static_frames must equal the resolved randomized dynamic "
            "start"
        )
    schedule = sample_random_prior_block_schedule(
        resolved_config, schedule_seed=int(schedule_seed)
    )
    prior_indices = set(schedule["prior_indices"])
    if int(resolved_config["shooting_terminal_index"]) in prior_indices:
        raise RuntimeError("The terminal posterior was sampled as a prior frame")

    prefix_x = x[:, :prefix_time].contiguous()
    prefix_output = model(
        prefix_x,
        x_prior=prefix_x,
        deterministic=deterministic,
        warmup=warmup,
        noisy=noisy,
        bg_masks_from_fg=False,
        forward_dyn=False,
        train_enc_prior=train_enc_prior,
        num_static_frames=prefix_time,
        apply_bg_shuffle=apply_bg_shuffle,
        use_tracking_encoder=True,
        run_dynamics=False,
        offset_scale=offset_scale,
        proposal_context_indices=proposal_context_indices,
        proposal_context_aggregate=proposal_context_aggregate,
        proposal_context_scale_source=proposal_context_scale_source,
    )
    prefix_losses = model.calc_elbo_static(
        prefix_x,
        prefix_output,
        warmup=warmup,
        beta_kl=beta_kl,
        beta_rec=beta_rec,
        kl_balance=kl_balance,
        recon_loss_type=recon_loss_type,
        recon_loss_func=recon_loss_func,
        noisy=noisy,
    )
    history = _context_state(model, prefix_output, batch, prefix_time)
    factorized = bool(model.uses_factorized_position_prior)
    dynamic_attributes = bool(
        factorized and model.attribute_dyn_module is not None
    )
    static = (
        _static_g_state(model, prefix_output, history, prefix_time)
        if factorized
        else None
    )
    environment_tokens = None
    if factorized and hasattr(model.position_dyn_module, "encode_environment"):
        alpha = prefix_output.get("alpha_masks")
        background_masks = None
        if alpha is not None:
            alpha = alpha.view(batch, prefix_time, *alpha.shape[1:])
            background_masks = 1.0 - alpha.sum(dim=2).clamp(0.0, 1.0)
        environment_tokens = model.position_dyn_module.encode_environment(
            prefix_x,
            None if background_masks is None else background_masks,
        )

    tracking_cache = dict(prefix_output["continuation_state"])
    dynamic_recs = []
    anchor_kls = []
    anchor_displacements = []
    posterior_indices = []
    for time_index in range(prefix_time, total_time):
        position_prior = None
        attribute_prior = None
        prior = None
        if factorized:
            position_prior = _predict_factorized(
                model, history, static, environment_tokens
            )
        else:
            prior = _predict_legacy(model, history)

        if time_index in prior_indices:
            if factorized:
                next_position = _sample_gaussian(
                    position_prior["mu"],
                    position_prior["logvar"],
                    deterministic=deterministic,
                    sample_mode=resolved_config["shooting_sample_mode"],
                )
                if dynamic_attributes:
                    attribute_prior = _predict_factorized_attributes(
                        model, history, next_position
                    )
                    prior_state = _prior_state_factorized_dynamic_attributes(
                        next_position,
                        attribute_prior,
                        history,
                        deterministic=deterministic,
                        sample_mode=resolved_config["shooting_sample_mode"],
                    )
                else:
                    prior_state = _prior_state_factorized(
                        position_prior,
                        static,
                        deterministic=deterministic,
                        sample_mode=resolved_config["shooting_sample_mode"],
                    )
            else:
                prior_state = _prior_state_legacy(
                    model,
                    prior,
                    deterministic=deterministic,
                    sample_mode=resolved_config["shooting_sample_mode"],
                )
            history = _append(history, prior_state)
            decoded = _decode_state(model, prior_state)
        else:
            posterior_indices.append(time_index)
            if bool(resolved_config["shooting_detach_tracking_seed"]):
                continuation = _detach_mapping_tensors(tracking_cache)
            else:
                continuation = dict(tracking_cache)
            seed = (
                position_prior["mu"][:, 0]
                if factorized
                else prior["mu"][:, 0]
            )
            if bool(resolved_config["shooting_detach_tracking_seed"]):
                seed = seed.detach()
            continuation["kp_init"] = seed
            if factorized:
                continuation["scale_prev"] = (
                    history.scale[:, -1].detach()
                    if dynamic_attributes
                    else static["scale"].detach()
                )
            else:
                continuation["scale_prev"] = prior["mu_scale"][:, 0].detach()
            frame = x[:, time_index : time_index + 1]
            anchor_output = model(
                frame,
                x_prior=frame,
                deterministic=deterministic,
                warmup=warmup,
                noisy=noisy,
                bg_masks_from_fg=False,
                forward_dyn=False,
                train_enc_prior=train_enc_prior,
                num_static_frames=1,
                continuation_state=continuation,
                apply_bg_shuffle=False,
                use_tracking_encoder=True,
                run_dynamics=False,
                offset_scale=offset_scale,
            )
            if factorized and dynamic_attributes:
                attribute_prior = _predict_factorized_attributes(
                    model,
                    history,
                    anchor_output["mu_q"][:, None],
                )
                anchor_kl = _anchor_kl_factorized_dynamic_attributes(
                    model,
                    anchor_output,
                    position_prior,
                    attribute_prior,
                )
                history_state, decode_state = (
                    _anchor_state_factorized_dynamic_attributes(anchor_output)
                )
            elif factorized:
                anchor_kl = _anchor_kl_factorized(
                    anchor_output, position_prior
                )
                history_state, decode_state = _anchor_state(
                    model, anchor_output, static, factorized=True
                )
            else:
                anchor_kl = _anchor_kl_legacy(
                    model, anchor_output, prior
                )
                history_state, decode_state = _anchor_state(
                    model, anchor_output, static, factorized=False
                )
            anchor_kls.append(anchor_kl)
            anchor_displacements.append(
                (anchor_output["mu_q"] - seed)
                .pow(2)
                .sum(dim=-1)
                .sqrt()
                .mean()
            )
            history = _detach_state(history)
            history = _append(history, history_state)
            tracking_cache = dict(anchor_output["continuation_state"])
            decoded = _decode_state(model, decode_state)
        dynamic_recs.append(decoded["rec"])

    dynamic_rec_seq = torch.cat(dynamic_recs, dim=1)
    dynamic_target = x[:, prefix_time:]
    dynamic_rec_per_frame = calc_reconstruction_loss(
        dynamic_target.reshape(-1, *dynamic_target.shape[2:]),
        dynamic_rec_seq.reshape(-1, *dynamic_rec_seq.shape[2:]),
        loss_type="mse",
        reduction="none",
    ).view(batch, -1)
    dynamic_rec_sum = dynamic_rec_per_frame.sum(dim=1).mean()
    anchor_kl_sum = torch.stack(anchor_kls).sum()
    anchor_displacement = torch.stack(anchor_displacements).mean()
    loss_rec = (
        prefix_losses["loss_rec"] * float(prefix_time)
        + dynamic_rec_sum
    ) / float(total_time)
    loss_kl_dyn = anchor_kl_sum / float(total_time)
    loss = (
        float(beta_rec) * loss_rec
        + float(beta_kl) * prefix_losses["kl"]
        + float(beta_dyn)
        * float(resolved_config["shooting_anchor_kl_multiplier"])
        * loss_kl_dyn
        + prefix_losses["loss_proposal"]
    )
    full_rec = torch.cat(
        [
            prefix_output["rec"].view(
                batch,
                prefix_time,
                *prefix_output["rec"].shape[1:],
            ),
            dynamic_rec_seq,
        ],
        dim=1,
    )
    with torch.no_grad():
        psnr = -10.0 * torch.log10(
            torch.nn.functional.mse_loss(full_rec, x).clamp_min(1e-12)
        )
    losses = dict(prefix_losses)
    losses.update(
        {
            "loss": loss,
            "psnr": psnr,
            "loss_rec": loss_rec,
            "kl_dyn": loss_kl_dyn,
            "shooting_anchor_kl": anchor_kl_sum,
            "shooting_anchor_displacement": anchor_displacement,
            "shooting_num_future_anchors": torch.tensor(
                len(anchor_kls), device=x.device, dtype=x.dtype
            ),
            "shooting_num_prior_frames": torch.tensor(
                len(prior_indices), device=x.device, dtype=x.dtype
            ),
            "shooting_num_blocks": torch.tensor(
                schedule["num_blocks"], device=x.device, dtype=x.dtype
            ),
        }
    )
    output = dict(prefix_output)
    output["rec"] = full_rec.reshape(-1, *full_rec.shape[2:])
    output["shooting_anchor_indices"] = posterior_indices
    output["shooting_prior_indices"] = sorted(prior_indices)
    output["shooting_blocks"] = list(schedule["blocks"])
    output["shooting_schedule_seed"] = int(schedule_seed)
    output["shooting_full_rec"] = full_rec
    return output, losses


def interleaved_forward_and_loss(
    model,
    x,
    *,
    resolved_config: Mapping,
    deterministic: bool,
    warmup: bool,
    noisy: bool,
    train_enc_prior: bool,
    num_static_frames: int,
    apply_bg_shuffle: bool,
    offset_scale: float,
    beta_kl: float,
    beta_dyn: float,
    beta_rec: float,
    beta_dyn_rec: float,
    kl_balance: float,
    recon_loss_type: str,
    recon_loss_func,
    schedule_seed=None,
    shooting_active=True,
    dynamic_discount=None,
    proposal_context_indices=None,
    proposal_context_aggregate="pool_nms",
    proposal_context_scale_source="selected_context",
):
    """Run and score one interleaved multiple-shooting training batch."""
    if str(recon_loss_type).strip().lower() != "mse":
        raise ValueError("Interleaved shooting currently supports MSE only")
    if float(beta_dyn_rec) != 1.0:
        raise ValueError(
            "Interleaved shooting currently requires beta_dyn_rec=1.0 "
            "for uniform per-frame reconstruction supervision"
        )
    schedule_mode = str(
        resolved_config.get("shooting_schedule_mode", "regular_anchors")
    )
    if schedule_mode == "random_prior_blocks":
        if schedule_seed is None:
            schedule_seed = int(resolved_config["shooting_schedule_seed"])
        if int(resolved_config.get("shooting_objective_version", 1)) == 2:
            return _random_prior_blocks_v2_forward_and_loss(
                model,
                x,
                resolved_config=resolved_config,
                schedule_seed=int(schedule_seed),
                shooting_active=bool(shooting_active),
                dynamic_discount=dynamic_discount,
                deterministic=deterministic,
                warmup=warmup,
                noisy=noisy,
                train_enc_prior=train_enc_prior,
                num_static_frames=num_static_frames,
                apply_bg_shuffle=apply_bg_shuffle,
                offset_scale=offset_scale,
                beta_kl=beta_kl,
                beta_dyn=beta_dyn,
                beta_rec=beta_rec,
                beta_dyn_rec=beta_dyn_rec,
                kl_balance=kl_balance,
                recon_loss_type=recon_loss_type,
                recon_loss_func=recon_loss_func,
                proposal_context_indices=proposal_context_indices,
                proposal_context_aggregate=proposal_context_aggregate,
                proposal_context_scale_source=proposal_context_scale_source,
            )
        if not shooting_active:
            raise ValueError(
                "Empty schedules are only supported by shooting objective v2"
            )
        return _random_prior_blocks_forward_and_loss(
            model,
            x,
            resolved_config=resolved_config,
            schedule_seed=int(schedule_seed),
            deterministic=deterministic,
            warmup=warmup,
            noisy=noisy,
            train_enc_prior=train_enc_prior,
            num_static_frames=num_static_frames,
            apply_bg_shuffle=apply_bg_shuffle,
            offset_scale=offset_scale,
            beta_kl=beta_kl,
            beta_dyn=beta_dyn,
            beta_rec=beta_rec,
            kl_balance=kl_balance,
            recon_loss_type=recon_loss_type,
            recon_loss_func=recon_loss_func,
            proposal_context_indices=proposal_context_indices,
            proposal_context_aggregate=proposal_context_aggregate,
            proposal_context_scale_source=proposal_context_scale_source,
        )
    batch, total_time = x.shape[:2]
    expected_time = int(resolved_config["train_sequence_length"])
    if total_time != expected_time:
        raise ValueError(
            f"Expected interleaved sequence length {expected_time}, got {total_time}"
        )
    cond_steps = int(resolved_config["cond_steps"])
    prefix_time = cond_steps + 1
    spacing = int(resolved_config["shooting_anchor_spacing"])
    sample_mode = str(resolved_config["shooting_sample_mode"])
    factorized = bool(model.uses_factorized_position_prior)

    prefix_x = x[:, :prefix_time].contiguous()
    prefix_output = model(
        prefix_x,
        x_prior=prefix_x,
        deterministic=deterministic,
        warmup=warmup,
        noisy=noisy,
        bg_masks_from_fg=False,
        forward_dyn=True,
        train_enc_prior=train_enc_prior,
        num_static_frames=num_static_frames,
        apply_bg_shuffle=apply_bg_shuffle,
        use_tracking_encoder=True,
        run_dynamics=True,
        offset_scale=offset_scale,
        proposal_context_indices=proposal_context_indices,
        proposal_context_aggregate=proposal_context_aggregate,
        proposal_context_scale_source=proposal_context_scale_source,
    )
    prefix_losses = model.calc_elbo(
        prefix_x,
        prefix_output,
        warmup=warmup,
        beta_kl=beta_kl,
        beta_dyn=beta_dyn,
        beta_rec=beta_rec,
        kl_balance=kl_balance,
        dynamic_discount=dynamic_discount,
        recon_loss_type=recon_loss_type,
        recon_loss_func=recon_loss_func,
        beta_dyn_rec=beta_dyn_rec,
        num_static=num_static_frames,
        noisy=noisy,
    )

    history = _context_state(model, prefix_output, batch, prefix_time)
    static = (
        _static_g_state(model, prefix_output, history, num_static_frames)
        if factorized
        else None
    )
    environment_tokens = None
    if factorized and hasattr(model.position_dyn_module, "encode_environment"):
        alpha = prefix_output.get("alpha_masks")
        background_masks = None
        if alpha is not None:
            alpha = alpha.view(batch, prefix_time, *alpha.shape[1:])
            background_masks = 1.0 - alpha.sum(dim=2).clamp(0.0, 1.0)
        environment_tokens = model.position_dyn_module.encode_environment(
            prefix_x[:, :num_static_frames],
            None
            if background_masks is None
            else background_masks[:, :num_static_frames],
        )

    tracking_cache = dict(prefix_output["continuation_state"])
    future_recs = []
    anchor_kls = []
    anchor_displacements = []
    anchor_indices = set(
        shooting_anchor_indices(total_time, cond_steps, spacing)
    )
    # The first future anchor is already included in the native prefix.
    anchor_indices.discard(cond_steps)

    for time_index in range(prefix_time, total_time):
        if factorized:
            prior = _predict_factorized(
                model, history, static, environment_tokens
            )
            prior_state = _prior_state_factorized(
                prior, static,
                deterministic=deterministic,
                sample_mode=sample_mode,
            )
        else:
            prior = _predict_legacy(model, history)
            prior_state = _prior_state_legacy(
                model, prior,
                deterministic=deterministic,
                sample_mode=sample_mode,
            )

        if time_index in anchor_indices:
            if bool(resolved_config["shooting_detach_tracking_seed"]):
                continuation = _detach_mapping_tensors(tracking_cache)
            else:
                continuation = dict(tracking_cache)
            seed = prior["mu"][:, 0]
            if bool(resolved_config["shooting_detach_tracking_seed"]):
                seed = seed.detach()
            continuation["kp_init"] = seed
            continuation["scale_prev"] = (
                static["scale"].detach()
                if factorized
                else prior["mu_scale"][:, 0].detach()
            )
            frame = x[:, time_index : time_index + 1]
            anchor_output = model(
                frame,
                x_prior=frame,
                deterministic=deterministic,
                warmup=warmup,
                noisy=noisy,
                bg_masks_from_fg=False,
                forward_dyn=False,
                train_enc_prior=train_enc_prior,
                num_static_frames=1,
                continuation_state=continuation,
                apply_bg_shuffle=False,
                use_tracking_encoder=True,
                run_dynamics=False,
                offset_scale=offset_scale,
            )
            anchor_kl = (
                _anchor_kl_factorized(anchor_output, prior)
                if factorized
                else _anchor_kl_legacy(model, anchor_output, prior)
            )
            anchor_kls.append(anchor_kl)
            anchor_displacements.append(
                (anchor_output["mu_q"] - prior["mu"][:, 0])
                .pow(2)
                .sum(dim=-1)
                .sqrt()
                .mean()
            )
            history_state, decode_state = _anchor_state(
                model, anchor_output, static, factorized=factorized
            )
            # End the preceding rollout segment.  The anchor posterior starts
            # a new differentiable segment, while the older lagged history is
            # retained only as detached conditioning context.
            history = _detach_state(history)
            history = _append(history, history_state)
            tracking_cache = dict(anchor_output["continuation_state"])
            decoded = _decode_state(model, decode_state)
        else:
            history = _append(history, prior_state)
            decoded = _decode_state(model, prior_state)
        future_recs.append(decoded["rec"])

    if future_recs:
        future_rec_seq = torch.cat(future_recs, dim=1)
        future_target = x[:, prefix_time:]
        future_rec_per_frame = calc_reconstruction_loss(
            future_target.reshape(-1, *future_target.shape[2:]),
            future_rec_seq.reshape(-1, *future_rec_seq.shape[2:]),
            loss_type="mse",
            reduction="none",
        ).view(batch, -1)
        future_rec_sum = future_rec_per_frame.sum(dim=1).mean()
    else:
        future_rec_seq = x[:, :0]
        future_rec_sum = torch.zeros((), device=x.device, dtype=x.dtype)
    if anchor_kls:
        future_anchor_kl_sum = torch.stack(anchor_kls).sum()
        mean_anchor_displacement = torch.stack(anchor_displacements).mean()
    else:
        future_anchor_kl_sum = torch.zeros((), device=x.device, dtype=x.dtype)
        mean_anchor_displacement = torch.zeros((), device=x.device, dtype=x.dtype)

    prefix_weight = float(prefix_time) / float(total_time)
    loss = prefix_weight * prefix_losses["loss"]
    loss = loss + float(beta_rec) * future_rec_sum / float(total_time)
    loss = loss + (
        float(beta_dyn)
        * float(resolved_config["shooting_anchor_kl_multiplier"])
        * future_anchor_kl_sum
        / float(total_time)
    )
    full_rec = torch.cat(
        [
            prefix_output["rec"].view(
                batch, prefix_time, *prefix_output["rec"].shape[1:]
            ),
            future_rec_seq,
        ],
        dim=1,
    )
    with torch.no_grad():
        psnr = -10.0 * torch.log10(
            torch.nn.functional.mse_loss(full_rec, x).clamp_min(1e-12)
        )

    prefix_sum_factor = float(prefix_time) if factorized else 1.0
    losses = dict(prefix_losses)
    losses.update(
        {
            "loss": loss,
            "psnr": psnr,
            "loss_rec": (
                prefix_losses["loss_rec"] * prefix_sum_factor
                + future_rec_sum
            )
            / float(total_time),
            "kl_dyn": (
                prefix_losses["kl_dyn"] * prefix_sum_factor
                + future_anchor_kl_sum
            )
            / float(total_time),
            "shooting_anchor_kl": future_anchor_kl_sum,
            "shooting_anchor_displacement": mean_anchor_displacement,
            "shooting_num_future_anchors": torch.tensor(
                len(anchor_kls), device=x.device, dtype=x.dtype
            ),
            "shooting_num_prior_frames": torch.tensor(
                sum(
                    1
                    for index in range(prefix_time, total_time)
                    if index not in anchor_indices
                ),
                device=x.device,
                dtype=x.dtype,
            ),
        }
    )
    output = dict(prefix_output)
    output["rec"] = full_rec.reshape(-1, *full_rec.shape[2:])
    output["shooting_anchor_indices"] = sorted(anchor_indices | {cond_steps})
    output["shooting_full_rec"] = full_rec
    return output, losses
