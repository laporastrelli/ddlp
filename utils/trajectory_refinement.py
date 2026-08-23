"""Shared data and decoding helpers for one-shot trajectory refinement."""

from __future__ import annotations

import torch


NATIVE_DELTA_PRIORS = {
    "position_only_native_delta",
    "scale_conditioned_native_delta",
    "scale_content_conditioned_native_delta",
    "scale_pair_bias_native_delta",
    "scale_content_pair_bias_native_delta",
}


def resolved_position_prior_type(config):
    return str(
        config.get("resolved_position_prior_type")
        or config.get("position_prior_type")
        or ""
    ).strip().lower()


def require_native_delta_prior(config):
    prior_type = resolved_position_prior_type(config)
    if prior_type not in NATIVE_DELTA_PRIORS:
        raise ValueError(
            "Trajectory refinement is restricted to native-delta priors; "
            f"got {prior_type!r}"
        )
    return prior_type


def _posterior_positions(model, video, cond_steps):
    batch, sequence = video.shape[:2]
    num_static_frames = min(
        int(getattr(model, "num_static_frames", min(4, cond_steps))),
        int(sequence),
    )
    output = model(
        video,
        x_prior=video,
        deterministic=True,
        forward_dyn=False,
        num_static_frames=num_static_frames,
        use_tracking_encoder=True,
        run_dynamics=False,
        offset_scale=1.0,
    )
    return output["mu_q"].reshape(batch, sequence, model.n_kp_enc, 2)


def _assert_all_slots(values, model):
    if values.shape[2] != int(model.n_kp_enc):
        raise ValueError(
            "Refinement must preserve every encoder slot; got "
            f"K={values.shape[2]} and n_kp_enc={model.n_kp_enc}"
        )


def build_refiner_input_from_z_out(z_out, cond_steps, horizon):
    """Extract all-slot refiner inputs from one frozen-prior rollout."""
    cond_steps = int(cond_steps)
    horizon = int(horizon)
    q_all_prior = z_out["z_pos"]
    if q_all_prior.ndim != 4 or q_all_prior.shape[-1] != 2:
        raise ValueError(
            f"Expected z_pos [B,T,K,2], got {tuple(q_all_prior.shape)}"
        )
    if q_all_prior.shape[1] < cond_steps + horizon:
        raise ValueError(
            "Prior rollout is shorter than the requested refiner window: "
            f"T={q_all_prior.shape[1]}, cond_steps={cond_steps}, horizon={horizon}"
        )
    previous = slice(cond_steps - 1, cond_steps + horizon - 1)
    future = slice(cond_steps, cond_steps + horizon)
    return {
        "q_context": q_all_prior[:, :cond_steps],
        "q_context_last": q_all_prior[:, cond_steps - 1],
        "d_prior": q_all_prior[:, future] - q_all_prior[:, previous],
        "q_prior": q_all_prior[:, future],
        "static_scale": z_out["z_scale"][:, cond_steps - 1],
        "static_content": z_out["z_features"][:, cond_steps - 1],
        "object_on": z_out["z_obj_on"][:, cond_steps - 1],
        "background_context": z_out["z_bg_features"][:, cond_steps - 1],
        "z_out": z_out,
    }


def build_refiner_batch(model, video, cond_steps, horizon):
    """Build detached prior inputs and posterior residual targets for all slots."""
    cond_steps = int(cond_steps)
    horizon = int(horizon)
    if cond_steps < 2:
        raise ValueError("cond_steps must be at least two")
    if horizon < 1 or video.shape[1] < cond_steps + horizon:
        raise ValueError(
            "video must contain cond_steps + horizon frames; got "
            f"T={video.shape[1]}, cond_steps={cond_steps}, horizon={horizon}"
        )
    video = video[:, : cond_steps + horizon].contiguous()
    with torch.inference_mode():
        _, z_out = model.sample(
            video,
            cond_steps=cond_steps,
            num_steps=horizon,
            deterministic=True,
            bg_masks_from_fg=False,
            return_z=True,
            detach_z=True,
            decode=False,
        )
        q_posterior = _posterior_positions(model, video, cond_steps).detach()

    q_all_prior = z_out["z_pos"].detach()
    _assert_all_slots(q_all_prior, model)
    _assert_all_slots(q_posterior, model)
    inputs = build_refiner_input_from_z_out(z_out, cond_steps, horizon)
    previous = slice(cond_steps - 1, cond_steps + horizon - 1)
    future = slice(cond_steps, cond_steps + horizon)
    q_prior = inputs["q_prior"]
    d_prior = inputs["d_prior"]
    q_target = q_posterior[:, future]
    d_posterior = q_posterior[:, future] - q_posterior[:, previous]
    residual_target = d_posterior - d_prior

    return {
        **inputs,
        "d_posterior": d_posterior,
        "q_posterior": q_target,
        "residual_target": residual_target,
        "z_out": {key: value.detach() for key, value in z_out.items()},
    }


def build_refiner_features(batch):
    d_prior = batch["d_prior"]
    batch_size, horizon, objects = d_prior.shape[:3]

    def expand_object(value):
        if value.ndim == 2:
            value = value.unsqueeze(-1)
        return value[:, None].expand(-1, horizon, -1, -1)

    background = batch["background_context"]
    if background.ndim != 2:
        background = background.reshape(batch_size, -1)
    background = background[:, None, None].expand(
        -1, horizon, objects, -1
    )
    features = torch.cat(
        [
            d_prior,
            batch["q_prior"],
            expand_object(batch["q_context_last"]),
            expand_object(batch["static_scale"]),
            expand_object(batch["static_content"]),
            expand_object(batch["object_on"]),
            background,
        ],
        dim=-1,
    )
    return features


def refiner_input_dim(model):
    return (
        2  # prior displacement
        + 2  # integrated prior position
        + 2  # last conditioning position
        + 2  # static scale
        + int(model.learned_feature_dim)
        + 1  # object-on scalar
        + int(model.bg_learned_feature_dim)
    )


def apply_displacement_residual(q_context_last, d_prior, residual):
    if d_prior.shape != residual.shape:
        raise ValueError(
            f"d_prior and residual differ: {d_prior.shape} vs {residual.shape}"
        )
    if q_context_last.shape != d_prior[:, 0].shape:
        raise ValueError(
            "q_context_last must be [B,K,2] matching d_prior; got "
            f"{q_context_last.shape} and {d_prior.shape}"
        )
    refined_displacements = d_prior + residual
    refined_positions = q_context_last[:, None] + torch.cumsum(
        refined_displacements,
        dim=1,
    )
    return refined_displacements, refined_positions


def replace_future_positions(z_out, refined_q, cond_steps):
    result = {key: value for key, value in z_out.items()}
    result["z_pos"] = z_out["z_pos"].clone()
    stop = int(cond_steps) + int(refined_q.shape[1])
    result["z_pos"][:, int(cond_steps) : stop] = refined_q
    return result


def decode_refined_positions(model, z_out, refined_q, cond_steps):
    refined = replace_future_positions(z_out, refined_q, cond_steps)
    batch, time = refined["z_pos"].shape[:2]

    def flatten(value):
        return value.reshape(batch * time, *value.shape[2:])

    decoded = model.decode_all(
        flatten(refined["z_pos"]),
        flatten(refined["z_features"]),
        flatten(refined["z_bg_features"]),
        flatten(refined["z_obj_on"]),
        z_depth=flatten(refined["z_depth"]),
        z_scale=flatten(refined["z_scale"]),
    )
    return decoded["rec"].reshape(batch, time, *decoded["rec"].shape[1:]), refined
