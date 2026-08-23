#!/usr/bin/env python3
"""Stage 2: prior-only open-loop rollout training for DDLP."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.get_dataset import get_video_dataset
from eval.eval_full_rollout_mse import build_model
from eval.metrics import slot_selection
from utils.util_func import get_config


def _parse_horizons(value):
    if isinstance(value, (list, tuple)):
        horizons = [int(item) for item in value]
    else:
        horizons = [
            int(item.strip())
            for item in str(value).split(",")
            if item.strip()
        ]
    if not horizons or min(horizons) <= 0:
        raise ValueError("Stage 2 rollout horizons must be positive")
    return horizons


def _active_horizon(epoch, num_epochs, horizons):
    index = min(
        len(horizons) - 1,
        int(epoch * len(horizons) / max(1, num_epochs)),
    )
    return horizons[index]


def _sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_split_fingerprint(dataset_root, split):
    """Return a cheap, reproducible schema fingerprint for one HDF5 split."""
    path = Path(dataset_root) / f"{split}.hdf5"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage-2 dataset split: {path}")
    stat = path.stat()
    with h5py.File(path, "r") as handle:
        fields = {
            name: {
                "shape": list(dataset.shape),
                "dtype": str(dataset.dtype),
            }
            for name, dataset in sorted(handle.items())
            if isinstance(dataset, h5py.Dataset)
        }
    payload = {
        "path": str(path.resolve()),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "fields": fields,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["schema_fingerprint_sha256"] = hashlib.sha256(encoded).hexdigest()
    return payload


def _update_contact_window_counts(counts, metadata, cond_steps):
    """Accumulate exact contact categories without exposing them to the loss."""
    if not isinstance(metadata, dict):
        return
    required = {
        "object_collision_by_transition",
        "wall_bounce_by_transition",
    }
    if not required.issubset(metadata):
        return
    object_events = torch.as_tensor(
        metadata["object_collision_by_transition"], dtype=torch.bool
    )
    wall_events = torch.as_tensor(
        metadata["wall_bounce_by_transition"], dtype=torch.bool
    )
    if object_events.shape != wall_events.shape or object_events.ndim < 2:
        raise ValueError(
            "Contact metadata must have matching [B,T,...] shapes; got "
            f"{tuple(object_events.shape)} and {tuple(wall_events.shape)}"
        )
    batch_size, transitions = object_events.shape[:2]
    object_events = object_events.reshape(batch_size, transitions, -1).any(-1)
    wall_events = wall_events.reshape(batch_size, transitions, -1).any(-1)
    prediction_start = min(max(int(cond_steps) - 1, 0), transitions)
    ranges = {
        "full": (0, transitions),
        "conditioning": (0, prediction_start),
        "prediction": (prediction_start, transitions),
    }
    for name, (start, stop) in ranges.items():
        object_slice = object_events[:, start:stop]
        wall_slice = wall_events[:, start:stop]
        has_object = object_slice.any(dim=1)
        has_wall = wall_slice.any(dim=1)
        counts[f"{name}_windows"] += int(batch_size)
        counts[f"{name}_free_flight"] += int((~has_object & ~has_wall).sum())
        counts[f"{name}_wall_only"] += int((~has_object & has_wall).sum())
        counts[f"{name}_ball_ball"] += int(has_object.sum())
        counts[f"{name}_transitions"] += int(batch_size * (stop - start))
        counts[f"{name}_object_transitions"] += int(object_slice.sum())
        counts[f"{name}_wall_transitions"] += int(wall_slice.sum())


def _finalize_contact_window_counts(counts):
    metrics = {}
    for name in ("full", "conditioning", "prediction"):
        windows = int(counts.get(f"{name}_windows", 0))
        transitions = int(counts.get(f"{name}_transitions", 0))
        metrics[f"train_contact_{name}_sampled_windows"] = windows
        for category in ("free_flight", "wall_only", "ball_ball"):
            value = int(counts.get(f"{name}_{category}", 0))
            metrics[f"train_contact_{name}_{category}_fraction"] = (
                value / windows if windows else None
            )
        for event in ("object", "wall"):
            value = int(counts.get(f"{name}_{event}_transitions", 0))
            metrics[f"train_contact_{name}_{event}_transition_fraction"] = (
                value / transitions if transitions else None
            )
    return metrics


def _snapshot_checkpoint(source, destination):
    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_before = source.stat()
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        shutil.copy2(str(source), str(temporary))
        source_after = source.stat()
        if (
            source_before.st_size != source_after.st_size
            or source_before.st_mtime_ns != source_after.st_mtime_ns
        ):
            raise RuntimeError(
                "Stage-1 checkpoint changed while it was being snapshotted: "
                f"{source}"
            )
        os.replace(str(temporary), str(destination))
    finally:
        if temporary.exists():
            temporary.unlink()
    return _sha256_file(destination)


def _payload_epoch(payload):
    if isinstance(payload, dict) and "epoch" in payload:
        return int(payload["epoch"])
    return None


def _parameter_l2_norm(parameters):
    total = 0.0
    with torch.no_grad():
        for parameter in parameters:
            total += parameter.detach().float().square().sum().item()
    return math.sqrt(total)


def _gradient_l2_norm(parameters):
    total = 0.0
    with torch.no_grad():
        for parameter in parameters:
            if parameter.grad is None:
                continue
            total += parameter.grad.detach().float().square().sum().item()
    return math.sqrt(total)


def _clone_parameters(parameters):
    return [parameter.detach().clone() for parameter in parameters]


def _update_l2_norm(parameters, initial_values):
    total = 0.0
    with torch.no_grad():
        for parameter, initial in zip(parameters, initial_values):
            total += (
                parameter.detach().float() - initial.float()
            ).square().sum().item()
    return math.sqrt(total)


def _checkpoint_state(
    model,
    optimizer,
    scheduler,
    epoch,
    source,
    metrics,
    source_metadata=None,
):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "training_stage": "prior_rollout",
        "stage1_checkpoint": str(source),
        "metrics": metrics,
    }
    if source_metadata:
        state.update(
            {
                "stage1_checkpoint_original": source_metadata.get(
                    "original_path"
                ),
                "stage1_checkpoint_sha256": source_metadata.get("sha256"),
                "stage1_checkpoint_epoch": source_metadata.get("epoch"),
            }
        )
    return state


def _is_finite_number(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _horizon_checkpoint_name(horizon, kind):
    return f"stage2_rollout_h{int(horizon):03d}_{kind}.pth"


def _epoch_checkpoint_name(horizon, epoch):
    return f"stage2_rollout_h{int(horizon):03d}_epoch{int(epoch):03d}.pth"


def _normalise_train_modules(value):
    mode = str(value or "all_prior").lower()
    aliases = {
        "all": "all_prior",
        "prior": "all_prior",
        "all_prior": "all_prior",
        "position": "position_only",
        "positions": "position_only",
        "q": "position_only",
        "position_only": "position_only",
        "attribute": "attribute_only",
        "attributes": "attribute_only",
        "attr": "attribute_only",
        "attribute_only": "attribute_only",
    }
    mode = aliases.get(mode, mode)
    valid = {"all_prior", "position_only", "attribute_only"}
    if mode not in valid:
        raise ValueError(
            f"Unsupported stage2_train_modules={value!r}. "
            f"Expected one of {sorted(valid)}"
        )
    return mode


def _set_prior_only_trainable(
    model,
    train_modules="all_prior",
    *,
    require_factorized_position_prior=False,
):
    train_modules = _normalise_train_modules(train_modules)
    model.requires_grad_(False)
    modules = []
    is_factorized = bool(getattr(model, "uses_factorized_position_prior", False))
    if require_factorized_position_prior and not is_factorized:
        raise RuntimeError(
            "Stage 2 was requested with "
            "stage2_require_factorized_position_prior=True, but the loaded "
            "model does not expose a factorized position prior."
        )
    if is_factorized:
        if train_modules in {"all_prior", "position_only"}:
            modules.append(model.position_dyn_module)
        if (
            train_modules in {"all_prior", "attribute_only"}
            and getattr(model, "attribute_dyn_module", None) is not None
        ):
            modules.append(model.attribute_dyn_module)
    else:
        if train_modules == "attribute_only":
            raise RuntimeError(
                "stage2_train_modules='attribute_only' requires a factorized "
                "prior with an attribute_dyn_module"
            )
        modules.append(model.dyn_module)
    for module in modules:
        module.requires_grad_(True)
    parameters = [
        parameter
        for module in modules
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    if not parameters:
        raise RuntimeError("Stage 2 did not find trainable prior parameters")
    return modules, parameters


def _normalise_loss_mode(loss_mode):
    mode = str(loss_mode or "frame").lower()
    aliases = {
        "latent": "latent_position",
        "position": "latent_position",
        "q": "latent_position",
        "frame_mse": "frame",
        "pixel": "frame",
        "pixels": "frame",
        "latent+frame": "latent_position_and_frame",
        "frame+latent": "latent_position_and_frame",
        "combined": "latent_position_and_frame",
        "native_delta": "native_delta_norm",
        "native_delta_squared": "native_delta_squared_norm",
        "free_collision_velocity": "free_collision_velocity_norm",
        "free_collision_velocity_squared": (
            "free_collision_velocity_squared_norm"
        ),
    }
    mode = aliases.get(mode, mode)
    valid = {
        "frame",
        "latent_position",
        "latent_position_and_frame",
        "native_delta_norm",
        "native_delta_squared_norm",
        "free_collision_velocity_norm",
        "free_collision_velocity_squared_norm",
    }
    if mode not in valid:
        raise ValueError(
            f"Unsupported stage2_loss_mode={loss_mode!r}. "
            f"Expected one of {sorted(valid)}"
        )
    return mode


def _reshape_posterior_q(output, batch_size, sequence_length, num_slots):
    return output["mu_q"].reshape(batch_size, sequence_length, num_slots, 2)


def _reshape_alpha_masks(output, batch_size, sequence_length, num_slots):
    alpha = output["alpha_masks"]
    return alpha.reshape(
        batch_size,
        sequence_length,
        num_slots,
        *alpha.shape[-2:],
    )


def _posterior_targets(model, video, config, cond_steps):
    video = video.contiguous()
    batch_size, sequence_length = video.shape[:2]
    num_static_frames = min(
        int(config.get("num_static_frames", min(4, cond_steps))),
        sequence_length,
    )
    output = model(
        video,
        x_prior=video,
        deterministic=True,
        forward_dyn=False,
        num_static_frames=num_static_frames,
        use_tracking_encoder=True,
        run_dynamics=False,
        offset_scale=float(config.get("stage2_target_offset_scale", 1.0)),
    )
    target_q = _reshape_posterior_q(
        output,
        batch_size,
        sequence_length,
        model.n_kp_enc,
    ).detach()
    alpha = _reshape_alpha_masks(
        output,
        batch_size,
        sequence_length,
        model.n_kp_enc,
    ).detach()
    return target_q, alpha


def _select_active_slots(alpha, q_latent, config, cond_steps, device):
    window = max(1, min(int(cond_steps), int(alpha.shape[1])))
    alpha_mass = alpha[:, :window].sum(dim=(-2, -1)).detach().cpu().numpy()
    q_np = q_latent[:, :window].detach().cpu().numpy()
    q_px = slot_selection.latent_yx_to_pixel_xy(
        q_np,
        image_size=int(config["image_size"]),
        kp_range=tuple(config.get("kp_range", [-1.0, 1.0])),
    )
    selected = slot_selection.select_active_slots_from_burnin(
        alpha_mass,
        q_px,
        cond_steps=window,
        n_active=int(config.get("stage2_n_active", config.get("n_active", 3))),
        min_distance_px=float(config.get("stage2_slot_nms_distance_px", 8.0)),
    ).active_slot_ids
    return torch.as_tensor(selected, dtype=torch.long, device=device)


def _gather_slots(values, slot_ids):
    if values.ndim != 4:
        raise ValueError(f"Expected values [B,T,K,D], got {tuple(values.shape)}")
    if slot_ids.ndim != 2 or slot_ids.shape[0] != values.shape[0]:
        raise ValueError(
            f"Expected slot_ids [B,A], got {tuple(slot_ids.shape)} "
            f"for values {tuple(values.shape)}"
        )
    gather_ids = slot_ids[:, None, :, None].expand(
        -1,
        values.shape[1],
        -1,
        values.shape[-1],
    )
    return torch.gather(values, dim=2, index=gather_ids)


def _frame_loss_from_prediction(prediction, video, cond_steps, horizon):
    predicted_future = prediction[:, cond_steps : cond_steps + horizon]
    target_future = video[:, cond_steps : cond_steps + horizon]
    per_timestep = (
        predicted_future - target_future
    ).square().mean(dim=(0, 2, 3, 4))
    return per_timestep.mean(), per_timestep


def _latent_position_loss(model, video, z_out, config, cond_steps, horizon):
    target_q, alpha = _posterior_targets(model, video, config, cond_steps)
    pred_q = z_out["z_pos"]
    pred_future = pred_q[:, cond_steps : cond_steps + horizon]
    target_future = target_q[:, cond_steps : cond_steps + horizon]
    all_per_timestep = (
        pred_future - target_future
    ).square().mean(dim=(0, 2, 3))
    active_weight = float(config.get("stage2_latent_active_weight", 0.0))
    all_weight = float(config.get("stage2_latent_all_weight", 1.0))
    if active_weight != 0.0:
        active_ids = _select_active_slots(
            alpha,
            target_q,
            config,
            cond_steps,
            video.device,
        )
        pred_active = _gather_slots(pred_future, active_ids)
        target_active = _gather_slots(target_future, active_ids)
        active_per_timestep = (
            pred_active - target_active
        ).square().mean(dim=(0, 2, 3))
    else:
        active_per_timestep = torch.zeros_like(all_per_timestep)
    per_timestep = (
        active_weight * active_per_timestep
        + all_weight * all_per_timestep
    )
    components = {
        "latent_active_mse": active_per_timestep.mean(),
        "latent_all_mse": all_per_timestep.mean(),
    }
    return per_timestep.mean(), per_timestep, components


def _vector_norm_curve(residual):
    if residual.ndim != 4 or residual.shape[-1] != 2:
        raise ValueError(
            "Expected residual [B,T,K,2], got "
            f"{tuple(residual.shape)}"
        )
    return torch.linalg.vector_norm(residual, ord=2, dim=-1).mean(
        dim=(0, 2)
    )


def _vector_half_squared_norm_curve(residual):
    if residual.ndim != 4 or residual.shape[-1] != 2:
        raise ValueError(
            "Expected residual [B,T,K,2], got "
            f"{tuple(residual.shape)}"
        )
    return (0.5 * residual.square().sum(dim=-1)).mean(dim=(0, 2))


def _transition_position_norm_loss(
    pred_q,
    target_q,
    *,
    cond_steps,
    horizon,
    loss_mode,
    dt=1.0,
    position_weight=0.1,
):
    """Architecture-aligned transition penalty plus normalized position."""
    if pred_q.shape != target_q.shape:
        raise ValueError(
            "Predicted and posterior positions must have matching shapes; "
            f"got {tuple(pred_q.shape)} and {tuple(target_q.shape)}"
        )
    if pred_q.ndim != 4 or pred_q.shape[-1] != 2:
        raise ValueError(
            f"Expected positions [B,T,K,2], got {tuple(pred_q.shape)}"
        )
    if cond_steps < 1:
        raise ValueError("cond_steps must be at least one")
    if horizon < 1 or cond_steps + horizon > pred_q.shape[1]:
        raise ValueError(
            "Requested transition-loss window is outside the trajectory: "
            f"cond_steps={cond_steps}, horizon={horizon}, "
            f"time={pred_q.shape[1]}"
        )
    dt = float(dt)
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    position_weight = float(position_weight)
    if position_weight < 0:
        raise ValueError(
            "stage2_transition_position_weight must be nonnegative, got "
            f"{position_weight}"
        )

    future = slice(cond_steps, cond_steps + horizon)
    previous = slice(cond_steps - 1, cond_steps + horizon - 1)
    pred_displacement = pred_q[:, future] - pred_q[:, previous]
    target_displacement = target_q[:, future] - target_q[:, previous]
    position_error = pred_q[:, future] - target_q[:, future]
    step = torch.arange(
        1,
        horizon + 1,
        device=pred_q.device,
        dtype=pred_q.dtype,
    ).view(1, horizon, 1, 1)

    native_delta_modes = {
        "native_delta_norm",
        "native_delta_squared_norm",
    }
    free_collision_modes = {
        "free_collision_velocity_norm",
        "free_collision_velocity_squared_norm",
    }
    squared_transition = loss_mode in {
        "native_delta_squared_norm",
        "free_collision_velocity_squared_norm",
    }

    if loss_mode in native_delta_modes:
        transition_residual = pred_displacement - target_displacement
        propagation_gain = step
        transition_component = (
            "native_delta_displacement_squared_norm"
            if squared_transition
            else "native_delta_displacement_norm"
        )
    elif loss_mode in free_collision_modes:
        transition_residual = (
            pred_displacement - target_displacement
        ) / dt
        propagation_gain = dt * step * (step + 1.0) / 2.0
        transition_component = (
            "free_collision_velocity_squared_norm"
            if squared_transition
            else "free_collision_velocity_norm"
        )
    else:
        raise ValueError(
            "Architecture-aligned transition loss requires "
            "native_delta_norm, native_delta_squared_norm, "
            "free_collision_velocity_norm, or "
            "free_collision_velocity_squared_norm; got "
            f"{loss_mode!r}"
        )

    if squared_transition:
        transition_curve = _vector_half_squared_norm_curve(
            transition_residual
        )
        generic_transition_component = "transition_squared_norm"
    else:
        transition_curve = _vector_norm_curve(transition_residual)
        generic_transition_component = "transition_norm"
    normalized_position_curve = _vector_norm_curve(
        position_error / propagation_gain
    )
    combined_curve = (
        transition_curve + position_weight * normalized_position_curve
    )
    components = {
        transition_component: transition_curve.mean(),
        generic_transition_component: transition_curve.mean(),
        "normalized_position_norm": normalized_position_curve.mean(),
        "position_consistency_weighted_norm": (
            position_weight * normalized_position_curve.mean()
        ),
    }
    return combined_curve.mean(), combined_curve, components


def _architecture_aligned_loss(
    model,
    video,
    z_out,
    config,
    cond_steps,
    horizon,
    loss_mode,
):
    resolved_prior = str(
        config.get("resolved_position_prior_type")
        or config.get("position_prior_type")
        or ""
    ).lower()
    native_delta_priors = {
        "position_only_native_delta",
        "scale_conditioned_native_delta",
        "scale_content_conditioned_native_delta",
        "scale_pair_bias_native_delta",
        "scale_content_pair_bias_native_delta",
    }
    expected_priors = {
        "native_delta_norm": native_delta_priors,
        "native_delta_squared_norm": native_delta_priors,
        "free_collision_velocity_norm": {"free_collision"},
        "free_collision_velocity_squared_norm": {"free_collision"},
    }[loss_mode]
    if resolved_prior not in expected_priors:
        raise ValueError(
            f"stage2_loss_mode={loss_mode!r} requires "
            "resolved_position_prior_type in "
            f"{sorted(expected_priors)!r}, got "
            f"{resolved_prior!r}"
        )

    target_q, _alpha = _posterior_targets(
        model,
        video,
        config,
        cond_steps,
    )
    position_prior = getattr(model, "position_dyn_module", None)
    dt = float(
        getattr(
            position_prior,
            "dt",
            config.get("dynamics_dt", 1.0),
        )
    )
    return _transition_position_norm_loss(
        z_out["z_pos"],
        target_q,
        cond_steps=cond_steps,
        horizon=horizon,
        loss_mode=loss_mode,
        dt=dt,
        position_weight=float(
            config.get("stage2_transition_position_weight", 0.1)
        ),
    )


def _rollout_loss(model, video, cond_steps, horizon, config):
    video = video[:, : cond_steps + horizon].contiguous()
    loss_mode = _normalise_loss_mode(config.get("stage2_loss_mode", "frame"))
    latent_only_modes = {
        "latent_position",
        "native_delta_norm",
        "native_delta_squared_norm",
        "free_collision_velocity_norm",
        "free_collision_velocity_squared_norm",
    }
    needs_latent = loss_mode in {
        *latent_only_modes,
        "latent_position_and_frame",
    }
    sample = model.sample(
        video,
        cond_steps=cond_steps,
        num_steps=horizon,
        deterministic=True,
        bg_masks_from_fg=False,
        return_z=needs_latent,
        detach_z=not needs_latent,
        decode=loss_mode not in latent_only_modes,
    )
    if needs_latent:
        prediction, z_out = sample
    else:
        prediction = sample
        z_out = None

    components = {}
    if loss_mode == "frame":
        loss, curve = _frame_loss_from_prediction(
            prediction,
            video,
            cond_steps,
            horizon,
        )
        components["frame_mse"] = loss
        return loss, curve, components

    if loss_mode in {
        "native_delta_norm",
        "native_delta_squared_norm",
        "free_collision_velocity_norm",
        "free_collision_velocity_squared_norm",
    }:
        return _architecture_aligned_loss(
            model,
            video,
            z_out,
            config,
            cond_steps,
            horizon,
            loss_mode,
        )

    latent_loss, latent_curve, latent_components = _latent_position_loss(
        model,
        video,
        z_out,
        config,
        cond_steps,
        horizon,
    )
    components.update(latent_components)
    if loss_mode == "latent_position":
        components["latent_position_mse"] = latent_loss
        return latent_loss, latent_curve, components

    frame_loss, frame_curve = _frame_loss_from_prediction(
        prediction,
        video,
        cond_steps,
        horizon,
    )
    latent_weight = float(config.get("stage2_latent_weight", 1.0))
    frame_weight = float(config.get("stage2_frame_weight", 0.1))
    loss = latent_weight * latent_loss + frame_weight * frame_loss
    curve = latent_weight * latent_curve + frame_weight * frame_curve
    components.update(
        {
            "latent_position_mse": latent_loss,
            "frame_mse": frame_loss,
        }
    )
    return loss, curve, components


@torch.no_grad()
def _validate(model, dataloader, device, cond_steps, horizon, max_batches, config):
    model.eval()
    losses = []
    curves = []
    components = {}
    for batch_index, batch in enumerate(dataloader):
        if max_batches is not None and batch_index >= max_batches:
            break
        video = batch[0].to(device, non_blocking=True)
        loss, curve, component_values = _rollout_loss(
            model,
            video,
            cond_steps,
            horizon,
            config,
        )
        losses.append(loss.detach())
        curves.append(curve.detach())
        for key, value in component_values.items():
            components.setdefault(key, []).append(value.detach())
    if not losses:
        raise RuntimeError("No Stage 2 validation batches were processed")
    component_means = {
        f"validation_{key}": torch.stack(values).mean().item()
        for key, values in components.items()
    }
    return (
        torch.stack(losses).mean().item(),
        torch.stack(curves).mean(dim=0).cpu().tolist(),
        component_means,
    )


def train_prior_rollout(config_path, stage1_checkpoint=None, output_dir=None, overrides=None):
    config = get_config(str(config_path))
    if overrides:
        config.update({key: value for key, value in overrides.items() if value is not None})
    dataset_root = Path(
        config.get("stage2_dataset_root") or config["root"]
    ).expanduser().resolve()
    config["stage2_dataset_root"] = str(dataset_root)
    config["stage2_loss_mode"] = _normalise_loss_mode(
        config.get("stage2_loss_mode", "frame")
    )
    config["stage2_train_modules"] = _normalise_train_modules(
        config.get("stage2_train_modules", "all_prior")
    )
    seed = int(config.get("stage2_run_seed", config.get("seed", 0)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device_name = os.environ.get(
        "DDLP_DEVICE", config.get("device", "cuda:0")
    )
    device = torch.device(
        device_name
        if "cuda" not in device_name or torch.cuda.is_available()
        else "cpu"
    )
    source_input = Path(
        stage1_checkpoint
        or config.get("stage2_source_checkpoint")
        or config.get("pretrained_path")
        or ""
    ).expanduser().resolve()
    if not source_input.is_file():
        raise FileNotFoundError(
            "Stage 2 requires a Stage 1 checkpoint; not found: "
            f"{source_input}"
        )
    output = Path(
        output_dir
        or config.get("stage2_output_dir")
        or source_input.parent.parent / "stage2_rollout"
    ).expanduser().resolve()
    fail_if_output_exists = bool(
        config.get("stage2_fail_if_output_exists", False)
    )
    if fail_if_output_exists and output.exists():
        raise FileExistsError(
            "Refusing to reuse an existing Stage-2 output directory: "
            f"{output}"
        )
    save_dir = output / "saves"
    save_dir.mkdir(parents=True, exist_ok=True)

    horizons = _parse_horizons(
        config.get("stage2_rollout_horizons", [7, 15, 30, 50])
    )
    require_single_horizon = bool(
        config.get("stage2_require_single_horizon", False)
    )
    if require_single_horizon and len(horizons) != 1:
        raise ValueError(
            "Independent Stage-2 runs require exactly one rollout horizon; "
            f"got {horizons}"
        )
    validate_before_training = bool(
        config.get("stage2_validate_before_training", False)
    )
    save_every_epoch = bool(config.get("stage2_save_every_epoch", False))
    disable_global_best = bool(
        config.get("stage2_disable_global_best", False)
    )
    snapshot_source = bool(config.get("stage2_source_snapshot", False))

    source_origin = Path(
        config.get("stage2_source_origin") or source_input
    ).expanduser().resolve()
    if snapshot_source:
        source = output / "source" / "source_stage1.pth"
        source_sha256 = _snapshot_checkpoint(source_input, source)
    else:
        source = source_input
        source_sha256 = _sha256_file(source)

    cond_steps = int(config.get("cond_steps", 10))
    max_sequence_length = cond_steps + max(horizons)
    num_epochs = int(config.get("stage2_num_epochs", 50))
    batch_size = int(config.get("stage2_batch_size", config["batch_size"]))
    num_workers = int(config.get("stage2_num_workers", 0))
    max_train_batches = config.get("stage2_max_train_batches")
    if max_train_batches is not None:
        max_train_batches = int(max_train_batches)
    max_validation_batches = config.get("stage2_max_validation_batches")
    if max_validation_batches is not None:
        max_validation_batches = int(max_validation_batches)

    log_contact_windows = bool(
        config.get("stage2_log_contact_windows", False)
    )
    if log_contact_windows and config["ds"] not in {"balls", "stage2_balls"}:
        raise ValueError(
            "Contact-window diagnostics are currently supported only for "
            "balls datasets"
        )
    dataset_manifest = {
        "root": str(dataset_root),
        "train": _dataset_split_fingerprint(dataset_root, "train"),
        "val": _dataset_split_fingerprint(dataset_root, "val"),
    }
    dataset_kwargs = dict(config.get("dataset_kwargs") or {})
    train_dataset_kwargs = dict(dataset_kwargs)
    if log_contact_windows:
        train_dataset_kwargs["return_physics_metadata"] = True
    train_dataset = get_video_dataset(
        config["ds"],
        str(dataset_root),
        seq_len=max_sequence_length,
        mode="train",
        image_size=config["image_size"],
        dataset_kwargs=train_dataset_kwargs,
    )
    validation_dataset = get_video_dataset(
        config["ds"],
        str(dataset_root),
        seq_len=max_sequence_length,
        mode="valid",
        image_size=config["image_size"],
        dataset_kwargs=dataset_kwargs,
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model = build_model(config, device)
    checkpoint = torch.load(str(source), map_location=device)
    source_metadata = {
        "original_path": str(source_origin),
        "input_path": str(source_input),
        "snapshot_path": str(source) if snapshot_source else None,
        "sha256": source_sha256,
        "epoch": _payload_epoch(checkpoint),
    }
    source_manifest_path = output / "source" / "source_manifest.json"
    source_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with source_manifest_path.open("w") as handle:
        json.dump(source_metadata, handle, indent=2)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    resume_checkpoint = config.get("stage2_resume_checkpoint")
    require_fresh_optimizer = bool(
        config.get("stage2_require_fresh_optimizer", False)
    )
    if require_fresh_optimizer and resume_checkpoint:
        raise ValueError(
            "Independent Stage-2 training requires a fresh optimizer, but "
            f"stage2_resume_checkpoint={resume_checkpoint!r} was configured"
        )
    resume_payload = None
    resume_epoch = None
    if resume_checkpoint:
        resume_path = Path(str(resume_checkpoint)).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(
                f"Stage 2 resume checkpoint not found: {resume_path}"
            )
        resume_payload = torch.load(str(resume_path), map_location=device)
        resume_state_dict = (
            resume_payload["model_state_dict"]
            if isinstance(resume_payload, dict)
            and "model_state_dict" in resume_payload
            else resume_payload
        )
        model.load_state_dict(resume_state_dict)
        if isinstance(resume_payload, dict) and "epoch" in resume_payload:
            resume_epoch = int(resume_payload["epoch"])

    trainable_modules, parameters = _set_prior_only_trainable(
        model,
        train_modules=config["stage2_train_modules"],
        require_factorized_position_prior=bool(
            config.get("stage2_require_factorized_position_prior", False)
        ),
    )
    trainable_parameter_count = sum(
        parameter.numel() for parameter in parameters
    )
    optimizer = torch.optim.Adam(
        parameters,
        lr=float(config.get("stage2_lr", config["lr"])),
        betas=tuple(config.get("adam_betas", (0.9, 0.999))),
        eps=float(config.get("adam_eps", 1e-8)),
        weight_decay=float(config.get("stage2_weight_decay", 0.0)),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=1,
        gamma=float(config.get("stage2_scheduler_gamma", 1.0)),
    )
    if isinstance(resume_payload, dict):
        if "optimizer_state_dict" in resume_payload:
            try:
                optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            except ValueError as exc:
                print(
                    "warning: could not load Stage-2 optimizer state from "
                    f"{resume_checkpoint}: {exc}"
                )
        if "scheduler_state_dict" in resume_payload:
            try:
                scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
            except ValueError as exc:
                print(
                    "warning: could not load Stage-2 scheduler state from "
                    f"{resume_checkpoint}: {exc}"
                )
    clip_grad = float(config.get("stage2_clip_grad_norm", 1.0))
    if clip_grad <= 0:
        raise ValueError(
            f"stage2_clip_grad_norm must be positive, got {clip_grad}"
        )

    stage2_config = dict(config)
    stage2_config.update(
        {
            "training_stage": "prior_rollout",
            "stage2_source_checkpoint": str(source),
            "stage2_output_dir": str(output),
            "stage2_rollout_horizons": horizons,
            "stage2_train_modules": config["stage2_train_modules"],
            "stage2_require_factorized_position_prior": bool(
                config.get("stage2_require_factorized_position_prior", False)
            ),
            "stage2_resume_checkpoint": str(resume_checkpoint)
            if resume_checkpoint
            else None,
            "stage2_require_fresh_optimizer": require_fresh_optimizer,
            "stage2_run_seed": seed,
            "stage2_require_single_horizon": require_single_horizon,
            "stage2_validate_before_training": validate_before_training,
            "stage2_save_every_epoch": save_every_epoch,
            "stage2_disable_global_best": disable_global_best,
            "stage2_source_snapshot": snapshot_source,
            "stage2_source_checkpoint_original": str(source_origin),
            "stage2_source_checkpoint_input": str(source_input),
            "stage2_source_checkpoint_sha256": source_sha256,
            "stage2_source_checkpoint_epoch": source_metadata["epoch"],
            "stage2_dataset_root": str(dataset_root),
            "stage2_dataset_manifest": dataset_manifest,
            "stage2_log_contact_windows": log_contact_windows,
            "stage2_clip_grad_norm": clip_grad,
            "stage2_trainable_parameter_count": trainable_parameter_count,
            "stage2_trainable_module_types": [
                type(module).__name__ for module in trainable_modules
            ],
        }
    )
    with (output / "dataset_manifest.json").open("w") as handle:
        json.dump(dataset_manifest, handle, indent=2)
    with (output / "hparams.json").open("w") as handle:
        json.dump(stage2_config, handle, indent=2)

    history_path = output / "rollout_training_metrics.json"
    history = []
    if resume_epoch is not None and history_path.is_file():
        try:
            with history_path.open() as handle:
                history = [
                    item
                    for item in json.load(handle)
                    if int(item.get("epoch", -1)) <= resume_epoch
                ]
        except Exception as exc:
            print(f"warning: could not read existing Stage-2 history: {exc}")
            history = []
    if not history and isinstance(resume_payload, dict):
        resume_metrics = resume_payload.get("metrics")
        if isinstance(resume_metrics, dict):
            history = [resume_metrics]

    finite_validation_losses = [
        float(item["validation_rollout_loss"])
        for item in history
        if _is_finite_number(item.get("validation_rollout_loss"))
    ]
    best_validation = min(finite_validation_losses or [float("inf")])
    best_validation_by_horizon = {}
    seen_horizons = set()
    for item in history:
        if "horizon" not in item:
            continue
        horizon = int(item["horizon"])
        seen_horizons.add(horizon)
        value = item.get("validation_rollout_loss")
        if _is_finite_number(value):
            best_validation_by_horizon[horizon] = min(
                float(value),
                best_validation_by_horizon.get(horizon, float("inf")),
            )
    start_epoch = 0 if resume_epoch is None else resume_epoch + 1
    if start_epoch >= num_epochs:
        print(
            f"Stage 2 resume checkpoint is already at epoch {resume_epoch}; "
            f"requested num_epochs={num_epochs}. Nothing to train."
        )
        return model

    if (
        validate_before_training
        and resume_epoch is None
        and not history
    ):
        initial_horizon = _active_horizon(0, num_epochs, horizons)
        initial_validation, initial_curve, initial_components = _validate(
            model,
            validation_loader,
            device,
            cond_steps,
            initial_horizon,
            max_validation_batches,
            config,
        )
        initial_parameter_norm = _parameter_l2_norm(parameters)
        initial_metrics = {
            "epoch": -1,
            "checkpoint_kind": "init",
            "horizon": initial_horizon,
            "horizon_entry": True,
            "horizon_checkpoint_tag": f"h{int(initial_horizon):03d}",
            "stage2_loss_mode": config["stage2_loss_mode"],
            "stage2_run_seed": seed,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "gradient_norm_before_clipping": None,
            "gradient_norm_after_clipping": None,
            "parameter_norm": initial_parameter_norm,
            "update_norm": 0.0,
            "update_to_parameter_norm": 0.0,
            "train_rollout_loss": None,
            "validation_rollout_loss": initial_validation,
            "train_rollout_mse": None,
            "validation_rollout_mse": initial_validation,
            "validation_mse_by_predicted_timestep": initial_curve,
            "source_checkpoint_sha256": source_sha256,
        }
        initial_metrics.update(initial_components)
        history.append(initial_metrics)
        initial_state = _checkpoint_state(
            model,
            optimizer,
            scheduler,
            -1,
            source,
            initial_metrics,
            source_metadata=source_metadata,
        )
        torch.save(
            initial_state,
            save_dir / _horizon_checkpoint_name(
                initial_horizon, "init"
            ),
        )
        if _is_finite_number(initial_validation):
            best_validation_by_horizon[int(initial_horizon)] = float(
                initial_validation
            )
            best_validation = float(initial_validation)
            torch.save(
                initial_state,
                save_dir / _horizon_checkpoint_name(
                    initial_horizon, "best"
                ),
            )
            if not disable_global_best:
                torch.save(
                    initial_state,
                    save_dir / "stage2_rollout_best.pth",
                )
        seen_horizons.add(int(initial_horizon))
        with history_path.open("w") as handle:
            json.dump(history, handle, indent=2)
        print(json.dumps(initial_metrics, indent=2))

    for epoch in range(start_epoch, num_epochs):
        horizon = _active_horizon(epoch, num_epochs, horizons)
        horizon_entry = int(horizon) not in seen_horizons
        model.eval()
        for module in trainable_modules:
            module.train()
        initial_parameters = _clone_parameters(parameters)
        initial_parameter_norm = _parameter_l2_norm(parameters)
        epoch_losses = []
        gradient_norms_before = []
        gradient_norms_after = []
        contact_window_counts = defaultdict(int)
        progress = tqdm(
            train_loader,
            desc=f"stage2 epoch={epoch} horizon={horizon}",
        )
        for batch_index, batch in enumerate(progress):
            if (
                max_train_batches is not None
                and batch_index >= max_train_batches
            ):
                break
            video = batch[0].to(device, non_blocking=True)
            if log_contact_windows and len(batch) > 5:
                _update_contact_window_counts(
                    contact_window_counts,
                    batch[-1],
                    cond_steps,
                )
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = _rollout_loss(
                model,
                video,
                cond_steps,
                horizon,
                config,
            )
            loss.backward()
            gradient_before = torch.nn.utils.clip_grad_norm_(
                parameters, clip_grad
            )
            gradient_norms_before.append(float(gradient_before))
            gradient_norms_after.append(_gradient_l2_norm(parameters))
            optimizer.step()
            epoch_losses.append(loss.detach())
            progress.set_postfix(loss=float(loss.detach()))
        if not epoch_losses:
            raise RuntimeError("No Stage 2 training batches were processed")

        validation_loss, validation_curve, validation_components = _validate(
            model,
            validation_loader,
            device,
            cond_steps,
            horizon,
            max_validation_batches,
            config,
        )
        parameter_norm = _parameter_l2_norm(parameters)
        update_norm = _update_l2_norm(parameters, initial_parameters)
        del initial_parameters
        train_loss = torch.stack(epoch_losses).mean().item()
        metrics = {
            "epoch": epoch,
            "checkpoint_kind": "epoch",
            "horizon": horizon,
            "horizon_entry": horizon_entry,
            "horizon_checkpoint_tag": f"h{int(horizon):03d}",
            "stage2_loss_mode": config["stage2_loss_mode"],
            "stage2_run_seed": seed,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "gradient_norm_before_clipping": float(
                np.mean(gradient_norms_before)
            ),
            "gradient_norm_after_clipping": float(
                np.mean(gradient_norms_after)
            ),
            "parameter_norm": parameter_norm,
            "update_norm": update_norm,
            "update_to_parameter_norm": (
                update_norm / max(initial_parameter_norm, 1e-12)
            ),
            "train_rollout_loss": train_loss,
            "validation_rollout_loss": validation_loss,
            "train_rollout_mse": train_loss,
            "validation_rollout_mse": validation_loss,
            "validation_mse_by_predicted_timestep": validation_curve,
            "source_checkpoint_sha256": source_sha256,
        }
        metrics.update(validation_components)
        if log_contact_windows:
            metrics.update(
                _finalize_contact_window_counts(contact_window_counts)
            )
        history.append(metrics)
        state = _checkpoint_state(
            model,
            optimizer,
            scheduler,
            epoch,
            source,
            metrics,
            source_metadata=source_metadata,
        )
        if not require_single_horizon:
            torch.save(state, save_dir / "stage2_rollout_last.pth")
        torch.save(
            state,
            save_dir / _horizon_checkpoint_name(horizon, "last"),
        )
        if save_every_epoch:
            torch.save(
                state,
                save_dir / _epoch_checkpoint_name(horizon, epoch),
            )
        if horizon_entry:
            torch.save(
                state,
                save_dir / _horizon_checkpoint_name(horizon, "entry"),
            )
        if (
            _is_finite_number(validation_loss)
            and validation_loss < best_validation_by_horizon.get(
                int(horizon),
                float("inf"),
            )
        ):
            best_validation_by_horizon[int(horizon)] = float(validation_loss)
            torch.save(
                state,
                save_dir / _horizon_checkpoint_name(horizon, "best"),
            )
        if (
            not disable_global_best
            and _is_finite_number(validation_loss)
            and validation_loss < best_validation
        ):
            best_validation = validation_loss
            torch.save(state, save_dir / "stage2_rollout_best.pth")
        seen_horizons.add(int(horizon))
        scheduler.step()
        with (output / "rollout_training_metrics.json").open("w") as handle:
            json.dump(history, handle, indent=2)
        print(json.dumps(metrics, indent=2))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dataset", required=True)
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help=(
            "Override the Stage-1 config dataset root for Stage-2 train/val "
            "loading without changing the model configuration."
        ),
    )
    parser.add_argument(
        "--loss-mode",
        choices=[
            "frame",
            "latent_position",
            "latent",
            "latent_position_and_frame",
            "native_delta_norm",
            "native_delta",
            "native_delta_squared_norm",
            "native_delta_squared",
            "free_collision_velocity_norm",
            "free_collision_velocity",
            "free_collision_velocity_squared_norm",
            "free_collision_velocity_squared",
        ],
        help="Stage-2 rollout objective. Defaults to config['stage2_loss_mode'] or frame.",
    )
    parser.add_argument("--rollout-horizons", help="Comma-separated rollout horizon curriculum.")
    parser.add_argument("--num-epochs", type=int, help="Override stage2_num_epochs.")
    parser.add_argument("--batch-size", type=int, help="Override stage2_batch_size.")
    parser.add_argument("--num-workers", type=int, help="Override stage2_num_workers.")
    parser.add_argument("--lr", type=float, help="Override stage2_lr.")
    parser.add_argument(
        "--clip-grad-norm",
        type=float,
        help="Override stage2_clip_grad_norm. Default: 1.0.",
    )
    parser.add_argument("--device", help="Override DDLP_DEVICE/config device.")
    parser.add_argument("--max-train-batches", type=int, help="Debug cap for training batches.")
    parser.add_argument("--max-validation-batches", type=int, help="Debug cap for validation batches.")
    parser.add_argument("--latent-active-weight", type=float)
    parser.add_argument("--latent-all-weight", type=float)
    parser.add_argument(
        "--transition-position-weight",
        type=float,
        help=(
            "Position-consistency coefficient for architecture-aligned "
            "transition losses. Default: 0.1."
        ),
    )
    parser.add_argument("--slot-nms-distance-px", type=float)
    parser.add_argument(
        "--run-seed",
        type=int,
        help="Stage-2 data-order/optimization seed without changing Stage-1 weights.",
    )
    parser.add_argument(
        "--require-single-horizon",
        action="store_true",
        help="Fail unless --rollout-horizons contains exactly one value.",
    )
    parser.add_argument(
        "--validate-before-training",
        action="store_true",
        help="Validate and save an immutable hNNN_init checkpoint before any update.",
    )
    parser.add_argument(
        "--save-every-epoch",
        action="store_true",
        help="Save immutable hNNN_epochEEE checkpoints in addition to best/last.",
    )
    parser.add_argument(
        "--source-snapshot",
        action="store_true",
        help="Atomically copy the Stage-1 source into the output and load only that copy.",
    )
    parser.add_argument(
        "--source-origin",
        help="Original Stage-1 path to retain when --stage1-checkpoint is a suite snapshot.",
    )
    parser.add_argument(
        "--fail-if-output-exists",
        action="store_true",
        help="Refuse to start when the requested output directory already exists.",
    )
    parser.add_argument(
        "--disable-global-best",
        action="store_true",
        help="Do not write stage2_rollout_best.pth; use horizon-specific best files.",
    )
    parser.add_argument(
        "--require-fresh-optimizer",
        action="store_true",
        help="Fail if a Stage-2 resume checkpoint would restore optimizer state.",
    )
    parser.add_argument(
        "--train-modules",
        choices=["all_prior", "position_only", "attribute_only"],
        help=(
            "Which prior modules to finetune. Default: all_prior. "
            "For factorized priors, position_only trains only "
            "position_dyn_module."
        ),
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        help=(
            "Resume Stage-2 training from a stage2_rollout_last/best.pth "
            "checkpoint. The stage1 checkpoint is still recorded as the "
            "source, but model/optimizer/scheduler are loaded from here."
        ),
    )
    parser.add_argument(
        "--require-factorized-position-prior",
        action="store_true",
        help=(
            "Fail unless the loaded model exposes a factorized position prior. "
            "Use this with --train-modules position_only when true position-only "
            "finetuning is required."
        ),
    )
    parser.add_argument(
        "--log-contact-windows",
        action="store_true",
        help=(
            "Log free-flight, wall-only, and ball-contact fractions for the "
            "exact sampled balls training windows. Event labels are not "
            "passed to the model or loss."
        ),
    )
    args = parser.parse_args()
    overrides = {
        "stage2_dataset_root": str(args.dataset_root)
        if args.dataset_root is not None
        else None,
        "stage2_loss_mode": args.loss_mode,
        "stage2_rollout_horizons": args.rollout_horizons,
        "stage2_num_epochs": args.num_epochs,
        "stage2_batch_size": args.batch_size,
        "stage2_num_workers": args.num_workers,
        "stage2_lr": args.lr,
        "stage2_clip_grad_norm": args.clip_grad_norm,
        "device": args.device,
        "stage2_max_train_batches": args.max_train_batches,
        "stage2_max_validation_batches": args.max_validation_batches,
        "stage2_latent_active_weight": args.latent_active_weight,
        "stage2_latent_all_weight": args.latent_all_weight,
        "stage2_transition_position_weight": (
            args.transition_position_weight
        ),
        "stage2_slot_nms_distance_px": args.slot_nms_distance_px,
        "stage2_run_seed": args.run_seed,
        "stage2_require_single_horizon": (
            args.require_single_horizon or None
        ),
        "stage2_validate_before_training": (
            args.validate_before_training or None
        ),
        "stage2_save_every_epoch": args.save_every_epoch or None,
        "stage2_source_snapshot": args.source_snapshot or None,
        "stage2_source_origin": args.source_origin,
        "stage2_fail_if_output_exists": (
            args.fail_if_output_exists or None
        ),
        "stage2_disable_global_best": (
            args.disable_global_best or None
        ),
        "stage2_require_fresh_optimizer": (
            args.require_fresh_optimizer or None
        ),
        "stage2_train_modules": args.train_modules,
        "stage2_require_factorized_position_prior": (
            args.require_factorized_position_prior or None
        ),
        "stage2_log_contact_windows": args.log_contact_windows or None,
        "stage2_resume_checkpoint": str(args.resume_checkpoint)
        if args.resume_checkpoint is not None
        else None,
    }
    train_prior_rollout(
        args.dataset,
        stage1_checkpoint=args.stage1_checkpoint,
        output_dir=args.output_dir,
        overrides=overrides,
    )


if __name__ == "__main__":
    main()
