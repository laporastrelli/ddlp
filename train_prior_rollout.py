#!/usr/bin/env python3
"""Stage 2: prior-only open-loop rollout training for DDLP."""

import argparse
import json
import os
import random
from pathlib import Path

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


def _checkpoint_state(model, optimizer, scheduler, epoch, source, metrics):
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "training_stage": "prior_rollout",
        "stage1_checkpoint": str(source),
        "metrics": metrics,
    }


def _is_finite_number(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _horizon_checkpoint_name(horizon, kind):
    return f"stage2_rollout_h{int(horizon):03d}_{kind}.pth"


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
    }
    mode = aliases.get(mode, mode)
    valid = {"frame", "latent_position", "latent_position_and_frame"}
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


def _rollout_loss(model, video, cond_steps, horizon, config):
    video = video[:, : cond_steps + horizon].contiguous()
    loss_mode = _normalise_loss_mode(config.get("stage2_loss_mode", "frame"))
    needs_latent = loss_mode in {"latent_position", "latent_position_and_frame"}
    sample = model.sample(
        video,
        cond_steps=cond_steps,
        num_steps=horizon,
        deterministic=True,
        bg_masks_from_fg=False,
        return_z=needs_latent,
        detach_z=not needs_latent,
        decode=loss_mode != "latent_position",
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
    config["stage2_loss_mode"] = _normalise_loss_mode(
        config.get("stage2_loss_mode", "frame")
    )
    config["stage2_train_modules"] = _normalise_train_modules(
        config.get("stage2_train_modules", "all_prior")
    )
    seed = int(config.get("seed", 0))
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
    source = Path(
        stage1_checkpoint
        or config.get("stage2_source_checkpoint")
        or config.get("pretrained_path")
        or ""
    ).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            "Stage 2 requires a Stage 1 checkpoint; not found: "
            f"{source}"
        )
    output = Path(
        output_dir
        or config.get("stage2_output_dir")
        or source.parent.parent / "stage2_rollout"
    ).expanduser().resolve()
    save_dir = output / "saves"
    save_dir.mkdir(parents=True, exist_ok=True)

    horizons = _parse_horizons(
        config.get("stage2_rollout_horizons", [7, 15, 30, 50])
    )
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

    train_dataset = get_video_dataset(
        config["ds"],
        config["root"],
        seq_len=max_sequence_length,
        mode="train",
        image_size=config["image_size"],
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    validation_dataset = get_video_dataset(
        config["ds"],
        config["root"],
        seq_len=max_sequence_length,
        mode="valid",
        image_size=config["image_size"],
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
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
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    resume_checkpoint = config.get("stage2_resume_checkpoint")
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
        }
    )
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

    for epoch in range(start_epoch, num_epochs):
        horizon = _active_horizon(epoch, num_epochs, horizons)
        horizon_entry = int(horizon) not in seen_horizons
        model.eval()
        for module in trainable_modules:
            module.train()
        epoch_losses = []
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
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = _rollout_loss(
                model,
                video,
                cond_steps,
                horizon,
                config,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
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
        metrics = {
            "epoch": epoch,
            "horizon": horizon,
            "horizon_entry": horizon_entry,
            "horizon_checkpoint_tag": f"h{int(horizon):03d}",
            "stage2_loss_mode": config["stage2_loss_mode"],
            "train_rollout_loss": torch.stack(epoch_losses).mean().item(),
            "validation_rollout_loss": validation_loss,
            "train_rollout_mse": torch.stack(epoch_losses).mean().item(),
            "validation_rollout_mse": validation_loss,
            "validation_mse_by_predicted_timestep": validation_curve,
        }
        metrics.update(validation_components)
        history.append(metrics)
        state = _checkpoint_state(
            model, optimizer, scheduler, epoch, source, metrics
        )
        torch.save(state, save_dir / "stage2_rollout_last.pth")
        torch.save(
            state,
            save_dir / _horizon_checkpoint_name(horizon, "last"),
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
        if _is_finite_number(validation_loss) and validation_loss < best_validation:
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
        "--loss-mode",
        choices=["frame", "latent_position", "latent", "latent_position_and_frame"],
        help="Stage-2 rollout objective. Defaults to config['stage2_loss_mode'] or frame.",
    )
    parser.add_argument("--rollout-horizons", help="Comma-separated rollout horizon curriculum.")
    parser.add_argument("--num-epochs", type=int, help="Override stage2_num_epochs.")
    parser.add_argument("--batch-size", type=int, help="Override stage2_batch_size.")
    parser.add_argument("--num-workers", type=int, help="Override stage2_num_workers.")
    parser.add_argument("--lr", type=float, help="Override stage2_lr.")
    parser.add_argument("--device", help="Override DDLP_DEVICE/config device.")
    parser.add_argument("--max-train-batches", type=int, help="Debug cap for training batches.")
    parser.add_argument("--max-validation-batches", type=int, help="Debug cap for validation batches.")
    parser.add_argument("--latent-active-weight", type=float)
    parser.add_argument("--latent-all-weight", type=float)
    parser.add_argument("--slot-nms-distance-px", type=float)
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
    args = parser.parse_args()
    overrides = {
        "stage2_loss_mode": args.loss_mode,
        "stage2_rollout_horizons": args.rollout_horizons,
        "stage2_num_epochs": args.num_epochs,
        "stage2_batch_size": args.batch_size,
        "stage2_num_workers": args.num_workers,
        "stage2_lr": args.lr,
        "device": args.device,
        "stage2_max_train_batches": args.max_train_batches,
        "stage2_max_validation_batches": args.max_validation_batches,
        "stage2_latent_active_weight": args.latent_active_weight,
        "stage2_latent_all_weight": args.latent_all_weight,
        "stage2_slot_nms_distance_px": args.slot_nms_distance_px,
        "stage2_train_modules": args.train_modules,
        "stage2_require_factorized_position_prior": (
            args.require_factorized_position_prior or None
        ),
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
