#!/usr/bin/env python3
"""Stage 2: prior-only open-loop rollout training for DDLP."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.get_dataset import get_video_dataset
from eval.eval_full_rollout_mse import build_model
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


def _set_prior_only_trainable(model):
    model.requires_grad_(False)
    modules = []
    if getattr(model, "uses_factorized_position_prior", False):
        modules.append(model.position_dyn_module)
        if getattr(model, "attribute_dyn_module", None) is not None:
            modules.append(model.attribute_dyn_module)
    else:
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


def _rollout_loss(model, video, cond_steps, horizon):
    video = video[:, : cond_steps + horizon]
    prediction = model.sample(
        video,
        cond_steps=cond_steps,
        num_steps=horizon,
        deterministic=True,
        bg_masks_from_fg=False,
    )
    predicted_future = prediction[:, cond_steps:]
    target_future = video[:, cond_steps:]
    per_timestep = (
        predicted_future - target_future
    ).square().mean(dim=(0, 2, 3, 4))
    return per_timestep.mean(), per_timestep


@torch.no_grad()
def _validate(model, dataloader, device, cond_steps, horizon, max_batches):
    model.eval()
    losses = []
    curves = []
    for batch_index, batch in enumerate(dataloader):
        if max_batches is not None and batch_index >= max_batches:
            break
        video = batch[0].to(device, non_blocking=True)
        loss, curve = _rollout_loss(model, video, cond_steps, horizon)
        losses.append(loss.detach())
        curves.append(curve.detach())
    if not losses:
        raise RuntimeError("No Stage 2 validation batches were processed")
    return (
        torch.stack(losses).mean().item(),
        torch.stack(curves).mean(dim=0).cpu().tolist(),
    )


def train_prior_rollout(config_path, stage1_checkpoint=None, output_dir=None):
    config = get_config(str(config_path))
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
    trainable_modules, parameters = _set_prior_only_trainable(model)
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
    clip_grad = float(config.get("stage2_clip_grad_norm", 1.0))

    stage2_config = dict(config)
    stage2_config.update(
        {
            "training_stage": "prior_rollout",
            "stage2_source_checkpoint": str(source),
            "stage2_output_dir": str(output),
            "stage2_rollout_horizons": horizons,
        }
    )
    with (output / "hparams.json").open("w") as handle:
        json.dump(stage2_config, handle, indent=2)

    best_validation = float("inf")
    history = []
    for epoch in range(num_epochs):
        horizon = _active_horizon(epoch, num_epochs, horizons)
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
            loss, _ = _rollout_loss(
                model, video, cond_steps, horizon
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            optimizer.step()
            epoch_losses.append(loss.detach())
            progress.set_postfix(loss=float(loss.detach()))
        if not epoch_losses:
            raise RuntimeError("No Stage 2 training batches were processed")

        validation_loss, validation_curve = _validate(
            model,
            validation_loader,
            device,
            cond_steps,
            horizon,
            max_validation_batches,
        )
        metrics = {
            "epoch": epoch,
            "horizon": horizon,
            "train_rollout_mse": torch.stack(epoch_losses).mean().item(),
            "validation_rollout_mse": validation_loss,
            "validation_mse_by_predicted_timestep": validation_curve,
        }
        history.append(metrics)
        state = _checkpoint_state(
            model, optimizer, scheduler, epoch, source, metrics
        )
        torch.save(state, save_dir / "stage2_rollout_last.pth")
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(state, save_dir / "stage2_rollout_best.pth")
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
    args = parser.parse_args()
    train_prior_rollout(
        args.dataset,
        stage1_checkpoint=args.stage1_checkpoint,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
