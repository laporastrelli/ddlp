#!/usr/bin/env python3
"""Train a frozen-prior one-shot residual refiner for native-delta DDLP."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from datasets.get_dataset import get_video_dataset
from eval.eval_full_rollout_mse import build_model, load_checkpoint
from modules.trajectory_refiner import TrajectoryResidualRefiner
from train_prior_rollout import _dataset_split_fingerprint, _sha256_file
from utils.trajectory_refinement import (
    apply_displacement_residual,
    build_refiner_batch,
    build_refiner_features,
    refiner_input_dim,
    require_native_delta_prior,
)
from utils.util_func import get_config


class DeterministicEpochSampler(Sampler):
    """Seeded epoch permutation shared exactly by paired C/D runs."""

    def __init__(self, data_source, seed):
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(len(self.data_source), generator=generator).tolist())

    def __len__(self):
        return len(self.data_source)


def _state_dict_sha256(state_dict):
    digest = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _parameter_norm(parameters):
    with torch.no_grad():
        return math.sqrt(
            sum(parameter.detach().float().square().sum().item() for parameter in parameters)
        )


def _gradient_norm(parameters):
    with torch.no_grad():
        return math.sqrt(
            sum(
                parameter.grad.detach().float().square().sum().item()
                for parameter in parameters
                if parameter.grad is not None
            )
        )


def _clone_parameters(parameters):
    return [parameter.detach().clone() for parameter in parameters]


def _update_norm(parameters, before):
    with torch.no_grad():
        return math.sqrt(
            sum(
                (parameter.detach().float() - old.float()).square().sum().item()
                for parameter, old in zip(parameters, before)
            )
        )


def _loss_and_diagnostics(refiner, model, video, cond_steps, horizon):
    batch = build_refiner_batch(model, video, cond_steps, horizon)
    features = build_refiner_features(batch)
    predicted_residual = refiner(features)
    target_residual = batch["residual_target"]
    loss = 0.5 * (predicted_residual - target_residual).square().sum(dim=-1).mean()
    _, refined_q = apply_displacement_residual(
        batch["q_context_last"],
        batch["d_prior"],
        predicted_residual,
    )
    position_mse = (refined_q - batch["q_posterior"]).square().mean()
    prior_position_mse = (
        batch["q_prior"] - batch["q_posterior"]
    ).square().mean()
    correction_norm = torch.linalg.vector_norm(
        predicted_residual, dim=-1
    ).mean()
    target_norm = torch.linalg.vector_norm(target_residual, dim=-1).mean()
    displacement_norm = torch.linalg.vector_norm(
        batch["d_prior"], dim=-1
    ).mean()
    cosine = torch.nn.functional.cosine_similarity(
        predicted_residual.reshape(-1, 2),
        target_residual.reshape(-1, 2),
        dim=-1,
        eps=1e-8,
    ).mean()
    diagnostics = {
        "residual_target_mse": (
            predicted_residual - target_residual
        ).square().mean(),
        "integrated_position_mse": position_mse,
        "prior_position_mse": prior_position_mse,
        "correction_norm": correction_norm,
        "target_residual_norm": target_norm,
        "prior_displacement_norm": displacement_norm,
        "correction_to_displacement_ratio": correction_norm
        / displacement_norm.clamp_min(1e-8),
        "correction_target_cosine": cosine,
    }
    return loss, diagnostics


@torch.no_grad()
def _validate(refiner, model, loader, device, cond_steps, horizon, max_batches):
    refiner.eval()
    values = []
    diagnostics = {}
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        video = batch[0].to(device, non_blocking=True)
        loss, batch_diagnostics = _loss_and_diagnostics(
            refiner, model, video, cond_steps, horizon
        )
        values.append(loss.detach())
        for name, value in batch_diagnostics.items():
            diagnostics.setdefault(name, []).append(value.detach())
    if not values:
        raise RuntimeError("No refiner validation batches were processed")
    return {
        "validation_refiner_loss": torch.stack(values).mean().item(),
        **{
            f"validation_{name}": torch.stack(items).mean().item()
            for name, items in diagnostics.items()
        },
    }


def _checkpoint_payload(
    refiner,
    optimizer,
    scheduler,
    *,
    epoch,
    metrics,
    prior_checkpoint,
    prior_sha256,
    prior_epoch,
    prior_model_state_sha256,
    config,
):
    return {
        "training_stage": "trajectory_refiner",
        "epoch": int(epoch),
        "refiner_state_dict": refiner.state_dict(),
        "refiner_architecture": refiner.architecture,
        "normalization_statistics": {
            "input": "per-token LayerNorm after learned projection",
            "target": "native latent displacement residual, unscaled",
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "prior_checkpoint": str(prior_checkpoint),
        "prior_checkpoint_sha256": prior_sha256,
        "prior_checkpoint_epoch": prior_epoch,
        "prior_model_state_sha256": prior_model_state_sha256,
        "refiner_mode": refiner.mode,
        "refiner_horizon": int(config["refiner_horizon"]),
        "all_slots_refined": True,
        "active_slot_mask": None,
        "metrics": metrics,
    }


def train(args):
    config = get_config(str(args.config))
    prior_type = require_native_delta_prior(config)
    seed = int(args.run_seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        args.device
        if "cuda" not in args.device or torch.cuda.is_available()
        else "cpu"
    )
    dataset_root = Path(args.dataset_root or config["root"]).expanduser().resolve()
    prior_checkpoint = Path(args.prior_checkpoint).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if not prior_checkpoint.is_file():
        raise FileNotFoundError(f"Prior checkpoint not found: {prior_checkpoint}")
    if output.exists() and args.fail_if_output_exists:
        raise FileExistsError(f"Refusing to reuse output directory: {output}")
    saves = output / "saves"
    saves.mkdir(parents=True, exist_ok=True)

    prior_sha256 = _sha256_file(prior_checkpoint)
    if args.expected_prior_sha256 and prior_sha256 != args.expected_prior_sha256:
        raise RuntimeError(
            f"Prior SHA-256 {prior_sha256} does not match {args.expected_prior_sha256}"
        )
    model = build_model(config, device)
    prior_payload = load_checkpoint(model, prior_checkpoint, device)
    prior_epoch = (
        int(prior_payload["epoch"])
        if isinstance(prior_payload, dict) and "epoch" in prior_payload
        else None
    )
    model.eval().requires_grad_(False)
    prior_model_state_sha256 = _state_dict_sha256(model.state_dict())

    cond_steps = int(args.cond_steps or config.get("cond_steps", config["timestep_horizon"]))
    horizon = int(args.refiner_horizon)
    sequence_length = cond_steps + horizon
    dataset_kwargs = dict(config.get("dataset_kwargs") or {})
    train_dataset = get_video_dataset(
        config["ds"],
        str(dataset_root),
        seq_len=sequence_length,
        mode="train",
        image_size=config["image_size"],
        dataset_kwargs=dataset_kwargs,
    )
    validation_dataset = get_video_dataset(
        config["ds"],
        str(dataset_root),
        seq_len=sequence_length,
        mode="valid",
        image_size=config["image_size"],
        dataset_kwargs=dataset_kwargs,
    )
    sampler = DeterministicEpochSampler(train_dataset, seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    refiner = TrajectoryResidualRefiner(
        input_dim=refiner_input_dim(model),
        hidden_dim=args.refiner_hidden_dim,
        layers=args.refiner_layers,
        heads=args.refiner_heads,
        mode=args.refiner_mode,
        dropout=args.refiner_dropout,
    ).to(device)
    parameters = list(refiner.parameters())
    optimizer = torch.optim.Adam(
        parameters,
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1, gamma=args.scheduler_gamma
    )

    dataset_manifest = {
        "root": str(dataset_root),
        "train": _dataset_split_fingerprint(dataset_root, "train"),
        "val": _dataset_split_fingerprint(dataset_root, "val"),
    }
    run_config = {
        **config,
        "training_stage": "trajectory_refiner",
        "resolved_position_prior_type": prior_type,
        "prior_checkpoint": str(prior_checkpoint),
        "prior_checkpoint_sha256": prior_sha256,
        "prior_checkpoint_epoch": prior_epoch,
        "prior_model_state_sha256": prior_model_state_sha256,
        "dataset_root": str(dataset_root),
        "dataset_manifest": dataset_manifest,
        "cond_steps": cond_steps,
        "refiner_mode": args.refiner_mode,
        "refiner_horizon": horizon,
        "refiner_hidden_dim": args.refiner_hidden_dim,
        "refiner_layers": args.refiner_layers,
        "refiner_heads": args.refiner_heads,
        "refiner_dropout": args.refiner_dropout,
        "refiner_lr": args.lr,
        "refiner_run_seed": seed,
        "refiner_num_epochs": args.num_epochs,
        "refiner_batch_size": args.batch_size,
        "refiner_max_train_batches": args.max_train_batches,
        "refiner_max_validation_batches": args.max_validation_batches,
        "refiner_clip_grad_norm": args.clip_grad_norm,
        "refiner_loss": "0.5 * squared native-displacement residual norm",
        "all_slots_refined": True,
        "active_slot_mask": None,
        "data_order": "randperm(seed + epoch) over deterministic dataset windows",
    }
    with (output / "hparams.json").open("w") as handle:
        json.dump(run_config, handle, indent=2)
    with (output / "dataset_manifest.json").open("w") as handle:
        json.dump(dataset_manifest, handle, indent=2)

    initial_validation = _validate(
        refiner,
        model,
        validation_loader,
        device,
        cond_steps,
        horizon,
        args.max_validation_batches,
    )
    init_metrics = {
        "epoch": -1,
        "checkpoint_kind": "init",
        "learning_rate": args.lr,
        "parameter_norm": _parameter_norm(parameters),
        "gradient_norm_before_clipping": None,
        "gradient_norm_after_clipping": None,
        "update_norm": 0.0,
        "update_to_parameter_norm": 0.0,
        **initial_validation,
    }
    init_payload = _checkpoint_payload(
        refiner,
        optimizer,
        scheduler,
        epoch=-1,
        metrics=init_metrics,
        prior_checkpoint=prior_checkpoint,
        prior_sha256=prior_sha256,
        prior_epoch=prior_epoch,
        prior_model_state_sha256=prior_model_state_sha256,
        config=run_config,
    )
    tag = f"h{horizon:03d}"
    torch.save(init_payload, saves / f"refiner_{tag}_init.pth")
    torch.save(init_payload, saves / f"refiner_{tag}_best.pth")
    history = [init_metrics]
    best_validation = initial_validation["validation_refiner_loss"]

    for epoch in range(args.num_epochs):
        sampler.set_epoch(epoch)
        refiner.train()
        before = _clone_parameters(parameters)
        parameter_norm_before = _parameter_norm(parameters)
        losses = []
        diagnostics = {}
        gradients_before = []
        gradients_after = []
        progress = tqdm(train_loader, desc=f"refiner {args.refiner_mode} h={horizon} e={epoch}")
        for batch_index, batch in enumerate(progress):
            if args.max_train_batches is not None and batch_index >= args.max_train_batches:
                break
            video = batch[0].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, batch_diagnostics = _loss_and_diagnostics(
                refiner, model, video, cond_steps, horizon
            )
            loss.backward()
            before_clip = torch.nn.utils.clip_grad_norm_(
                parameters, args.clip_grad_norm
            )
            gradients_before.append(float(before_clip))
            gradients_after.append(_gradient_norm(parameters))
            optimizer.step()
            losses.append(loss.detach())
            for name, value in batch_diagnostics.items():
                diagnostics.setdefault(name, []).append(value.detach())
            progress.set_postfix(loss=float(loss.detach()))
        if not losses:
            raise RuntimeError("No refiner training batches were processed")

        validation = _validate(
            refiner,
            model,
            validation_loader,
            device,
            cond_steps,
            horizon,
            args.max_validation_batches,
        )
        update_norm = _update_norm(parameters, before)
        metrics = {
            "epoch": epoch,
            "checkpoint_kind": "epoch",
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_refiner_loss": torch.stack(losses).mean().item(),
            "gradient_norm_before_clipping": float(np.mean(gradients_before)),
            "gradient_norm_after_clipping": float(np.mean(gradients_after)),
            "parameter_norm": _parameter_norm(parameters),
            "update_norm": update_norm,
            "update_to_parameter_norm": update_norm / max(parameter_norm_before, 1e-12),
            **{
                f"train_{name}": torch.stack(items).mean().item()
                for name, items in diagnostics.items()
            },
            **validation,
        }
        history.append(metrics)
        payload = _checkpoint_payload(
            refiner,
            optimizer,
            scheduler,
            epoch=epoch,
            metrics=metrics,
            prior_checkpoint=prior_checkpoint,
            prior_sha256=prior_sha256,
            prior_epoch=prior_epoch,
            prior_model_state_sha256=prior_model_state_sha256,
            config=run_config,
        )
        torch.save(payload, saves / f"refiner_{tag}_epoch{epoch:03d}.pth")
        torch.save(payload, saves / f"refiner_{tag}_last.pth")
        if validation["validation_refiner_loss"] < best_validation:
            best_validation = validation["validation_refiner_loss"]
            torch.save(payload, saves / f"refiner_{tag}_best.pth")
        scheduler.step()
        with (output / "refiner_training_metrics.json").open("w") as handle:
            json.dump(history, handle, indent=2)
        print(json.dumps(metrics, indent=2))

    final_prior_hash = _state_dict_sha256(model.state_dict())
    if final_prior_hash != prior_model_state_sha256:
        raise RuntimeError("Frozen DDLP parameters changed during refiner training")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--config", type=Path, required=True)
    parser.add_argument("--prior-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-prior-sha256")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--refiner-mode",
        choices=["causal_one_shot", "bidirectional_one_shot"],
        required=True,
    )
    parser.add_argument("--refiner-horizon", type=int, required=True)
    parser.add_argument("--refiner-hidden-dim", type=int, default=256)
    parser.add_argument("--refiner-layers", type=int, default=4)
    parser.add_argument("--refiner-heads", type=int, default=8)
    parser.add_argument("--refiner-dropout", type=float, default=0.0)
    parser.add_argument("--cond-steps", type=int)
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=250)
    parser.add_argument("--max-validation-batches", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scheduler-gamma", type=float, default=1.0)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--fail-if-output-exists", action="store_true")
    args = parser.parse_args()
    if args.refiner_horizon < 1:
        parser.error("--refiner-horizon must be positive")
    if args.num_epochs < 1 or args.batch_size < 1:
        parser.error("--num-epochs and --batch-size must be positive")
    if args.clip_grad_norm <= 0:
        parser.error("--clip-grad-norm must be positive")
    return args


if __name__ == "__main__":
    train(parse_args())
