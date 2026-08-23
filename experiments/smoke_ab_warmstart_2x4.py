#!/usr/bin/env python3
"""Run one faithful warm-started training batch for a generated matrix config."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets.get_dataset import get_video_dataset
from train_ddlp_accelerate import build_model_from_config
from utils.checkpoint_loading import (
    classify_weights_only_compatibility,
    filter_checkpoint_state_dict_for_weights_only,
)
from utils.distributed_batch import resolve_distributed_batch
from utils.loss_functions import calc_reconstruction_loss
from utils.stage1_schedule import resolve_stage1_epoch_state


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def run_smoke(
    config_path: Path,
    *,
    epoch: int = 5,
    batch_size_override: int | None = None,
    device_name: str = "cuda",
) -> dict:
    config = load_json(config_path)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke configuration")

    resolved_batch = resolve_distributed_batch(
        config, int(config["accelerate_num_processes"])
    )
    per_process_batch = (
        resolved_batch.per_process
        if batch_size_override is None
        else int(batch_size_override)
    )
    if per_process_batch <= 0:
        raise ValueError("smoke batch size must be positive")

    sequence_length = int(config["timestep_horizon"]) + 1
    dataset = get_video_dataset(
        config["ds"],
        config["root"],
        seq_len=sequence_length,
        mode="train",
        image_size=int(config["image_size"]),
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    dataloader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=per_process_batch,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    batch = next(iter(dataloader))
    x = batch[0].to(device, non_blocking=device.type == "cuda")
    if x.shape[0] != per_process_batch or x.shape[1] != sequence_length:
        raise ValueError(
            f"unexpected smoke batch shape {tuple(x.shape)} for "
            f"batch={per_process_batch}, sequence={sequence_length}"
        )

    model = build_model_from_config(config).to(device)
    checkpoint = torch.load(config["pretrained_path"], map_location=device)
    state_dict = checkpoint["model_state_dict"]
    exclusions = tuple(config["checkpoint_exclude_prefixes"])
    filtered, shape_skips, target_skips = (
        filter_checkpoint_state_dict_for_weights_only(
            state_dict,
            model,
            ignore_shape_mismatch=False,
            exclude_prefixes=exclusions,
        )
    )
    if shape_skips or target_skips:
        raise ValueError(
            f"warm-start filter skipped tensors: "
            f"shape={shape_skips}, target={target_skips}"
        )
    incompatible = model.load_state_dict(filtered, strict=False)
    compatibility = classify_weights_only_compatibility(
        incompatible,
        allowed_missing_prefixes=exclusions,
    )
    if not compatibility.compatible:
        raise ValueError(f"warm-start incompatibility: {compatibility}")
    if config.get("reset_posterior_logvar_on_load", False):
        model.reset_position_logvar_outputs()

    state = resolve_stage1_epoch_state(
        config, epoch, sequence_length=sequence_length
    )
    freeze_status = model.set_proposal_freeze(
        freeze=state.proposal_freeze_active,
        target=config.get("proposal_freeze_target", "full"),
    )
    model.train()
    optimizer = optim.Adam(
        model.get_parameters(),
        lr=float(config["lr"]),
        betas=tuple(config["adam_betas"]),
        eps=float(config["adam_eps"]),
        weight_decay=float(config["weight_decay"]),
    )
    optimizer.zero_grad()
    output = model(
        x,
        x_prior=x,
        deterministic=state.deterministic,
        warmup=state.warmup_active,
        noisy=state.noisy,
        bg_masks_from_fg=False,
        forward_dyn=state.run_dynamics,
        train_enc_prior=bool(config["train_enc_prior"]),
        num_static_frames=int(config["num_static_frames"]),
        apply_bg_shuffle=False,
        use_tracking_encoder=state.use_tracking_encoder,
        run_dynamics=state.run_dynamics,
        offset_scale=state.offset_scale,
        proposal_context_indices=state.proposal_context_indices,
        proposal_context_aggregate=config.get(
            "proposal_context_aggregate", "pool_nms"
        ),
        proposal_context_scale_source=config.get(
            "proposal_context_scale_source", "selected_context"
        ),
    )
    discount = torch.zeros(
        int(config["timestep_horizon"]), device=device
    )
    if state.run_dynamics:
        losses = model.calc_elbo(
            x,
            output,
            warmup=state.warmup_active,
            beta_kl=float(config["beta_kl"]),
            beta_dyn=state.beta_dyn,
            beta_rec=float(config["beta_rec"]),
            kl_balance=float(config["kl_balance"]),
            dynamic_discount=discount,
            recon_loss_type=config["recon_loss_type"],
            recon_loss_func=calc_reconstruction_loss,
            beta_dyn_rec=float(config["beta_dyn_rec"]),
            num_static=int(config["num_static_frames"]),
            noisy=state.noisy,
        )
    else:
        losses = model.calc_elbo_static(
            x,
            output,
            warmup=state.warmup_active,
            beta_kl=float(config["beta_kl"]),
            beta_dyn=float(config["beta_dyn"]),
            beta_rec=float(config["beta_rec"]),
            kl_balance=float(config["kl_balance"]),
            dynamic_discount=discount,
            recon_loss_type=config["recon_loss_type"],
            recon_loss_func=calc_reconstruction_loss,
            noisy=state.noisy,
        )
    loss = losses["loss"]
    if not math.isfinite(float(loss.detach().cpu())):
        raise ValueError(f"non-finite one-batch loss: {loss}")
    loss.backward()
    optimizer.step()

    result = {
        "status": "passed",
        "config": str(config_path.resolve()),
        "matrix_column": config["matrix_column"],
        "cell": config["experiment_cell"],
        "epoch": int(epoch),
        "microbatch_size": per_process_batch,
        "gradient_accumulation_steps": (
            resolved_batch.gradient_accumulation_steps
        ),
        "effective_global_batch_size": resolved_batch.effective_global,
        "sequence_length": sequence_length,
        "tracking": bool(state.use_tracking_encoder),
        "dynamics": bool(state.run_dynamics),
        "loss": float(loss.detach().cpu()),
        "loaded_tensors": len(filtered),
        "proposal_freeze": freeze_status,
        "device": str(device),
        "max_cuda_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None
        ),
    }
    print(json.dumps(result, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=5)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_smoke(
        args.config.expanduser().resolve(),
        epoch=args.epoch,
        batch_size_override=args.batch_size,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
