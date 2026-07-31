#!/usr/bin/env python3
"""Evaluate deterministic DDLP rollout MSE at every validation timestep."""

import argparse
import importlib
import inspect
import json
import os
import sys
from pathlib import Path

import h5py
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--matrix-dataset", default=None)
    parser.add_argument("--matrix-cell", default=None)
    parser.add_argument("--matrix-stage", default=None)
    parser.add_argument("--matrix-seed", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cond-steps", type=int, default=None)
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Defaults to the complete validation episode length.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional debugging limit. Omit to evaluate the entire validation set.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load the dataset, model, and checkpoint, then exit before inference.",
    )
    return parser.parse_args()


def load_config(run_dir):
    config_path = run_dir / "hparams.json"
    with config_path.open("r") as handle:
        return json.load(handle), config_path


def validation_horizon(config, requested_horizon):
    split_path = Path(config["root"]) / "val.hdf5"
    if not split_path.is_file():
        raise FileNotFoundError("Validation split not found: {}".format(split_path))
    with h5py.File(str(split_path), "r") as handle:
        available_horizon = int(handle["imgs"].shape[1])
        num_episodes = int(handle["imgs"].shape[0])
    if requested_horizon is None:
        horizon = available_horizon
    else:
        if requested_horizon <= 0:
            raise ValueError("--horizon must be positive")
        if requested_horizon > available_horizon:
            raise ValueError(
                "Requested horizon {} exceeds the validation length {}".format(
                    requested_horizon, available_horizon
                )
            )
        horizon = int(requested_horizon)
    return horizon, available_horizon, num_episodes, split_path


def model_kwargs(config):
    """Backward-compatible delegate to the canonical model contract."""
    helper = importlib.import_module("utils.model_config")
    return helper.object_dynamics_model_kwargs(config)



def build_model(config, device):
    models_module = importlib.import_module("models")
    model_class = models_module.ObjectDynamicsDLP
    supported = inspect.signature(model_class.__init__).parameters
    kwargs = {
        key: value
        for key, value in model_kwargs(config).items()
        if key in supported
    }
    return model_class(**kwargs).to(device)


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    return checkpoint


def main():
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    run_dir = args.run_dir.resolve()
    checkpoint_path = args.checkpoint.resolve()
    output_path = args.output.resolve()

    if not repo_dir.is_dir():
        raise NotADirectoryError("Repository not found: {}".format(repo_dir))
    if not checkpoint_path.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint_path))
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    sys.path.insert(0, str(repo_dir))
    os.chdir(str(repo_dir))

    config, config_path = load_config(run_dir)
    horizon, available_horizon, split_episodes, split_path = validation_horizon(
        config, args.horizon
    )
    cond_steps = (
        int(config.get("cond_steps", config["timestep_horizon"]))
        if args.cond_steps is None
        else int(args.cond_steps)
    )
    if not 0 < cond_steps < horizon:
        raise ValueError(
            "cond_steps must be between 1 and horizon - 1; got {} for horizon {}".format(
                cond_steps, horizon
            )
        )

    get_dataset = importlib.import_module(
        "datasets.get_dataset"
    ).get_video_dataset
    dataset = get_dataset(
        config["ds"],
        config["root"],
        seq_len=horizon,
        mode="valid",
        image_size=config["image_size"],
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    if args.max_episodes is not None:
        if args.max_episodes <= 0:
            raise ValueError("--max-episodes must be positive")
        dataset = Subset(dataset, range(min(args.max_episodes, len(dataset))))
    dataloader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=0,
        drop_last=False,
    )

    device = torch.device(args.device)
    model = build_model(config, device)
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    checkpoint_epoch = (
        checkpoint.get("epoch")
        if isinstance(checkpoint, dict)
        else None
    )
    model.eval()
    model.requires_grad_(False)

    print("Label:             {}".format(args.label))
    print("Repository:        {}".format(repo_dir))
    print("Checkpoint:        {}".format(checkpoint_path))
    print("Checkpoint epoch:  {}".format(checkpoint_epoch))
    print("Validation split:  {}".format(split_path))
    print("Episodes:          {} / {}".format(len(dataset), split_episodes))
    print("Horizon:           {} / {}".format(horizon, available_horizon))
    print("Conditioning:      {} frames".format(cond_steps))
    print("Prediction:        {} frames".format(horizon - cond_steps))
    print("Device:            {}".format(device))

    if args.dry_run:
        print("Dry run complete: dataset, model, and checkpoint loaded successfully.")
        return

    mse_sum = torch.zeros(horizon, dtype=torch.float64)
    mse_sq_sum = torch.zeros(horizon, dtype=torch.float64)
    num_sequences = 0

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc=args.label, unit="batch"):
            ground_truth = batch[0][:, :horizon].to(
                device, non_blocking=True
            )
            prediction = model.sample(
                ground_truth,
                cond_steps=cond_steps,
                num_steps=horizon - cond_steps,
                deterministic=True,
                bg_masks_from_fg=False,
            ).clamp_(0.0, 1.0)
            if prediction.shape != ground_truth.shape:
                raise RuntimeError(
                    "Prediction shape {} does not match ground truth {}".format(
                        tuple(prediction.shape), tuple(ground_truth.shape)
                    )
                )
            per_sequence_mse = (
                (prediction - ground_truth)
                .float()
                .square()
                .mean(dim=(2, 3, 4))
                .double()
                .cpu()
            )
            mse_sum += per_sequence_mse.sum(dim=0)
            mse_sq_sum += per_sequence_mse.square().sum(dim=0)
            num_sequences += int(per_sequence_mse.shape[0])

            del ground_truth, prediction, per_sequence_mse

    mse = mse_sum / num_sequences
    if num_sequences > 1:
        variance = (
            mse_sq_sum - mse_sum.square() / num_sequences
        ) / (num_sequences - 1)
        mse_std = variance.clamp_min(0.0).sqrt()
    else:
        mse_std = torch.zeros_like(mse)

    result = {
        "label": args.label,
        "matrix_dataset": args.matrix_dataset,
        "matrix_cell": args.matrix_cell,
        "matrix_stage": args.matrix_stage,
        "matrix_seed": args.matrix_seed,
        "repo_dir": str(repo_dir),
        "run_dir": str(run_dir),
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "validation_split": str(split_path),
        "num_validation_episodes": num_sequences,
        "available_validation_episodes": split_episodes,
        "horizon": horizon,
        "available_horizon": available_horizon,
        "cond_steps": cond_steps,
        "prediction_steps": horizon - cond_steps,
        "deterministic": True,
        "mse_definition": (
            "Mean squared error over RGB channels and pixels, averaged over "
            "all validation episodes independently at each timestep."
        ),
        "timesteps": list(range(horizon)),
        "mse_by_timestep": mse.tolist(),
        "mse_std_across_episodes_by_timestep": mse_std.tolist(),
        "mean_mse_all_frames": float(mse.mean()),
        "mean_mse_conditioning_frames": float(mse[:cond_steps].mean()),
        "mean_mse_predicted_frames": float(mse[cond_steps:].mean()),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(result, handle, indent=2)
    print("Saved {}".format(output_path))
    print(
        "Mean predicted-frame MSE: {:.8f}".format(
            result["mean_mse_predicted_frames"]
        )
    )


if __name__ == "__main__":
    main()
