#!/usr/bin/env python3
"""Analyze bounded-residual transition diagnostics during prior rollout.

This script is intentionally target-light: it does not need rendered frames or
ground-truth trajectories.  It rolls out the factorized position prior from a
conditioning window and inspects the diagnostic tensors emitted by
``BoundedResidualTransition``:

    p_{t+1} = p_t + v_t dt + eta * gate * u / (1 + ||u||)

The main question is whether the residual branch is useful, unused, capped too
tightly, or firing away from contacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path("/data2/users/lr4617/ddlp_minimal_equivariant"),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Stage directory containing hparams.json and saves/.",
    )
    parser.add_argument(
        "--checkpoint",
        default="last",
        help="'last', 'best_lpips', 'best', or a direct checkpoint path/name.",
    )
    parser.add_argument("--split", default="valid", choices=["valid", "val", "test", "train"])
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--contact-margin-px", type=float, default=1.0)
    parser.add_argument("--wall-margin-px", type=float, default=1.0)
    parser.add_argument("--saturation-threshold", type=float, default=0.8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Defaults to <run-dir>/bounded_residual_diagnostics/"
            "<checkpoint>_h<horizon>_c<cond_steps>."
        ),
    )
    parser.add_argument(
        "--save-arrays",
        action="store_true",
        help="Save compact per-object diagnostic arrays as an NPZ file.",
    )
    parser.add_argument(
        "--max-boxplot-points",
        type=int,
        default=200_000,
        help="Maximum diagnostic samples retained per contact category for boxplots.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _safe_device(requested: str) -> torch.device:
    requested = str(requested)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA requested ({requested}) but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_config(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / "hparams.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing hparams.json: {path}")
    return json.loads(path.read_text())


def _resolve_checkpoint(run_dir: Path, checkpoint: str) -> Path:
    saves = run_dir / "saves"
    aliases = {
        "last": ["stage1_native_last.pth", "stage2_rollout_last.pth"],
        "best": ["stage1_native_best.pth", "stage2_rollout_best.pth"],
        "best_lpips": ["stage1_native_best_lpips.pth"],
        "stage2_last": ["stage2_rollout_last.pth"],
        "stage2_best": ["stage2_rollout_best.pth"],
    }
    if checkpoint in aliases:
        candidates = [saves / name for name in aliases[checkpoint]]
        path = next((p for p in candidates if p.is_file()), candidates[0])
    else:
        candidate = Path(checkpoint)
        path = candidate if candidate.is_absolute() else saves / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _checkpoint_epoch(checkpoint: Any) -> Optional[int]:
    if isinstance(checkpoint, dict):
        epoch = checkpoint.get("epoch")
        return None if epoch is None else int(epoch)
    return None


def _validation_horizon(config: Dict[str, Any], split: str, horizon: int) -> tuple[int, int, int, Path]:
    split_name = "val" if split == "valid" else split
    split_path = Path(config["root"]) / f"{split_name}.hdf5"
    if not split_path.is_file():
        raise FileNotFoundError(f"Dataset split not found: {split_path}")
    with h5py.File(str(split_path), "r") as handle:
        available = int(handle["imgs"].shape[1])
        episodes = int(handle["imgs"].shape[0])
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if horizon > available:
        raise ValueError(f"horizon={horizon} exceeds available frames={available}")
    return int(horizon), available, episodes, split_path


def _as_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()


def _last_time(tensor: torch.Tensor, context_time: int) -> torch.Tensor:
    """Return the last context-time slice when a diagnostic is temporal."""
    if (
        isinstance(tensor, torch.Tensor)
        and tensor.ndim >= 2
        and int(tensor.shape[1]) == int(context_time)
    ):
        return tensor[:, -1]
    return tensor


def _finite_values(values: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if mask is not None:
        values = values[np.asarray(mask, dtype=bool)]
    values = values[np.isfinite(values)]
    return values


class MetricAccumulator:
    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, values: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
        finite = _finite_values(values, mask)
        if finite.size == 0:
            return
        self.sum += float(finite.sum())
        self.count += int(finite.size)

    @property
    def mean(self) -> float:
        if self.count == 0:
            return float("nan")
        return float(self.sum / self.count)


def _update(acc: Dict[int, Dict[str, MetricAccumulator]], step: int, name: str, values: np.ndarray, mask=None) -> None:
    acc[step][name].update(values, mask)


def _sample_for_boxplot(
    reservoir: Dict[str, list[np.ndarray]],
    key: str,
    values: np.ndarray,
    mask: Optional[np.ndarray],
    *,
    max_points: int,
) -> None:
    finite = _finite_values(values, mask)
    if finite.size == 0 or max_points <= 0:
        return
    current = sum(x.size for x in reservoir[key])
    remaining = max_points - current
    if remaining <= 0:
        return
    if finite.size > remaining:
        idx = np.linspace(0, finite.size - 1, remaining).astype(np.int64)
        finite = finite[idx]
    reservoir[key].append(finite.astype(np.float32, copy=False))


def _compute_contact_masks(
    position_px: torch.Tensor,
    radius_px: torch.Tensor,
    *,
    image_size: int,
    contact_margin_px: float,
    wall_margin_px: float,
) -> Dict[str, np.ndarray]:
    # position_px uses the dynamics prior's centered pixel coordinates.
    pos = _as_numpy(position_px)
    radius = _as_numpy(radius_px).squeeze(-1)
    batch, particles = pos.shape[:2]
    diffs = pos[:, :, None, :] - pos[:, None, :, :]
    pair_dist = np.linalg.norm(diffs, axis=-1)
    r_sum = radius[:, :, None] + radius[:, None, :]
    eye = np.eye(particles, dtype=bool)[None]
    pair_contact = (pair_dist <= (r_sum + float(contact_margin_px))) & (~eye)
    object_contact = pair_contact.any(axis=-1)

    half = float(image_size) / 2.0
    wall_limit = half - radius - float(wall_margin_px)
    wall_contact = np.any(np.abs(pos) >= wall_limit[..., None], axis=-1)
    free = ~(object_contact | wall_contact)
    return {
        "pair_contact": pair_contact,
        "object_contact": object_contact,
        "wall_contact": wall_contact,
        "free": free,
        "any_contact": object_contact | wall_contact,
        "radius_px": radius,
        "pair_distance_px": pair_dist,
    }


def _prepare_conditioning(
    model: torch.nn.Module,
    video: torch.Tensor,
    *,
    cond_steps: int,
    num_static_frames: int,
) -> Dict[str, Any]:
    batch_size = int(video.shape[0])
    recenter_bg = model._recenter_background_reference(
        batch_size * cond_steps, video.device, video.dtype
    )
    cond = video[:, :cond_steps]
    fg_dict = model.fg_sequential_opt(
        cond,
        deterministic=True,
        x_prior=cond,
        reshape=True,
        recenter_bg=recenter_bg,
    )
    q_context = (fg_dict["z_base"] + fg_dict["mu_offset"]).view(
        batch_size, cond_steps, model.n_kp_enc, 2
    )
    z_scale_v = fg_dict["z_scale"].view(
        batch_size, cond_steps, *fg_dict["z_scale"].shape[1:]
    )
    z_scale_static = z_scale_v.mean(dim=1)
    z_features_context, z_features_static = model._build_decode_features(
        fg_dict["mu_features"],
        fg_dict["z_features"],
        batch_size,
        cond_steps,
        cond_steps,
    )
    if z_features_static is None:
        z_features_static = z_features_context.view(
            batch_size, cond_steps, *z_features_context.shape[1:]
        )[:, -1]

    environment_tokens = None
    if hasattr(model.position_dyn_module, "encode_environment"):
        if model.use_fg_derived_bg_mask:
            bg_mask = fg_dict["bg_mask"]
        else:
            bg_mask = torch.ones_like(fg_dict["bg_mask"])
        environment_tokens = model.position_dyn_module.encode_environment(
            cond,
            bg_mask.view(batch_size, cond_steps, *bg_mask.shape[1:]),
        )
    radius_px = model.position_dyn_module.geometry_adapter(
        z_scale_static,
        batch_size=batch_size,
        n_particles=model.n_kp_enc,
        device=video.device,
        dtype=video.dtype,
    )
    return {
        "q_context": q_context,
        "scale_static": z_scale_static,
        "content_static": z_features_static,
        "environment_tokens": environment_tokens,
        "radius_px": radius_px,
    }


def _plot_outputs(output_dir: Path, rows: list[Dict[str, Any]], boxplot_values: Dict[str, list[np.ndarray]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - plotting is best-effort.
        print(f"[warn] Could not import matplotlib; skipping plots: {exc}")
        return

    if not rows:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    step = np.asarray([r["prediction_step"] for r in rows], dtype=np.int64)

    def series(name: str) -> np.ndarray:
        return np.asarray([float(r.get(name, np.nan)) for r in rows], dtype=np.float64)

    plots = [
        (
            "residual_norm_vs_time.png",
            [
                ("all", "step_norm_px_mean"),
                ("free", "step_norm_px_free_mean"),
                ("object contact", "step_norm_px_object_contact_mean"),
                ("wall contact", "step_norm_px_wall_contact_mean"),
            ],
            "bounded residual step norm [px]",
        ),
        (
            "gate_mean_vs_time.png",
            [
                ("all", "gate_mean"),
                ("free", "gate_free_mean"),
                ("object contact", "gate_object_contact_mean"),
                ("wall contact", "gate_wall_contact_mean"),
            ],
            "gate",
        ),
        (
            "saturation_rate_vs_time.png",
            [
                ("all", "saturation_rate"),
                ("free", "saturation_free_rate"),
                ("object contact", "saturation_object_contact_rate"),
                ("wall contact", "saturation_wall_contact_rate"),
            ],
            "fraction step_norm / eta above threshold",
        ),
        (
            "eta_trace.png",
            [("eta", "eta_px_mean")],
            "eta [px]",
        ),
        (
            "bound_violation_vs_time.png",
            [("bound violation", "position_bound_violation_mean")],
            "mean relu(|q|-1)",
        ),
    ]
    for filename, entries, ylabel in plots:
        fig, ax = plt.subplots(figsize=(8, 4))
        for label, key in entries:
            y = series(key)
            if np.isfinite(y).any():
                ax.plot(step, y, label=label)
        ax.set_xlabel("prediction step")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        if len(entries) > 1:
            ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)

    labels = []
    values = []
    for key, label in [
        ("free", "free flight"),
        ("object_contact", "object contact"),
        ("wall_contact", "wall contact"),
    ]:
        if boxplot_values.get(key):
            arr = np.concatenate(boxplot_values[key])
            if arr.size:
                labels.append(label)
                values.append(arr)
    if values:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.boxplot(values, labels=labels, showfliers=False)
        ax.set_ylabel("bounded residual step norm [px]")
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / "free_flight_vs_contact_residual_boxplot.png", dpi=160)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    run_dir = args.run_dir.resolve()
    sys.path.insert(0, str(repo_dir))
    os.chdir(str(repo_dir))

    from datasets.get_dataset import get_video_dataset
    from eval.eval_full_rollout_mse import build_model, load_checkpoint

    config = _load_config(run_dir)
    checkpoint_path = _resolve_checkpoint(run_dir, str(args.checkpoint))
    checkpoint_tag = str(args.checkpoint).replace("/", "_")
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            run_dir
            / "bounded_residual_diagnostics"
            / f"{checkpoint_tag}_h{int(args.horizon)}_c{int(args.cond_steps)}"
        )
    output_dir = output_dir.resolve()

    horizon, available, split_episodes, split_path = _validation_horizon(
        config, args.split, int(args.horizon)
    )
    cond_steps = int(args.cond_steps)
    if not 0 < cond_steps < horizon:
        raise ValueError(f"cond_steps must be in [1, horizon), got {cond_steps}, horizon={horizon}")
    num_steps = horizon - cond_steps

    device = _safe_device(args.device)
    model = build_model(config, device)
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    model.eval()
    model.requires_grad_(False)

    if not getattr(model, "uses_factorized_position_prior", False):
        raise ValueError("This diagnostic requires a factorized position prior.")
    transition_mode = getattr(model.position_dyn_module, "collision_transition_mode", None)
    if transition_mode != "bounded_residual":
        raise ValueError(
            "The loaded model does not use collision_transition_mode='bounded_residual'; "
            f"got {transition_mode!r}."
        )

    dataset = get_video_dataset(
        config["ds"],
        config["root"],
        seq_len=horizon,
        mode=args.split,
        image_size=config["image_size"],
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    if args.max_episodes is not None:
        dataset = Subset(dataset, range(min(int(args.max_episodes), len(dataset))))
    dataloader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        drop_last=False,
    )

    metadata = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": _checkpoint_epoch(checkpoint),
        "split": args.split,
        "split_path": str(split_path),
        "split_episodes": int(split_episodes),
        "evaluated_episodes": int(len(dataset)),
        "horizon": int(horizon),
        "available_horizon": int(available),
        "cond_steps": int(cond_steps),
        "num_prediction_steps": int(num_steps),
        "device": str(device),
        "contact_margin_px": float(args.contact_margin_px),
        "wall_margin_px": float(args.wall_margin_px),
        "saturation_threshold": float(args.saturation_threshold),
        "transition_mode": transition_mode,
        "eta_mode": getattr(
            model.position_dyn_module.bounded_residual_transition,
            "eta_mode",
            None,
        ),
        "eta_min_px": getattr(
            model.position_dyn_module.bounded_residual_transition,
            "eta_min_px",
            None,
        ),
        "eta_max_px": getattr(
            model.position_dyn_module.bounded_residual_transition,
            "eta_max_px",
            None,
        ),
        "eta_init_px": getattr(
            model.position_dyn_module.bounded_residual_transition,
            "eta_init_px",
            None,
        ),
    }
    print(json.dumps(metadata, indent=2))
    if args.dry_run:
        _write_json(output_dir / "metadata.json", metadata)
        print(f"[dry-run] would write to {output_dir}")
        return

    accum: Dict[int, Dict[str, MetricAccumulator]] = defaultdict(lambda: defaultdict(MetricAccumulator))
    boxplot_values: Dict[str, list[np.ndarray]] = defaultdict(list)
    arrays: Dict[str, list[np.ndarray]] = defaultdict(list)
    num_static_frames = int(config.get("num_static_frames", min(4, cond_steps)))
    image_size = int(config["image_size"])
    scale = float(image_size) / 2.0

    with torch.inference_mode():
        for batch in tqdm(dataloader, desc="bounded residual diagnostics", unit="batch"):
            video = batch[0][:, :horizon].to(device, non_blocking=True)
            batch_size = int(video.shape[0])
            cond = _prepare_conditioning(
                model,
                video,
                cond_steps=cond_steps,
                num_static_frames=min(num_static_frames, cond_steps),
            )
            q_rollout = cond["q_context"]
            radius_px = cond["radius_px"]

            batch_step_norm = []
            batch_gate = []
            batch_step_over_eta = []
            batch_contact_code = []
            batch_bound_violation = []

            for pred_step in range(num_steps):
                context = q_rollout[:, -model.position_dyn_module.block_size :]
                context_time = int(context.shape[1])
                prior = model.position_dyn_module(
                    context,
                    scale=cond["scale_static"],
                    content=cond["content_static"],
                    environment_tokens=cond["environment_tokens"],
                )
                diagnostics = prior.get("diagnostics", {})
                required = [
                    "bounded_residual_gate",
                    "bounded_residual_eta_px",
                    "bounded_residual_step_px",
                    "bounded_residual_raw_px",
                    "position_bound_violation",
                ]
                missing = [key for key in required if key not in diagnostics]
                if missing:
                    raise KeyError(
                        "Missing bounded-residual diagnostics: "
                        f"{missing}. Available keys: {sorted(diagnostics.keys())}"
                    )

                q_current = context[:, -1]
                pos_current_px = q_current * scale
                masks = _compute_contact_masks(
                    pos_current_px,
                    radius_px,
                    image_size=image_size,
                    contact_margin_px=float(args.contact_margin_px),
                    wall_margin_px=float(args.wall_margin_px),
                )

                gate = _last_time(diagnostics["bounded_residual_gate"], context_time)
                eta = _last_time(diagnostics["bounded_residual_eta_px"], context_time)
                step_px = _last_time(diagnostics["bounded_residual_step_px"], context_time)
                raw_px = _last_time(diagnostics["bounded_residual_raw_px"], context_time)
                bound_violation = _last_time(diagnostics["position_bound_violation"], context_time)
                interaction_gate = diagnostics.get("interaction_gate")
                if interaction_gate is not None:
                    interaction_gate = _last_time(interaction_gate, context_time)

                gate_np = _as_numpy(gate).squeeze(-1)
                step_norm = np.linalg.norm(_as_numpy(step_px), axis=-1)
                raw_norm = np.linalg.norm(_as_numpy(raw_px), axis=-1)
                if eta.ndim == 0:
                    eta_np = np.full_like(step_norm, float(eta.detach().cpu()))
                else:
                    eta_np = _as_numpy(eta)
                    while eta_np.ndim < step_norm.ndim:
                        eta_np = np.expand_dims(eta_np, axis=0)
                    eta_np = np.broadcast_to(eta_np, step_norm.shape)
                step_over_eta = step_norm / np.maximum(eta_np, 1e-8)
                saturation = step_over_eta >= float(args.saturation_threshold)
                bound_violation_norm = np.linalg.norm(_as_numpy(bound_violation), axis=-1)

                object_contact = masks["object_contact"]
                wall_contact = masks["wall_contact"]
                free = masks["free"]
                any_contact = masks["any_contact"]

                _update(accum, pred_step, "step_norm_px_mean", step_norm)
                _update(accum, pred_step, "raw_residual_norm_px_mean", raw_norm)
                _update(accum, pred_step, "gate_mean", gate_np)
                _update(accum, pred_step, "eta_px_mean", eta_np)
                _update(accum, pred_step, "step_over_eta_mean", step_over_eta)
                _update(accum, pred_step, "saturation_rate", saturation.astype(np.float32))
                _update(accum, pred_step, "position_bound_violation_mean", bound_violation_norm)
                _update(accum, pred_step, "object_contact_rate", object_contact.astype(np.float32))
                _update(accum, pred_step, "wall_contact_rate", wall_contact.astype(np.float32))
                _update(accum, pred_step, "free_flight_rate", free.astype(np.float32))

                for label, mask in [
                    ("free", free),
                    ("object_contact", object_contact),
                    ("wall_contact", wall_contact),
                    ("any_contact", any_contact),
                ]:
                    _update(accum, pred_step, f"step_norm_px_{label}_mean", step_norm, mask)
                    _update(accum, pred_step, f"step_over_eta_{label}_mean", step_over_eta, mask)
                    _update(accum, pred_step, f"gate_{label}_mean", gate_np, mask)
                    _update(accum, pred_step, f"saturation_{label}_rate", saturation.astype(np.float32), mask)
                    _sample_for_boxplot(
                        boxplot_values,
                        label,
                        step_norm,
                        mask,
                        max_points=int(args.max_boxplot_points),
                    )

                if interaction_gate is not None:
                    pair_gate = _as_numpy(interaction_gate).squeeze(-1)
                    pair_contact = masks["pair_contact"]
                    pair_free = ~pair_contact
                    eye = np.eye(pair_contact.shape[-1], dtype=bool)[None]
                    pair_free = pair_free & (~eye)
                    _update(accum, pred_step, "pair_interaction_gate_contact_mean", pair_gate, pair_contact)
                    _update(accum, pred_step, "pair_interaction_gate_noncontact_mean", pair_gate, pair_free)

                if args.save_arrays:
                    code = np.zeros_like(step_norm, dtype=np.int8)
                    code[free] = 0
                    code[object_contact] = 1
                    code[wall_contact] = 2
                    code[object_contact & wall_contact] = 3
                    batch_step_norm.append(step_norm.astype(np.float32))
                    batch_gate.append(gate_np.astype(np.float32))
                    batch_step_over_eta.append(step_over_eta.astype(np.float32))
                    batch_contact_code.append(code)
                    batch_bound_violation.append(bound_violation_norm.astype(np.float32))

                q_next = prior["mu"][:, -1:]
                q_rollout = torch.cat([q_rollout, q_next], dim=1)

            if args.save_arrays:
                arrays["step_norm_px"].append(np.stack(batch_step_norm, axis=1))
                arrays["gate"].append(np.stack(batch_gate, axis=1))
                arrays["step_over_eta"].append(np.stack(batch_step_over_eta, axis=1))
                arrays["contact_code"].append(np.stack(batch_contact_code, axis=1))
                arrays["position_bound_violation"].append(np.stack(batch_bound_violation, axis=1))

            del video, cond, q_rollout
            if device.type == "cuda":
                torch.cuda.empty_cache()

    rows = []
    for step_idx in range(num_steps):
        row: Dict[str, Any] = {"prediction_step": int(step_idx), "timestep": int(cond_steps + step_idx)}
        for key, metric in sorted(accum[step_idx].items()):
            row[key] = metric.mean
            row[f"{key}_count"] = int(metric.count)
        rows.append(row)

    def _overall(metric_name: str, start: int = 0, end: Optional[int] = None) -> float:
        end = num_steps if end is None else min(int(end), num_steps)
        total = MetricAccumulator()
        for idx in range(max(0, int(start)), end):
            metric = accum[idx].get(metric_name)
            if metric is None or metric.count == 0:
                continue
            total.sum += metric.sum
            total.count += metric.count
        return total.mean

    windows = {
        "all": (0, num_steps),
        "early": (0, max(1, num_steps // 3)),
        "mid": (max(1, num_steps // 3), max(2, 2 * num_steps // 3)),
        "late": (max(2, 2 * num_steps // 3), num_steps),
    }
    summary: Dict[str, Any] = {"metadata": metadata, "windows": {}}
    summary_metrics = [
        "step_norm_px_mean",
        "raw_residual_norm_px_mean",
        "gate_mean",
        "eta_px_mean",
        "step_over_eta_mean",
        "step_over_eta_free_mean",
        "step_over_eta_object_contact_mean",
        "step_over_eta_wall_contact_mean",
        "step_over_eta_any_contact_mean",
        "saturation_rate",
        "position_bound_violation_mean",
        "object_contact_rate",
        "wall_contact_rate",
        "free_flight_rate",
        "step_norm_px_free_mean",
        "step_norm_px_object_contact_mean",
        "step_norm_px_wall_contact_mean",
        "step_norm_px_any_contact_mean",
        "gate_free_mean",
        "gate_object_contact_mean",
        "gate_wall_contact_mean",
        "gate_any_contact_mean",
        "saturation_free_rate",
        "saturation_object_contact_rate",
        "saturation_wall_contact_rate",
        "saturation_any_contact_rate",
        "pair_interaction_gate_contact_mean",
        "pair_interaction_gate_noncontact_mean",
    ]
    for name, (start, end) in windows.items():
        summary["windows"][name] = {
            metric: _overall(metric, start=start, end=end)
            for metric in summary_metrics
        }

    all_window = summary["windows"]["all"]
    free_step = all_window["step_norm_px_free_mean"]
    contact_step = all_window["step_norm_px_any_contact_mean"] if "step_norm_px_any_contact_mean" in all_window else float("nan")
    free_step_over_eta = all_window["step_over_eta_free_mean"]
    summary["interpretation_hints"] = {
        "residual_branch_unused": bool(np.isfinite(all_window["gate_mean"]) and all_window["gate_mean"] < 0.05),
        "residual_often_saturated": bool(
            np.isfinite(all_window["saturation_rate"]) and all_window["saturation_rate"] > 0.2
        ),
        "free_flight_residual_large": bool(
            (
                np.isfinite(free_step_over_eta)
                and free_step_over_eta > 0.05
            )
            or (
                np.isfinite(free_step)
                and free_step > 0.25
            )
        ),
        "eta_cap_may_be_small": bool(
            np.isfinite(all_window["saturation_object_contact_rate"])
            and all_window["saturation_object_contact_rate"] > 0.2
        ),
        "residual_contact_selective": bool(
            np.isfinite(contact_step)
            and np.isfinite(free_step)
            and contact_step > 1.25 * free_step
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "metadata.json", metadata)
    _write_json(output_dir / "bounded_residual_diagnostics_summary.json", summary)
    _write_csv(output_dir / "bounded_residual_diagnostics_per_timestep.csv", rows)
    if args.save_arrays:
        np.savez_compressed(
            output_dir / "bounded_residual_diagnostic_arrays.npz",
            **{key: np.concatenate(value, axis=0) for key, value in arrays.items()},
        )
    _plot_outputs(output_dir, rows, boxplot_values)
    print(f"Wrote bounded-residual diagnostics to: {output_dir}")
    print(json.dumps(summary["windows"]["all"], indent=2, allow_nan=True))
    print("interpretation_hints:", json.dumps(summary["interpretation_hints"], indent=2))


if __name__ == "__main__":
    main()
