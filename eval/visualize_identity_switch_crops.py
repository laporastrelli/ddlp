#!/usr/bin/env python3
"""Visualize DDLP identity-switch events with local posterior crops.

The trajectory metrics evaluator records the video ids and transition
timesteps where the per-frame set assignment changes. This script reruns the
model on those switched videos, reconstructs the local crops used by the
posterior offset encoder, and writes per-event panels plus JSON sidecars.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import eval_bounding_boxes as ebb  # noqa: E402
from utils.scale_utils import normalize_scale_for_spatial_transform  # noqa: E402
from eval_autoencoder_trajectory_metrics import (  # noqa: E402
    _json_safe,
    _latent_yx_to_pixel_yx,
    _load_model,
    _sanitize_tag,
)
from utils.util_func import spatial_transform  # noqa: E402


RUN_LABELS = {
    "proposal_variance_nms_rgb_residual": "RGB-bg residual",
    "proposal_variance_nms_mixed_mask": "alpha * RGB-bg residual",
    "proposal_variance_nms": "alpha",
}


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


def _split_filename(mode: str) -> str:
    return "val.hdf5" if mode == "valid" else f"{mode}.hdf5"


def _load_metrics(metrics_json: Path) -> dict[str, Any]:
    if not metrics_json.exists():
        raise FileNotFoundError(f"Metrics JSON not found: {metrics_json}")
    with metrics_json.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _checkpoint_from_metrics(metrics: dict[str, Any], checkpoint: str | None, checkpoint_name: str | None) -> tuple[Path, str | None]:
    checkpoint_dir = Path(checkpoint or metrics.get("checkpoint_dir", ""))
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    if checkpoint_name is not None:
        return checkpoint_dir, checkpoint_name
    checkpoint_path = metrics.get("checkpoint_path")
    if checkpoint_path:
        return checkpoint_dir, Path(checkpoint_path).name
    return checkpoint_dir, None


def _mode_from_args(metrics: dict[str, Any], mode: str | None) -> str:
    return mode or str(metrics.get("mode", "valid"))


def _switched_trajectories(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    switches = (
        metrics.get("selection_metrics", {})
        .get("identity_switches", {})
        .get("switched_trajectories", [])
    )
    if not isinstance(switches, list):
        raise ValueError("metrics JSON has malformed selection_metrics.identity_switches.switched_trajectories")
    return switches


def _run_label(checkpoint_dir: Path) -> str:
    name = checkpoint_dir.name
    for key, label in RUN_LABELS.items():
        if key in name:
            return label
    return name


def _load_video_and_positions(
    dataset_root: Path,
    mode: str,
    trajectory_id: int,
    end_frame: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    h5_path = dataset_root / _split_filename(mode)
    if not h5_path.exists():
        raise FileNotFoundError(f"Dataset split not found: {h5_path}")
    with h5py.File(h5_path, "r") as handle:
        if end_frame is None:
            imgs = np.asarray(handle["imgs"][trajectory_id], dtype=np.float32) / 255.0
            positions = np.asarray(handle["positions"][trajectory_id], dtype=np.float64)
        else:
            imgs = np.asarray(handle["imgs"][trajectory_id, :end_frame], dtype=np.float32) / 255.0
            positions = np.asarray(handle["positions"][trajectory_id, :end_frame], dtype=np.float64)
    return imgs, positions


def _video_tensor(imgs: np.ndarray, device: torch.device) -> torch.Tensor:
    if imgs.ndim != 4 or imgs.shape[-1] != 3:
        raise ValueError(f"Expected imgs [T,H,W,3], got {imgs.shape}")
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).unsqueeze(0).contiguous()
    return x.to(device=device, dtype=torch.float32)


def _tensor_to_image(t: torch.Tensor | np.ndarray, channels: int | None = 3) -> np.ndarray:
    if torch.is_tensor(t):
        arr = t.detach().cpu().float().numpy()
    else:
        arr = np.asarray(t, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] in {1, 3, 4}:
        if channels is not None:
            arr = arr[:channels]
        if arr.shape[0] == 1:
            arr = np.repeat(arr, 3, axis=0)
        arr = np.moveaxis(arr, 0, -1)
    arr = np.asarray(arr, dtype=np.float32)
    return np.clip(arr, 0.0, 1.0)


def _scale_for_offset_crop(out: dict[str, torch.Tensor], frame_idx: int) -> torch.Tensor:
    """Return the unnormalized scale passed to ParticleAttributeEncoder.

    For tracking frames t>0, the offset encoder searches around z[t-1] using
    the previous frame's raw scale. At t=0 the second refinement pass has a
    current-frame scale input; using z_scale[0] is the closest diagnostic
    proxy for the rendered first-frame refinement crop.
    """

    if frame_idx <= 0:
        return out["z_scale"][:, 0]
    return out["z_scale"][:, frame_idx - 1]


def _crop_at_latent_positions(
    x_frame: torch.Tensor,
    kp_yx: torch.Tensor,
    z_scale_raw: torch.Tensor,
    patch_size: int,
    scale_min=None,
    scale_max=None,
) -> torch.Tensor:
    """Crop an image around latent [y,x] positions with DDLP's STN convention."""

    if x_frame.ndim != 4 or x_frame.shape[0] != 1:
        raise ValueError(f"Expected one frame tensor [1,C,H,W], got {tuple(x_frame.shape)}")
    _, c, _, _ = x_frame.shape
    n_kp = kp_yx.shape[1]
    x_repeated = x_frame.unsqueeze(1).repeat(1, n_kp, 1, 1, 1).view(-1, c, x_frame.shape[-2], x_frame.shape[-1])
    z_pos = kp_yx.reshape(-1, kp_yx.shape[-1])
    z_scale = normalize_scale_for_spatial_transform(
        z_scale_raw, scale_min=scale_min, scale_max=scale_max
    ).reshape(-1, z_scale_raw.shape[-1])
    out_dims = (n_kp, c, patch_size, patch_size)
    return spatial_transform(x_repeated, z_pos, z_scale, out_dims, inverse=False)


def _encode_tracking_model(model: torch.nn.Module, x: torch.Tensor, config: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Run one tracking encoder/reconstruction forward without the dynamics head."""

    raw_output = model(
        x,
        x_prior=x,
        deterministic=True,
        forward_dyn=False,
        train_enc_prior=bool(config.get("train_enc_prior", True)),
        num_static_frames=int(config.get("num_static_frames", 4)),
        use_tracking_encoder=True,
        run_dynamics=False,
    )
    return ebb._reshape_sequence_model_output(raw_output, model, x)


def _encode_tracking_model_chunked(
    model: torch.nn.Module,
    x: torch.Tensor,
    config: dict[str, Any],
    label: str,
) -> dict[str, torch.Tensor]:
    """Run the evaluator-style chunked tracking encoder without dynamics.

    This mirrors eval_bounding_boxes._encode_sequence_model's continuation
    semantics, but disables the dynamics head because identity-switch
    diagnostics only need autoencoder latents and reconstructions.
    """

    timestep_horizon = int(config["timestep_horizon"])
    if x.shape[1] <= timestep_horizon:
        return _encode_tracking_model(model, x, config)

    print(f"Autoregressive encoding ({label}): {x.shape[1]} frames in chunks of {timestep_horizon}")
    all_outputs = []
    continuation_state = None
    num_static_frames = int(config.get("num_static_frames", 4))
    train_enc_prior = bool(config.get("train_enc_prior", True))

    for chunk_start in range(0, x.shape[1], timestep_horizon):
        chunk_end = min(chunk_start + timestep_horizon, x.shape[1])
        x_chunk = x[:, chunk_start:chunk_end].contiguous()
        assert x_chunk.shape[1] == timestep_horizon, (
            f"Chunk length {x_chunk.shape[1]} does not match timestep_horizon={timestep_horizon}. "
            "The diagnostic pads/rounds required prefixes to the horizon; this should not happen."
        )
        if chunk_start == 0:
            x_prior_chunk = x_chunk
        else:
            x_prior_chunk = torch.cat(
                [x[:, chunk_start - 1:chunk_start], x_chunk[:, :-1]],
                dim=1,
            ).contiguous()
        raw_output = model(
            x_chunk,
            x_prior=x_prior_chunk,
            deterministic=True,
            forward_dyn=False,
            train_enc_prior=train_enc_prior,
            num_static_frames=num_static_frames,
            continuation_state=continuation_state,
            use_tracking_encoder=True,
            run_dynamics=False,
        )
        all_outputs.append(ebb._reshape_sequence_model_output(raw_output, model, x_chunk))
        continuation_state = raw_output.get("continuation_state", None)

    merged = {}
    keys = all_outputs[0].keys()
    for key in keys:
        if key == "kp_p":
            continue
        merged[key] = torch.cat([out[key] for out in all_outputs], dim=1)
    merged["kp_p"] = merged["z_base"] + merged["mu_offset"]
    return merged


def _gt_distance_px(positions_xy: np.ndarray, frame_idx: int) -> float:
    p = np.asarray(positions_xy[frame_idx], dtype=np.float64)
    if p.shape[0] < 2:
        return float("nan")
    return float(np.linalg.norm(p[0] - p[1]))


def _encoded_distance_px(pred_yx_px: np.ndarray, frame_idx: int) -> float:
    p = np.asarray(pred_yx_px[frame_idx], dtype=np.float64)
    if p.shape[0] < 2:
        return float("nan")
    return float(np.linalg.norm(p[0] - p[1]))


def _event_metadata(
    *,
    checkpoint_dir: Path,
    mode: str,
    trajectory_id: int,
    event: dict[str, Any],
    positions_xy: np.ndarray,
    pred_yx_px: np.ndarray,
    pre_offset_yx_px: np.ndarray,
    window: int,
) -> dict[str, Any]:
    from_t = int(event["from_timestep"])
    to_t = int(event["to_timestep"])
    gt_from = _gt_distance_px(positions_xy, from_t)
    gt_to = _gt_distance_px(positions_xy, to_t)
    return {
        "run_name": checkpoint_dir.name,
        "run_label": _run_label(checkpoint_dir),
        "mode": mode,
        "trajectory_id": int(trajectory_id),
        "switch_transition": {"from_timestep": from_t, "to_timestep": to_t},
        "visualization_window": {
            "start_timestep": int(max(0, from_t - window)),
            "end_timestep_inclusive": int(min(positions_xy.shape[0] - 1, to_t + window)),
        },
        "changed_gt_slots": [int(v) for v in event.get("changed_gt_slots", [])],
        "previous_pred_for_gt": [int(v) for v in event.get("previous_pred_for_gt", [])],
        "current_pred_for_gt": [int(v) for v in event.get("current_pred_for_gt", [])],
        "gt_inter_object_distance_px": {
            "from_timestep": gt_from,
            "to_timestep": gt_to,
            "transition_average": float(np.nanmean([gt_from, gt_to])),
        },
        "encoded_keypoint_distance_px": {
            "pre_switch_from_timestep": _encoded_distance_px(pred_yx_px, from_t),
            "post_transition_to_timestep": _encoded_distance_px(pred_yx_px, to_t),
        },
        "pre_offset_crop_center_distance_px": {
            "from_timestep": _encoded_distance_px(pre_offset_yx_px, from_t),
            "to_timestep": _encoded_distance_px(pre_offset_yx_px, to_t),
        },
    }


def _plot_full_frame(
    ax,
    image_hwc: np.ndarray,
    gt_xy: np.ndarray,
    pred_yx_px: np.ndarray,
    pre_offset_yx_px: np.ndarray,
    title: str,
) -> None:
    ax.imshow(image_hwc)
    ax.scatter(gt_xy[:, 0], gt_xy[:, 1], c=["lime", "cyan"], marker="o", s=48, linewidths=1.2, edgecolors="black", label="GT")
    ax.scatter(pred_yx_px[:, 1], pred_yx_px[:, 0], c=["red", "orange"], marker="x", s=62, linewidths=2.0, label="encoded")
    ax.scatter(pre_offset_yx_px[:, 1], pre_offset_yx_px[:, 0], c=["magenta", "yellow"], marker="+", s=76, linewidths=1.8, label="pre-offset")
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def _plot_event_panel(
    *,
    output_path: Path,
    imgs: np.ndarray,
    positions_xy: np.ndarray,
    pred_yx_px: np.ndarray,
    pre_offset_yx_px: np.ndarray,
    pre_offset_crops: dict[int, torch.Tensor],
    encoded_crops: dict[int, torch.Tensor],
    dec_objects: torch.Tensor,
    event_meta: dict[str, Any],
) -> None:
    from_t = int(event_meta["switch_transition"]["from_timestep"])
    to_t = int(event_meta["switch_transition"]["to_timestep"])
    n_kp = int(pred_yx_px.shape[1])
    slot_count = min(n_kp, 2)

    fig, axes = plt.subplots(5, 4, figsize=(12.0, 14.5))
    for ax in axes.ravel():
        ax.set_axis_off()

    _plot_full_frame(
        axes[0, 0],
        imgs[from_t],
        positions_xy[from_t],
        pred_yx_px[from_t],
        pre_offset_yx_px[from_t],
        f"frame {from_t}: before switch",
    )
    _plot_full_frame(
        axes[0, 1],
        imgs[to_t],
        positions_xy[to_t],
        pred_yx_px[to_t],
        pre_offset_yx_px[to_t],
        f"frame {to_t}: after switch",
    )
    axes[0, 2].axis("off")
    axes[0, 2].text(
        0.0,
        0.95,
        "\n".join(
            [
                event_meta["run_label"],
                f"traj {event_meta['trajectory_id']} | {from_t}->{to_t}",
                f"GT dist {event_meta['gt_inter_object_distance_px']['from_timestep']:.2f}"
                f" -> {event_meta['gt_inter_object_distance_px']['to_timestep']:.2f} px",
                f"encoded dist {event_meta['encoded_keypoint_distance_px']['pre_switch_from_timestep']:.2f}"
                f" -> {event_meta['encoded_keypoint_distance_px']['post_transition_to_timestep']:.2f} px",
                f"assignment {event_meta['previous_pred_for_gt']} -> {event_meta['current_pred_for_gt']}",
                f"changed GT slots {event_meta['changed_gt_slots']}",
            ]
        ),
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
    )
    axes[0, 3].axis("off")

    frames = [from_t, to_t]
    row = 1
    for frame_idx in frames:
        for slot in range(slot_count):
            axes[row, slot].imshow(_tensor_to_image(pre_offset_crops[frame_idx][slot]))
            axes[row, slot].set_title(f"offset crop s{slot}, t={frame_idx}", fontsize=8)
            axes[row + 1, slot].imshow(_tensor_to_image(encoded_crops[frame_idx][slot]))
            axes[row + 1, slot].set_title(f"encoded crop s{slot}, t={frame_idx}", fontsize=8)
            dec_rgba = dec_objects[0, frame_idx, slot]
            axes[row, slot + 2].imshow(_tensor_to_image(dec_rgba[1:4]))
            axes[row, slot + 2].set_title(f"decoded RGB s{slot}, t={frame_idx}", fontsize=8)
            axes[row + 1, slot + 2].imshow(_tensor_to_image(dec_rgba[0:1]))
            axes[row + 1, slot + 2].set_title(f"decoded alpha s{slot}, t={frame_idx}", fontsize=8)
        row += 2

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _aggregate(values: list[float]) -> dict[str, float | None]:
    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if finite.size == 0:
        return {"mean": None, "median": None, "std": None, "count": 0}
    return {
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "std": float(finite.std()),
        "count": int(finite.size),
    }


def _required_end_for_trajectory(
    traj: dict[str, Any],
    *,
    window: int,
    timestep_horizon: int,
) -> int:
    max_to_t = max(int(event["to_timestep"]) for event in traj.get("events", []))
    required_end = max_to_t + 1 + max(int(window), 0)
    if required_end > timestep_horizon:
        required_end = int(np.ceil(required_end / timestep_horizon) * timestep_horizon)
    return required_end


def _write_summary(
    *,
    metrics_json: Path,
    checkpoint_dir: Path,
    checkpoint_path: str,
    mode: str,
    dataset_root: Path,
    switched: list[dict[str, Any]],
    output_dir: Path,
    summary_events: list[dict[str, Any]],
) -> dict[str, Any]:
    gt_switch = [
        float(ev["gt_inter_object_distance_px"]["transition_average"])
        for ev in summary_events
    ]
    encoded_pre_switch = [
        float(ev["encoded_keypoint_distance_px"]["pre_switch_from_timestep"])
        for ev in summary_events
    ]
    pre_offset_switch = [
        float(ev["pre_offset_crop_center_distance_px"]["from_timestep"])
        for ev in summary_events
    ]

    summary = {
        "metrics_json": str(metrics_json),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_path": str(checkpoint_path),
        "mode": mode,
        "dataset_root": str(dataset_root),
        "num_switch_events": int(len(summary_events)),
        "num_switched_trajectories": int(len(switched)),
        "distance_convention": {
            "gt_switch_distance_px": "Average true inter-object distance over from_timestep and to_timestep.",
            "encoded_pre_switch_distance_px": (
                "Distance between final encoded posterior keypoints at from_timestep, before the assignment flips."
            ),
            "pre_offset_crop_center_distance_px": (
                "Distance between z_base crop centers at from_timestep; for tracking frames this is the previous posterior state."
            ),
        },
        "aggregates": {
            "gt_switch_distance_px": _aggregate(gt_switch),
            "encoded_pre_switch_distance_px": _aggregate(encoded_pre_switch),
            "pre_offset_crop_center_pre_switch_distance_px": _aggregate(pre_offset_switch),
        },
        "events": summary_events,
    }
    summary_tag = _sanitize_tag(f"{checkpoint_dir.name}_{mode}_identity_switch_crop_diagnostics")
    summary_path = output_dir / f"{summary_tag}.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(summary), handle, indent=2, sort_keys=True)
    print(f"Wrote identity-switch crop diagnostics: {summary_path}")
    return summary


def _process_summary_only(
    *,
    args: argparse.Namespace,
    metrics_json: Path,
    checkpoint_dir: Path,
    checkpoint_path: str,
    mode: str,
    dataset_root: Path,
    switched: list[dict[str, Any]],
    output_dir: Path,
    config: dict[str, Any],
    model: torch.nn.Module,
    kp_range,
    image_size: int,
    timestep_horizon: int,
    device: torch.device,
) -> dict[str, Any]:
    event_dir = output_dir / "events"
    event_dir.mkdir(parents=True, exist_ok=True)
    h5_path = dataset_root / _split_filename(mode)
    if not h5_path.exists():
        raise FileNotFoundError(f"Dataset split not found: {h5_path}")

    summary_events: list[dict[str, Any]] = []
    batch_size = max(int(args.batch_size), 1)

    for batch_start in range(0, len(switched), batch_size):
        batch_trajs = switched[batch_start:batch_start + batch_size]
        required_end = max(
            _required_end_for_trajectory(
                traj,
                window=int(args.window),
                timestep_horizon=timestep_horizon,
            )
            for traj in batch_trajs
        )
        trajectory_ids = [int(traj["trajectory_id"]) for traj in batch_trajs]
        with h5py.File(h5_path, "r") as handle:
            imgs = np.asarray(handle["imgs"][trajectory_ids, :required_end], dtype=np.float32) / 255.0
            positions = np.asarray(handle["positions"][trajectory_ids, :required_end], dtype=np.float64)

        x = torch.from_numpy(imgs).permute(0, 1, 4, 2, 3).contiguous().to(device=device, dtype=torch.float32)
        with torch.no_grad():
            if args.single_forward:
                out = _encode_tracking_model(model, x, config)
            else:
                out = _encode_tracking_model_chunked(model, x, config, label=f"switch_batch_{batch_start}")
            z_nominal = out["z_base"] + out["mu_offset"]
            pred_yx_px = _latent_yx_to_pixel_yx(
                z_nominal.detach().cpu().numpy(),
                image_height=image_size,
                image_width=image_size,
                kp_range=kp_range,
            )
            pre_offset_yx_px = _latent_yx_to_pixel_yx(
                out["z_base"].detach().cpu().numpy(),
                image_height=image_size,
                image_width=image_size,
                kp_range=kp_range,
            )

        for local_idx, traj in enumerate(batch_trajs):
            trajectory_id = int(traj["trajectory_id"])
            for event in traj.get("events", []):
                meta = _event_metadata(
                    checkpoint_dir=checkpoint_dir,
                    mode=mode,
                    trajectory_id=trajectory_id,
                    event=event,
                    positions_xy=positions[local_idx],
                    pred_yx_px=pred_yx_px[local_idx],
                    pre_offset_yx_px=pre_offset_yx_px[local_idx],
                    window=int(args.window),
                )
                tag = f"traj{trajectory_id:04d}_t{meta['switch_transition']['from_timestep']:04d}_to{meta['switch_transition']['to_timestep']:04d}"
                sidecar_path = event_dir / f"{tag}.json"
                with sidecar_path.open("w", encoding="utf-8") as handle:
                    json.dump(_json_safe(meta), handle, indent=2, sort_keys=True)
                meta["sidecar_path"] = str(sidecar_path)
                summary_events.append(meta)

    return _write_summary(
        metrics_json=metrics_json,
        checkpoint_dir=checkpoint_dir,
        checkpoint_path=checkpoint_path,
        mode=mode,
        dataset_root=dataset_root,
        switched=switched,
        output_dir=output_dir,
        summary_events=summary_events,
    )


def _process_switches(args: argparse.Namespace) -> dict[str, Any]:
    metrics_json = Path(args.metrics_json)
    metrics = _load_metrics(metrics_json)
    mode = _mode_from_args(metrics, args.mode)
    checkpoint_dir, checkpoint_name = _checkpoint_from_metrics(metrics, args.checkpoint, args.checkpoint_name)
    dataset_root = Path(args.dataset_root or metrics.get("dataset_root", ""))
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    output_dir = Path(args.output_dir) if args.output_dir else metrics_json.parent / "identity_switch_crop_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    event_dir = output_dir / "events"
    event_dir.mkdir(parents=True, exist_ok=True)

    switched = _switched_trajectories(metrics)
    if args.max_events is not None:
        remaining = int(args.max_events)
        truncated = []
        for traj in switched:
            events = list(traj.get("events", []))
            if remaining <= 0:
                break
            events = events[:remaining]
            remaining -= len(events)
            if events:
                truncated.append({**traj, "events": events})
        switched = truncated

    device = torch.device(args.device)
    config, model, checkpoint_path = _load_model(checkpoint_dir, checkpoint_name, device)
    kp_range = getattr(model, "kp_range", config.get("kp_range", (-1, 1)))
    image_size = int(config["image_size"])
    patch_size = int(config["patch_size"])
    timestep_horizon = int(config["timestep_horizon"])

    if not args.save_panels:
        return _process_summary_only(
            args=args,
            metrics_json=metrics_json,
            checkpoint_dir=checkpoint_dir,
            checkpoint_path=checkpoint_path,
            mode=mode,
            dataset_root=dataset_root,
            switched=switched,
            output_dir=output_dir,
            config=config,
            model=model,
            kp_range=kp_range,
            image_size=image_size,
            timestep_horizon=timestep_horizon,
            device=device,
        )

    summary_events: list[dict[str, Any]] = []

    with torch.no_grad():
        for traj in switched:
            trajectory_id = int(traj["trajectory_id"])
            required_end = _required_end_for_trajectory(
                traj,
                window=int(args.window),
                timestep_horizon=timestep_horizon,
            )
            imgs, positions_xy = _load_video_and_positions(
                dataset_root,
                mode,
                trajectory_id,
                end_frame=required_end,
            )
            x = _video_tensor(imgs, device=device)
            if args.single_forward:
                out = _encode_tracking_model(model, x, config)
            else:
                out = _encode_tracking_model_chunked(model, x, config, label=f"switch_traj_{trajectory_id}")
            scale_min = getattr(model.fg_module, "scale_min", None)
            scale_max = getattr(model.fg_module, "scale_max", None)

            z_nominal = out["z_base"] + out["mu_offset"]
            pred_yx_px = _latent_yx_to_pixel_yx(
                z_nominal[0].detach().cpu().numpy(),
                image_height=image_size,
                image_width=image_size,
                kp_range=kp_range,
            )
            pre_offset_yx_px = _latent_yx_to_pixel_yx(
                out["z_base"][0].detach().cpu().numpy(),
                image_height=image_size,
                image_width=image_size,
                kp_range=kp_range,
            )

            event_frames = sorted(
                {
                    int(event["from_timestep"])
                    for event in traj.get("events", [])
                }
                | {
                    int(event["to_timestep"])
                    for event in traj.get("events", [])
                }
            )
            pre_offset_crops = {}
            encoded_crops = {}
            for frame_idx in event_frames:
                frame = x[:, frame_idx]
                crop_scale_raw = _scale_for_offset_crop(out, frame_idx)
                pre_offset_crops[frame_idx] = _crop_at_latent_positions(
                    frame,
                    out["z_base"][:, frame_idx],
                    crop_scale_raw,
                    patch_size=patch_size,
                    scale_min=scale_min,
                    scale_max=scale_max,
                )
                encoded_crops[frame_idx] = _crop_at_latent_positions(
                    frame,
                    z_nominal[:, frame_idx],
                    out["z_scale"][:, frame_idx],
                    patch_size=patch_size,
                    scale_min=scale_min,
                    scale_max=scale_max,
                )

            for event in traj.get("events", []):
                meta = _event_metadata(
                    checkpoint_dir=checkpoint_dir,
                    mode=mode,
                    trajectory_id=trajectory_id,
                    event=event,
                    positions_xy=positions_xy,
                    pred_yx_px=pred_yx_px,
                    pre_offset_yx_px=pre_offset_yx_px,
                    window=int(args.window),
                )
                tag = f"traj{trajectory_id:04d}_t{meta['switch_transition']['from_timestep']:04d}_to{meta['switch_transition']['to_timestep']:04d}"
                sidecar_path = event_dir / f"{tag}.json"
                with sidecar_path.open("w", encoding="utf-8") as handle:
                    json.dump(_json_safe(meta), handle, indent=2, sort_keys=True)

                if args.save_panels:
                    panel_path = event_dir / f"{tag}.png"
                    _plot_event_panel(
                        output_path=panel_path,
                        imgs=imgs,
                        positions_xy=positions_xy,
                        pred_yx_px=pred_yx_px,
                        pre_offset_yx_px=pre_offset_yx_px,
                        pre_offset_crops=pre_offset_crops,
                        encoded_crops=encoded_crops,
                        dec_objects=out["dec_objects_original"].detach().cpu(),
                        event_meta=meta,
                    )
                    meta["panel_path"] = str(panel_path)
                meta["sidecar_path"] = str(sidecar_path)
                summary_events.append(meta)

    return _write_summary(
        metrics_json=metrics_json,
        checkpoint_dir=checkpoint_dir,
        checkpoint_path=checkpoint_path,
        mode=mode,
        dataset_root=dataset_root,
        switched=switched,
        output_dir=output_dir,
        summary_events=summary_events,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics_json", required=True, help="Trajectory metrics JSON with identity switch events.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint output directory. Defaults to metrics JSON checkpoint_dir.")
    parser.add_argument("--checkpoint_name", default=None, help="Checkpoint filename/name. Defaults to metrics JSON checkpoint_path basename.")
    parser.add_argument("--dataset_root", default=None, help="Dataset root. Defaults to metrics JSON dataset_root.")
    parser.add_argument("--mode", default=None, choices=["train", "valid", "val", "test"], help="Dataset split. Defaults to metrics JSON mode.")
    parser.add_argument("--device", default="cuda:0", help="Torch device.")
    parser.add_argument("--output_dir", default=None, help="Output directory. Defaults next to metrics JSON.")
    parser.add_argument("--save_panels", type=_parse_bool, default=True, help="Whether to save PNG panels.")
    parser.add_argument("--max_events", type=int, default=None, help="Optional cap on number of switch events.")
    parser.add_argument("--window", type=int, default=5, help="Temporal context window recorded in each event sidecar.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for summary-only switch processing.")
    parser.add_argument(
        "--single_forward",
        type=_parse_bool,
        default=False,
        help=(
            "Encode the required prefix in one forward pass instead of evaluator-style chunks. "
            "This is faster but can differ from saved trajectory metrics at chunk boundaries."
        ),
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.mode == "val":
        args.mode = "valid"
    _process_switches(args)


if __name__ == "__main__":
    main()
