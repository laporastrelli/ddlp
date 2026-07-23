#!/usr/bin/env python3
"""Render full-horizon paired diagnostic dashboards for selected A/B/G episodes."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


DEFAULT_REPO_DIR = Path("/data2/users/lr4617/ddlp_minimal_equivariant")
DEFAULT_RUN_ROOT = DEFAULT_REPO_DIR / "outputs/matrix_a_g/balls"
DEFAULT_EVAL_DIR = DEFAULT_RUN_ROOT / "rollout_eval_long_horizon_960"
DEFAULT_SAMPLES_DIR = DEFAULT_EVAL_DIR / "diagnostic_samples_k12"
DEFAULT_CELLS = ["A", "B", "G_v4_warmstart"]
CELL_LABELS = {"A": "A", "B": "B", "G_v4_warmstart": "G"}
CELL_COLORS = {
    "A": (213, 67, 67),
    "B": (55, 112, 207),
    "G_v4_warmstart": (47, 150, 91),
}
OBJECT_COLORS = [
    (226, 81, 72),
    (61, 138, 216),
    (70, 160, 82),
    (180, 103, 210),
    (231, 158, 52),
    (74, 174, 173),
]
METRIC_LABELS = {
    "composite_degradation": "composite degradation",
    "physics_overlap_rate": "overlap rate",
    "physics_free_flight_kinetic_step_drift": "kinetic drift",
    "frame_missing_component_rate": "missing rate",
    "frame_extra_component_rate": "extra component rate",
    "physics_speed": "mean speed",
    "frame_foreground_area_px": "foreground area",
    "physics_out_of_bounds_rate": "out-of-bounds rate",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    parser.add_argument("--stage", default="stage1")
    parser.add_argument("--checkpoint", default="best_lpips")
    parser.add_argument("--split", default="test", choices=["valid", "val", "test", "train"])
    parser.add_argument("--horizon", type=int, default=960)
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--panel-size", type=int, default=192)
    parser.add_argument("--dashboard-formats", nargs="+", default=["mp4", "webm"])
    parser.add_argument("--individual-formats", nargs="+", default=["mp4"])
    parser.add_argument("--slot-nms-distance-px", type=float, default=8.0)
    parser.add_argument("--n-active", type=int, default=3)
    parser.add_argument("--radius-px", type=float, default=4.0)
    parser.add_argument("--contact-margin-px", type=float, default=1.0)
    parser.add_argument("--frame-unsup-bg-threshold", type=float, default=0.12)
    parser.add_argument("--frame-unsup-min-component-area", type=float, default=12.0)
    parser.add_argument(
        "--slots",
        default=None,
        help="Optional comma-separated selected slot numbers to render.",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _font(size=14, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_SMALL = _font(11)
FONT = _font(14)
FONT_BOLD = _font(15, bold=True)
FONT_TITLE = _font(17, bold=True)


def _read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _parse_slots(value):
    if value is None:
        return None
    return {int(item.strip()) for item in str(value).split(",") if item.strip()}


def _load_config(run_dir):
    path = run_dir / "hparams.json"
    with path.open() as handle:
        return json.load(handle)


def _resolve_checkpoint(run_dir, checkpoint):
    saves = run_dir / "saves"
    aliases = {
        "last": ["stage1_native_last.pth", "stage2_rollout_last.pth"],
        "best": ["stage1_native_best.pth", "stage2_rollout_best.pth"],
        "best_lpips": ["stage1_native_best_lpips.pth"],
        "stage2_last": ["stage2_rollout_last.pth"],
        "stage2_best": ["stage2_rollout_best.pth"],
    }
    if checkpoint in aliases:
        path = next((saves / name for name in aliases[checkpoint] if (saves / name).is_file()), None)
        if path is None:
            path = saves / aliases[checkpoint][0]
    else:
        candidate = Path(checkpoint)
        path = candidate if candidate.is_absolute() else saves / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def _split_info(config, split, horizon, allow_long=True):
    split_name = "val" if split == "valid" else split
    split_path = Path(config["root"]) / f"{split_name}.hdf5"
    with h5py.File(str(split_path), "r") as handle:
        available = int(handle["imgs"].shape[1])
        episodes = int(handle["imgs"].shape[0])
    if horizon > available and not allow_long:
        raise ValueError(f"horizon={horizon} exceeds split length={available}")
    return min(int(horizon), available), available, episodes, split_path


def _pad_video_to_horizon(video, horizon):
    if int(video.shape[1]) >= int(horizon):
        return video[:, : int(horizon)]
    pad = int(horizon) - int(video.shape[1])
    last = video[:, -1:].expand(-1, pad, -1, -1, -1)
    return torch.cat([video, last], dim=1)


def _min_pairwise_distance(points):
    points = np.asarray(points, dtype=np.float32)
    if points.shape[0] < 2:
        return np.inf
    diffs = points[:, None, :] - points[None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    dist += np.eye(points.shape[0], dtype=np.float32) * 1.0e9
    return float(dist.min())


def _direct_slot_selection(alpha_mass, positions_px, *, n_active):
    num_slots = int(alpha_mass.shape[2])
    if int(n_active) != num_slots:
        raise ValueError(f"direct selection expects n_active={num_slots}, got {n_active}")
    active = np.tile(np.arange(num_slots, dtype=np.int64)[None], (alpha_mass.shape[0], 1))
    reference_positions = positions_px.mean(axis=1)
    return {
        "active_slot_ids": active,
        "scores": alpha_mass.mean(axis=1),
        "reference_positions_px": reference_positions,
        "min_selected_distance_px": np.asarray(
            [_min_pairwise_distance(reference_positions[e, active[e]]) for e in range(active.shape[0])],
            dtype=np.float32,
        ),
    }


def _to_uint8_frames(frames):
    x = np.asarray(frames, dtype=np.float32)
    x = np.moveaxis(x, 2, -1)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def _safe_metric_arrays(frames, n_expected, bg_threshold, min_component_area):
    from eval.metrics.frame_unsupervised import _compute_frame_metric_arrays

    metrics = _compute_frame_metric_arrays(
        frames,
        n_expected_objects=n_expected,
        background_threshold=bg_threshold,
        min_component_area=min_component_area,
        compute_components=True,
    )
    return {key: np.asarray(value, dtype=np.float32) for key, value in metrics.items()}


def _physics_series(q, radius_px, image_size, contact_margin_px):
    q = np.asarray(q, dtype=np.float32)
    horizon = int(q.shape[0])
    out = {}
    v = np.diff(q, axis=0)
    a = np.diff(v, axis=0)
    speed = np.linalg.norm(v, axis=-1)
    kinetic = 0.5 * (speed ** 2).sum(axis=-1)
    momentum = v.sum(axis=1)
    delta_p = np.linalg.norm(np.diff(momentum, axis=0), axis=-1)
    speed_denom = speed[:-1].sum(axis=-1) + 1.0e-8
    momentum_drift = delta_p / speed_denom
    delta_e = np.abs(np.diff(kinetic, axis=0))
    kinetic_drift = delta_e / (np.abs(kinetic[:-1]) + 1.0e-8)

    diffs = q[:, :, None, :] - q[:, None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    dist += np.eye(q.shape[1], dtype=np.float32)[None] * 1.0e9
    overlap = dist < (2.0 * float(radius_px) - 0.5)
    any_overlap = overlap.any(axis=(-2, -1)).astype(np.float32)

    lo = float(radius_px)
    hi = float(image_size - 1 - radius_px)
    oob = (
        (q[..., 0] < lo - 0.5)
        | (q[..., 0] > hi + 0.5)
        | (q[..., 1] < lo - 0.5)
        | (q[..., 1] > hi + 0.5)
    ).any(axis=-1).astype(np.float32)

    out["physics_overlap_rate"] = any_overlap
    out["physics_out_of_bounds_rate"] = oob
    out["physics_speed"] = np.pad(speed.mean(axis=-1), (0, 1), constant_values=np.nan)
    out["physics_kinetic_energy"] = np.pad(kinetic, (0, 1), constant_values=np.nan)
    out["physics_momentum_step_drift"] = np.pad(momentum_drift, (1, horizon - momentum_drift.shape[0] - 1), constant_values=np.nan)
    out["physics_free_flight_kinetic_step_drift"] = np.pad(kinetic_drift, (1, horizon - kinetic_drift.shape[0] - 1), constant_values=np.nan)
    out["physics_acceleration_norm"] = np.pad(np.linalg.norm(a, axis=-1).sum(axis=-1), (1, 1), constant_values=np.nan)
    return out


def _composite_series(cell_data_by_model, cells):
    raw = {}
    for cell in cells:
        data = cell_data_by_model[cell]
        frame = data["frame_metrics"]
        phys = data["physics_metrics"]
        fg = frame["foreground_area_px"]
        post = max(float(fg[min(data["cond_steps"], len(fg) - 1)]), 1.0e-8)
        raw[cell] = (
            np.nan_to_num(phys["physics_overlap_rate"], nan=0.0)
            + np.nan_to_num(phys["physics_out_of_bounds_rate"], nan=0.0)
            + np.nan_to_num(frame.get("missing_component_rate", 0.0), nan=0.0)
            + np.nan_to_num(frame.get("extra_component_rate", 0.0), nan=0.0)
            + np.abs(np.log(np.maximum(fg, 1.0e-8) / post))
        )
    all_values = np.concatenate([raw[cell] for cell in cells])
    finite = np.isfinite(all_values)
    if finite.any():
        scale = max(float(np.nanpercentile(all_values[finite], 95)), 1.0e-8)
    else:
        scale = 1.0
    return {cell: raw[cell] / scale for cell in cells}


def _metric_series_for_episode(cell_data_by_model, cells, metric_name):
    if metric_name == "composite_degradation":
        return _composite_series(cell_data_by_model, cells)
    out = {}
    for cell in cells:
        data = cell_data_by_model[cell]
        if metric_name.startswith("frame_"):
            key = metric_name[len("frame_") :]
            out[cell] = np.asarray(data["frame_metrics"][key], dtype=np.float32)
        elif metric_name.startswith("physics_"):
            out[cell] = np.asarray(data["physics_metrics"][metric_name], dtype=np.float32)
        else:
            raise KeyError(metric_name)
    return out


def _write_video(path, frames, fps):
    iterator = iter(frames)
    try:
        first = np.asarray(next(iterator), dtype=np.uint8)
    except StopIteration:
        return False
    if first.ndim != 3 or first.shape[-1] != 3:
        raise ValueError(f"video frames must be RGB [H,W,3], got {first.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = first.shape[:2]
    suffix = path.suffix.lower()
    if suffix == ".webm":
        codec_args = ["-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-pix_fmt", "yuv420p"]
    else:
        codec_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-an",
        *codec_args,
        str(path),
    ]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        assert process.stdin is not None
        process.stdin.write(first.tobytes())
        for frame in iterator:
            arr = np.asarray(frame, dtype=np.uint8)
            if arr.shape != first.shape:
                raise ValueError(f"inconsistent video frame shape {arr.shape}, expected {first.shape}")
            process.stdin.write(arr.tobytes())
        process.stdin.close()
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg exited with code {return_code}")
        return True
    except Exception as exc:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        process.kill()
        process.wait()
        print(f"[warn] could not write {path}: {exc}", file=sys.stderr)
        return False


def _resize_panel(image, size):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    return image.resize((size, size), Image.Resampling.BILINEAR)


def _draw_text_box(draw, xy, text, *, font=FONT_SMALL, fill=(15, 18, 22), bg=(255, 255, 255)):
    x, y = xy
    box = draw.textbbox((x, y), str(text), font=font)
    pad = 3
    draw.rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), fill=bg)
    draw.text((x, y), str(text), font=font, fill=fill)


def _draw_latent_panel(q, t, size, title):
    image = Image.new("RGB", (size, size), (250, 250, 248))
    draw = ImageDraw.Draw(image)
    margin = 24
    plot = (margin, margin, size - margin, size - margin)
    draw.rectangle(plot, outline=(90, 95, 100), width=1)
    for frac in (0.25, 0.5, 0.75):
        x = int(plot[0] + frac * (plot[2] - plot[0]))
        y = int(plot[1] + frac * (plot[3] - plot[1]))
        draw.line((x, plot[1], x, plot[3]), fill=(224, 226, 228))
        draw.line((plot[0], y, plot[2], y), fill=(224, 226, 228))

    def to_canvas(points):
        px = plot[0] + np.clip(points[..., 0], 0, 63) / 63.0 * (plot[2] - plot[0])
        py = plot[1] + np.clip(points[..., 1], 0, 63) / 63.0 * (plot[3] - plot[1])
        return np.stack([px, py], axis=-1)

    t = max(0, min(int(t), q.shape[0] - 1))
    for obj in range(q.shape[1]):
        color = OBJECT_COLORS[obj % len(OBJECT_COLORS)]
        pts = to_canvas(q[: t + 1, obj])
        tuples = [tuple(map(float, point)) for point in pts]
        if len(tuples) > 1:
            draw.line(tuples, fill=color, width=2)
        x, y = tuples[-1]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=(20, 20, 20))
    draw.text((8, 5), title, font=FONT_SMALL, fill=(20, 24, 28))
    return image


def _draw_metric_panel(series_by_cell, cells, highlight_cell, t, size, title):
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    margin_l, margin_r, margin_t, margin_b = 36, 10, 25, 24
    plot = (margin_l, margin_t, size - margin_r, size - margin_b)
    draw.rectangle(plot, outline=(90, 95, 100), width=1)
    values = np.concatenate([np.asarray(series_by_cell[cell], dtype=np.float32) for cell in cells])
    finite = np.isfinite(values)
    if finite.any():
        y_min = float(np.nanmin(values[finite]))
        y_max = float(np.nanmax(values[finite]))
    else:
        y_min, y_max = 0.0, 1.0
    if abs(y_max - y_min) < 1.0e-8:
        y_max = y_min + 1.0
    pad = 0.08 * (y_max - y_min)
    y_min -= pad
    y_max += pad
    horizon = len(next(iter(series_by_cell.values())))
    t = max(0, min(int(t), horizon - 1))

    def to_canvas(idx, value):
        x = plot[0] + idx / max(1, horizon - 1) * (plot[2] - plot[0])
        y = plot[3] - (float(value) - y_min) / (y_max - y_min) * (plot[3] - plot[1])
        return x, y

    for frac in (0.25, 0.5, 0.75):
        y = int(plot[1] + frac * (plot[3] - plot[1]))
        draw.line((plot[0], y, plot[2], y), fill=(232, 234, 236))
    for cell in cells:
        values = np.asarray(series_by_cell[cell], dtype=np.float32)
        color = CELL_COLORS[cell]
        width = 4 if cell == highlight_cell else 2
        cutoff = t + 1
        valid = np.isfinite(values[:cutoff])
        points = []
        for idx in np.where(valid)[0]:
            points.append(to_canvas(int(idx), values[idx]))
        if len(points) > 1:
            draw.line(points, fill=color, width=width)
        if points:
            x, y = points[-1]
            r = 4 if cell == highlight_cell else 3
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(20, 20, 20))
    x_t = int(plot[0] + t / max(1, horizon - 1) * (plot[2] - plot[0]))
    draw.line((x_t, plot[1], x_t, plot[3]), fill=(45, 45, 45), width=1)
    draw.text((8, 5), title, font=FONT_SMALL, fill=(20, 24, 28))
    draw.text((4, plot[1] - 2), f"{y_max:.2g}", font=FONT_SMALL, fill=(70, 75, 80))
    draw.text((4, plot[3] - 10), f"{y_min:.2g}", font=FONT_SMALL, fill=(70, 75, 80))
    return image


def _render_dashboard_frame(cell_data, cells, selected, metric_series, t, panel_size):
    label_w = 104
    header_h = 42
    width = label_w + 3 * panel_size
    height = header_h + len(cells) * panel_size
    image = Image.new("RGB", (width, height), (246, 247, 249))
    draw = ImageDraw.Draw(image)
    headers = ["rollout", "latent tracks", METRIC_LABELS.get(selected["diagnostic_metric"], selected["diagnostic_metric"])]
    for col, header in enumerate(headers):
        x = label_w + col * panel_size + 8
        draw.text((x, 12), header, font=FONT_BOLD, fill=(20, 24, 28))
    title = f"slot {selected['slot']} ep {selected['episode_index']} | {selected['selection_reason']} | t={t:03d}"
    draw.text((8, 6), title, font=FONT_SMALL, fill=(20, 24, 28))

    for row, cell in enumerate(cells):
        y = header_h + row * panel_size
        label = CELL_LABELS.get(cell, cell)
        color = CELL_COLORS[cell]
        draw.rectangle((0, y, label_w, y + panel_size), fill=(238, 240, 242))
        draw.rectangle((0, y, 6, y + panel_size), fill=color)
        draw.text((14, y + 14), label, font=FONT_TITLE, fill=(20, 24, 28))

        frame = _resize_panel(cell_data[cell]["frames"][t], panel_size)
        frame_draw = ImageDraw.Draw(frame)
        _draw_text_box(
            frame_draw,
            (7, 7),
            f"{label} t={t}",
            font=FONT_SMALL,
            fill=(20, 24, 28),
            bg=(255, 255, 255),
        )
        image.paste(frame, (label_w, y))

        latent = _draw_latent_panel(cell_data[cell]["q_active_px"], t, panel_size, f"{label} active slots")
        image.paste(latent, (label_w + panel_size, y))

        metric = _draw_metric_panel(
            metric_series,
            cells,
            cell,
            t,
            panel_size,
            f"{label} highlighted",
        )
        image.paste(metric, (label_w + 2 * panel_size, y))
    return np.asarray(image, dtype=np.uint8)


def _write_individual_rollout_videos(episode_dir, cell, frames, fps, formats):
    for fmt in formats:
        _write_video(episode_dir / f"{cell}.{fmt}", frames, fps)


def _write_latent_video(episode_dir, cell, q, fps, panel_size, formats):
    label = CELL_LABELS.get(cell, cell)

    def frames():
        for t in range(q.shape[0]):
            yield np.asarray(_draw_latent_panel(q, t, panel_size, f"{label} latent t={t}"), dtype=np.uint8)

    for fmt in formats:
        _write_video(episode_dir / f"{cell}_latent_trajectories.{fmt}", frames(), fps)


def _write_dashboard(episode_dir, selected, cell_data, cells, fps, panel_size, formats):
    metric_series = _metric_series_for_episode(cell_data, cells, selected["diagnostic_metric"])

    def frames():
        horizon = cell_data[cells[0]]["frames"].shape[0]
        for t in range(horizon):
            yield _render_dashboard_frame(cell_data, cells, selected, metric_series, t, panel_size)

    for fmt in formats:
        _write_video(episode_dir / f"dashboard.{fmt}", frames(), fps)


def _write_contact_sheet(episode_dir, selected, cell_data, cells):
    timesteps = [0, 10, 100, 240, 480, 720, 959]
    panel = 112
    label_w = 80
    header_h = 28
    footer_h = 24
    width = label_w + len(timesteps) * panel
    height = header_h + len(cells) * panel + footer_h
    image = Image.new("RGB", (width, height), (248, 249, 250))
    draw = ImageDraw.Draw(image)
    for col, t in enumerate(timesteps):
        draw.text((label_w + col * panel + 8, 7), f"t={t}", font=FONT_SMALL, fill=(20, 24, 28))
    for row, cell in enumerate(cells):
        y = header_h + row * panel
        label = CELL_LABELS.get(cell, cell)
        draw.text((10, y + 10), label, font=FONT_BOLD, fill=(20, 24, 28))
        for col, t in enumerate(timesteps):
            t = min(t, cell_data[cell]["frames"].shape[0] - 1)
            frame = _resize_panel(cell_data[cell]["frames"][t], panel)
            image.paste(frame, (label_w + col * panel, y))
    draw.text(
        (8, height - 18),
        f"slot {selected['slot']} episode {selected['episode_index']} {selected['selection_reason']}",
        font=FONT_SMALL,
        fill=(20, 24, 28),
    )
    image.save(episode_dir / "comparison_contact_sheet.png")


def _render_cell_rollouts(args, selections, cell):
    from datasets.get_dataset import get_video_dataset
    from eval.eval_full_rollout_mse import build_model, load_checkpoint
    from eval.metrics import slot_selection

    run_dir = args.run_root / cell / "seed_0" / args.stage
    config = _load_config(run_dir)
    checkpoint = _resolve_checkpoint(run_dir, args.checkpoint)
    dataset_horizon, available_horizon, split_episodes, split_path = _split_info(
        config,
        args.split,
        args.horizon,
        allow_long=True,
    )
    selected_episodes = [int(row["episode_index"]) for row in selections]
    if max(selected_episodes) >= split_episodes:
        raise ValueError(
            f"selected episode exceeds split size for {cell}: max={max(selected_episodes)} split={split_episodes}"
        )
    dataset = get_video_dataset(
        config["ds"],
        config["root"],
        seq_len=dataset_horizon,
        mode=args.split,
        image_size=config["image_size"],
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    dataloader = DataLoader(
        Subset(dataset, selected_episodes),
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    device = torch.device(args.device if (not str(args.device).startswith("cuda") or torch.cuda.is_available()) else "cpu")
    model = build_model(config, device)
    load_checkpoint(model, checkpoint, device)
    model.eval()
    model.requires_grad_(False)
    image_size = int(config["image_size"])
    kp_range = tuple(config.get("kp_range", [-1, 1]))
    num_static_frames = int(config.get("num_static_frames", min(4, args.cond_steps)))
    slot_mode = "direct" if cell == "G_v4_warmstart" else "nms"

    print(f"[render] {cell} checkpoint={checkpoint}")
    print(f"[render] {cell} split={split_path} horizon={args.horizon}/{available_horizon} device={device}")
    out = {}
    with torch.inference_mode():
        selection_cursor = 0
        for batch in tqdm(dataloader, desc=f"render {cell}", unit="batch"):
            real_video = batch[0][:, :dataset_horizon].to(device, non_blocking=True)
            video = _pad_video_to_horizon(real_video, args.horizon)
            cond = video[:, : args.cond_steps]
            cond_out = model(
                cond,
                x_prior=cond,
                deterministic=True,
                forward_dyn=False,
                num_static_frames=min(num_static_frames, args.cond_steps),
                use_tracking_encoder=True,
                run_dynamics=False,
                offset_scale=1.0,
            )
            batch_size = int(video.shape[0])
            alpha = cond_out["alpha_masks"].view(
                batch_size,
                args.cond_steps,
                model.n_kp_enc,
                *cond_out["alpha_masks"].shape[-2:],
            )
            alpha_mass = alpha.sum(dim=(-2, -1)).detach().cpu().numpy()
            cond_q_latent = cond_out["mu_q"].view(batch_size, args.cond_steps, model.n_kp_enc, 2).detach().cpu().numpy()
            cond_q_px = slot_selection.latent_yx_to_pixel_xy(
                cond_q_latent,
                image_size=image_size,
                kp_range=kp_range,
            )
            if slot_mode == "direct":
                selection = _direct_slot_selection(alpha_mass, cond_q_px, n_active=int(args.n_active))
            else:
                selection = slot_selection.select_active_slots_from_burnin(
                    alpha_mass,
                    cond_q_px,
                    cond_steps=args.cond_steps,
                    n_active=int(args.n_active),
                    min_distance_px=float(args.slot_nms_distance_px),
                )
            rollout, z_out = model.sample(
                video,
                cond_steps=args.cond_steps,
                num_steps=args.horizon - args.cond_steps,
                deterministic=True,
                bg_masks_from_fg=False,
                return_z=True,
                decode=True,
            )
            rollout = rollout.clamp(0.0, 1.0)
            q_latent = z_out["z_pos"].detach().cpu().numpy().astype(np.float32)
            q_px = slot_selection.latent_yx_to_pixel_xy(q_latent, image_size=image_size, kp_range=kp_range)
            frames_for_metrics = rollout.detach().cpu().numpy().astype(np.float32, copy=False)
            frame_metrics_batch = _safe_metric_arrays(
                frames_for_metrics,
                int(args.n_active),
                float(args.frame_unsup_bg_threshold),
                float(args.frame_unsup_min_component_area),
            )
            frames_uint8 = _to_uint8_frames(frames_for_metrics)
            active_ids = selection["active_slot_ids"] if isinstance(selection, dict) else selection.active_slot_ids
            for b in range(batch_size):
                episode = selected_episodes[selection_cursor]
                q_active = q_px[b][:, active_ids[b], :]
                frame_metrics = {key: value[b] if value.ndim == 2 else value for key, value in frame_metrics_batch.items()}
                out[episode] = {
                    "frames": frames_uint8[b],
                    "q_active_px": q_active.astype(np.float32),
                    "frame_metrics": frame_metrics,
                    "physics_metrics": _physics_series(
                        q_active,
                        radius_px=float(args.radius_px),
                        image_size=image_size,
                        contact_margin_px=float(args.contact_margin_px),
                    ),
                    "active_slot_ids": active_ids[b].astype(int).tolist(),
                    "slot_mode": slot_mode,
                    "cond_steps": int(args.cond_steps),
                }
                selection_cursor += 1
            del video, real_video, cond, cond_out, alpha, rollout, z_out
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out


def _write_gallery(samples_dir, selections):
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Long-Horizon Diagnostic Samples</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:24px;background:#f7f8fa;color:#181c20}"
        "section{margin-bottom:32px}video{max-width:100%;border:1px solid #cfd4dc;background:#000}"
        "a{color:#2458b8}.meta{margin:8px 0 12px;color:#4a5562}</style></head><body>",
        "<h1>Long-Horizon Diagnostic Samples k=12</h1>",
    ]
    for row in selections:
        ep_dir = f"episode_{int(row['episode_index']):03d}_{row['selection_reason']}"
        lines.extend(
            [
                "<section>",
                f"<h2>Slot {row['slot']} - episode {row['episode_index']} - {row['selection_reason']}</h2>",
                f"<div class='meta'>{row['description']} | metric: {row['diagnostic_metric']}</div>",
                f"<video controls muted loop playsinline src='{ep_dir}/dashboard.mp4'></video>",
                f"<p><a href='{ep_dir}/dashboard.webm'>dashboard.webm</a> "
                f"<a href='{ep_dir}/comparison_contact_sheet.png'>contact sheet</a> "
                f"<a href='{ep_dir}/metrics.json'>metrics.json</a></p>",
                "</section>",
            ]
        )
    lines.append("</body></html>")
    (samples_dir / "sample_gallery.html").write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    run_root = args.run_root.resolve()
    samples_dir = args.samples_dir.resolve()
    args.repo_dir = repo_dir
    args.run_root = run_root
    sys.path.insert(0, str(repo_dir))
    os.chdir(str(repo_dir))

    selections = _read_csv(samples_dir / "selected_episodes.csv")
    slot_filter = _parse_slots(args.slots)
    if slot_filter is not None:
        selections = [row for row in selections if int(row["slot"]) in slot_filter]
    if not selections:
        raise ValueError("No selected episodes to render")

    if args.dry_run:
        print(f"Would render {len(selections)} selected episodes into {samples_dir}")
        for row in selections:
            print(f"slot {row['slot']}: episode {row['episode_index']} {row['selection_reason']}")
        return

    samples_dir.mkdir(parents=True, exist_ok=True)
    cell_outputs = {}
    for cell in args.cells:
        cell_outputs[cell] = _render_cell_rollouts(args, selections, cell)

    for selected in selections:
        episode = int(selected["episode_index"])
        episode_dir = samples_dir / f"episode_{episode:03d}_{selected['selection_reason']}"
        if args.skip_existing and (episode_dir / "dashboard.mp4").is_file():
            print(f"[skip] {episode_dir}")
            continue
        episode_dir.mkdir(parents=True, exist_ok=True)
        cell_data = {cell: cell_outputs[cell][episode] for cell in args.cells}
        for cell in args.cells:
            _write_individual_rollout_videos(
                episode_dir,
                cell,
                cell_data[cell]["frames"],
                args.fps,
                args.individual_formats,
            )
            _write_latent_video(
                episode_dir,
                cell,
                cell_data[cell]["q_active_px"],
                args.fps,
                args.panel_size,
                args.individual_formats,
            )
        _write_dashboard(
            episode_dir,
            selected,
            cell_data,
            args.cells,
            args.fps,
            args.panel_size,
            args.dashboard_formats,
        )
        _write_contact_sheet(episode_dir, selected, cell_data, args.cells)
        _write_json(
            episode_dir / "metrics.json",
            {
                "selection": selected,
                "cells": {
                    cell: {
                        "active_slot_ids": cell_data[cell]["active_slot_ids"],
                        "slot_mode": cell_data[cell]["slot_mode"],
                    }
                    for cell in args.cells
                },
            },
        )
        print(f"[done] {episode_dir}")

    _write_gallery(samples_dir, selections)
    print(f"Wrote {samples_dir / 'sample_gallery.html'}")


if __name__ == "__main__":
    main()
