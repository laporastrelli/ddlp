#!/usr/bin/env python3
"""Render paired GT/A/B/G/G-absolute rollout GIFs for selected episodes."""

from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


CELLS = (
    "A",
    "B",
    "G_v4_warmstart",
    "G_v4_warmstart_position_only_native_delta_prior",
)
LABELS = {
    "GT": "Ground truth",
    "A": "A",
    "B": "B",
    "G_v4_warmstart": "G",
    "G_v4_warmstart_position_only_native_delta_prior": "G absolute position",
}
COLORS = {
    "GT": (235, 235, 235),
    "A": (38, 115, 184),
    "B": (213, 94, 0),
    "G_v4_warmstart": (22, 156, 98),
    "G_v4_warmstart_position_only_native_delta_prior": (139, 95, 191),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--cond-steps", type=int, default=10)
    return parser.parse_args()


def _read_rows(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["rank"] = int(row["rank"])
        row["episode_id"] = int(row["episode_id"])
    return rows


def _to_uint8_hwc(frames):
    frames = np.asarray(frames)
    if frames.ndim == 4 and frames.shape[1] in (1, 3):
        channel_axis = 1
    elif frames.ndim == 5 and frames.shape[2] in (1, 3):
        channel_axis = 2
    else:
        raise ValueError(
            f"Expected [T,C,H,W] or [E,T,C,H,W] frames, got {frames.shape}"
        )
    frames = np.moveaxis(frames.astype(np.float32), channel_axis, -1)
    return np.rint(np.clip(frames, 0.0, 1.0) * 255.0).astype(np.uint8)


def _load_cohort(raw_root, cohort):
    outputs = {}
    reference_ids = None
    gt = None
    for cell in CELLS:
        path = raw_root / cohort / cell / "rollout_arrays.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as payload:
            episode_ids = np.asarray(payload["episode_indices"], dtype=np.int64)
            pred = _to_uint8_hwc(payload["pred_frames"])
            cell_gt = _to_uint8_hwc(payload["gt_frames"])
        if reference_ids is None:
            reference_ids = episode_ids
            gt = cell_gt
        elif not np.array_equal(reference_ids, episode_ids):
            raise ValueError(f"Episode ordering differs for {cohort}/{cell}")
        elif not np.array_equal(gt, cell_gt):
            raise ValueError(f"Ground-truth frames differ for {cohort}/{cell}")
        outputs[cell] = pred
    outputs["GT"] = gt
    outputs["episode_ids"] = reference_ids
    return outputs


def _font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def _rgb332_palette():
    palette = []
    for index in range(256):
        red = ((index >> 5) & 7) * 255 // 7
        green = ((index >> 2) & 7) * 255 // 7
        blue = (index & 3) * 255 // 3
        palette.extend((red, green, blue))
    return palette


PALETTE = _rgb332_palette()


def _fixed_palette(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    indices = (
        ((rgb[..., 0] >> 5).astype(np.uint16) << 5)
        | ((rgb[..., 1] >> 5).astype(np.uint16) << 2)
        | (rgb[..., 2] >> 6).astype(np.uint16)
    ).astype(np.uint8)
    result = Image.fromarray(indices, mode="P")
    result.putpalette(PALETTE)
    return result


def _compose_frame(cohort, rank, episode, data, row, timestep, scale, cond_steps):
    panel_keys = ("GT",) + CELLS
    panel_size = int(data["GT"].shape[2]) * scale
    gap = 8
    header = 46
    label_height = 24
    footer = 23
    width = len(panel_keys) * panel_size + (len(panel_keys) - 1) * gap
    height = header + label_height + panel_size + footer
    canvas = Image.new("RGB", (width, height), (12, 12, 12))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(15, bold=True)
    label_font = _font(13, bold=True)
    small_font = _font(12)
    phase = "conditioning" if timestep < cond_steps else "rollout"
    title = f"{cohort} | rank {rank} | episode {episode} | t={timestep:02d} | {phase}"
    draw.text((8, 5), title, fill=(245, 245, 245), font=title_font)
    gap_text = (
        f"selection gap: frame={float(row['frame_gap']):.4f}, "
        f"position={float(row['position_gap_px2']):.1f} px^2"
    )
    draw.text((8, 25), gap_text, fill=(180, 185, 190), font=small_font)
    resampling = getattr(Image, "Resampling", Image).NEAREST
    for column, key in enumerate(panel_keys):
        left = column * (panel_size + gap)
        color = COLORS[key]
        label = LABELS[key]
        box = draw.textbbox((0, 0), label, font=label_font)
        text_width = box[2] - box[0]
        draw.text(
            (left + (panel_size - text_width) // 2, header + 3),
            label,
            fill=color,
            font=label_font,
        )
        frame = Image.fromarray(data[key][timestep], mode="RGB").resize(
            (panel_size, panel_size),
            resample=resampling,
        )
        top = header + label_height
        canvas.paste(frame, (left, top))
        draw.rectangle(
            (left, top, left + panel_size - 1, top + panel_size - 1),
            outline=color,
            width=3,
        )
    footer_text = "Dashed rollout boundary: prediction begins after frame 9"
    draw.text((8, height - footer + 4), footer_text, fill=(155, 160, 165), font=small_font)
    return _fixed_palette(canvas)


def _write_gallery(samples_dir, rows):
    lines = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Synchronized rollout samples</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:24px;background:#f5f6f8;color:#20242a}"
        "section{margin:28px 0}img{max-width:100%;background:#000;border:1px solid #bbb}"
        "p{color:#59616c}</style></head><body>",
        "<h1>Synchronized parallel rollout comparisons</h1>",
    ]
    for row in rows:
        cohort = row["cohort"]
        episode = int(row["episode_id"])
        rank = int(row["rank"])
        relative = f"{cohort}/rank_{rank:02d}_episode_{episode:03d}_comparison.gif"
        lines.extend(
            [
                "<section>",
                f"<h2>{html.escape(cohort)}: rank {rank}, episode {episode}</h2>",
                f"<img src='{html.escape(relative)}' loading='lazy'>",
                f"<p>Frame gap {float(row['frame_gap']):.4f}; position gap {float(row['position_gap_px2']):.1f} px².</p>",
                "</section>",
            ]
        )
    lines.append("</body></html>")
    (samples_dir / "sample_gallery.html").write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    if args.fps <= 0 or args.scale <= 0:
        raise ValueError("--fps and --scale must be positive")
    samples_dir = args.samples_dir.resolve()
    raw_root = args.raw_root.resolve()
    rows = _read_rows(samples_dir / "selected_episodes.csv")
    duration_ms = int(round(1000.0 / args.fps))
    cohort_data = {}
    for cohort in sorted({row["cohort"] for row in rows}):
        cohort_data[cohort] = _load_cohort(raw_root, cohort)

    for row in rows:
        cohort = row["cohort"]
        rank = int(row["rank"])
        episode = int(row["episode_id"])
        data = cohort_data[cohort]
        matches = np.flatnonzero(data["episode_ids"] == episode)
        if matches.size != 1:
            raise ValueError(f"Episode {episode} missing or duplicated for {cohort}")
        index = int(matches[0])
        episode_data = {
            key: data[key][index]
            for key in ("GT",) + CELLS
        }
        horizon = episode_data["GT"].shape[0]
        frames = [
            _compose_frame(
                cohort,
                rank,
                episode,
                episode_data,
                row,
                timestep,
                args.scale,
                args.cond_steps,
            )
            for timestep in range(horizon)
        ]
        cohort_dir = samples_dir / cohort
        cohort_dir.mkdir(parents=True, exist_ok=True)
        path = cohort_dir / f"rank_{rank:02d}_episode_{episode:03d}_comparison.gif"
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            disposal=2,
            optimize=False,
        )
        print(f"Wrote {path}")
    _write_gallery(samples_dir, rows)
    print(f"Wrote {samples_dir / 'sample_gallery.html'}")


if __name__ == "__main__":
    main()
