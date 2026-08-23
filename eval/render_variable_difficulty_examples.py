#!/usr/bin/env python3
"""Render representative variable-difficulty episodes as annotated GIFs."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


DEFAULT_DATASET_ROOT = Path(
    "/data2/users/lr4617/ddlp/data/"
    "BALLS_INTERACTION_VARIABLE_DIFFICULTY_H960"
)

EXAMPLES = (
    ("easy_structured", (0, 12)),
    ("generated_not_delayed_le10", (1, 9)),
    ("generated_delayed_11_20", (1, 28)),
    ("controlled_medium_speed3_tilted", (0, 1)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--border-width", type=int, default=8)
    parser.add_argument("--frame-duration-ms", type=int, default=100)
    return parser.parse_args()


def add_collision_border(frame: Image.Image, width: int) -> None:
    pixels = np.asarray(frame).copy()
    pixels[:width, :, :] = (255, 0, 0)
    pixels[-width:, :, :] = (255, 0, 0)
    pixels[:, :width, :] = (255, 0, 0)
    pixels[:, -width:, :] = (255, 0, 0)
    frame.paste(Image.fromarray(pixels, mode="RGB"))


def set_gif_background_to_black(path: Path) -> None:
    """Point the GIF logical-screen background index at an exact black entry."""
    data = bytearray(path.read_bytes())
    if bytes(data[:6]) not in {b"GIF87a", b"GIF89a"} or len(data) < 13:
        raise RuntimeError(f"Invalid GIF output: {path}")
    packed = data[10]
    if not packed & 0x80:
        raise RuntimeError(f"GIF has no global color table: {path}")
    color_count = 1 << ((packed & 0x07) + 1)
    palette = np.frombuffer(
        data[13 : 13 + 3 * color_count],
        dtype=np.uint8,
    ).reshape(color_count, 3)
    black_indices = np.flatnonzero(np.all(palette == 0, axis=1))
    if not len(black_indices):
        raise RuntimeError(f"GIF palette has no exact black entry: {path}")
    data[11] = int(black_indices[0])
    path.write_bytes(data)


def write_full_frame_gif(
    frames: list[Image.Image],
    output_path: Path,
    frame_duration_ms: int,
) -> None:
    """Encode opaque, full-canvas GIF frames using one animation-wide palette."""
    width, height = frames[0].size
    rgb_frames = np.stack(
        [np.asarray(frame.convert("RGB"), dtype=np.uint8) for frame in frames]
    )
    frame_rate = 1000.0 / frame_duration_ms
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{frame_rate:g}",
        "-i",
        "pipe:0",
        "-filter_complex",
        (
            "[0:v]split[palette_input][video_input];"
            "[palette_input]palettegen=reserve_transparent=0[palette];"
            "[video_input][palette]paletteuse=dither=none"
        ),
        "-gifflags",
        "-offsetting-transdiff",
        "-loop",
        "0",
        str(output_path),
    ]
    result = subprocess.run(
        command,
        input=rgb_frames.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"ffmpeg failed while writing {output_path}: "
            f"{result.stderr.decode(errors='replace')}"
        )
    set_gif_background_to_black(output_path)


def render_example(
    *,
    hdf5_path: Path,
    sample_id: int,
    output_path: Path,
    num_frames: int,
    scale: int,
    border_width: int,
    frame_duration_ms: int,
) -> dict[str, object]:
    with h5py.File(hdf5_path, "r") as handle:
        available_frames = int(handle["imgs"].shape[1])
        if sample_id >= int(handle["imgs"].shape[0]):
            raise IndexError(f"Sample {sample_id} is unavailable in {hdf5_path}")
        count = min(num_frames, available_frames)
        frames = np.asarray(handle["imgs"][sample_id, :count], dtype=np.uint8)
        first_collision = int(handle["first_object_collision_frame"][sample_id])

    rendered = []
    for frame_index, frame in enumerate(frames):
        image = Image.fromarray(frame, mode="RGB").resize(
            (frame.shape[1] * scale, frame.shape[0] * scale),
            resample=Image.Resampling.NEAREST,
        )
        if first_collision >= 0 and frame_index >= first_collision:
            add_collision_border(image, border_width)
        rendered.append(image)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_full_frame_gif(rendered, output_path, frame_duration_ms)
    return {
        "sample_id": sample_id,
        "first_collision_frame": first_collision,
        "frames_rendered": len(rendered),
        "output": str(output_path),
    }


def main() -> None:
    args = parse_args()
    if args.num_frames <= 0 or args.scale <= 0 or args.border_width <= 0:
        raise ValueError("Frame count, scale, and border width must be positive")

    records = []
    for cohort, sample_ids in EXAMPLES:
        hdf5_path = args.dataset_root / cohort / "test.hdf5"
        if not hdf5_path.is_file():
            raise FileNotFoundError(hdf5_path)
        for row_index, sample_id in enumerate(sample_ids, start=1):
            output_path = (
                args.output_dir
                / f"row_{row_index}_{cohort}_fixed_background.gif"
            )
            record = render_example(
                hdf5_path=hdf5_path,
                sample_id=sample_id,
                output_path=output_path,
                num_frames=args.num_frames,
                scale=args.scale,
                border_width=args.border_width,
                frame_duration_ms=args.frame_duration_ms,
            )
            records.append({"cohort": cohort, "row": row_index, **record})
            print(
                f"Wrote {output_path} "
                f"(sample={sample_id}, collision={record['first_collision_frame']})"
            )

    manifest_path = args.output_dir / "examples_manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2) + "\n")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
