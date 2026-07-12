#!/usr/bin/env python3
"""Convert long_video_physics_v2v stage-2 episodes to Balls-style HDF5.

The DDLP ``Balls`` loader expects one HDF5 file per split with at least:

    imgs, positions, sizes, ids, in_camera

Stage-2 is stored as one directory per episode containing ``rgb.mp4`` and
``state.npz``.  This script converts only dynamic objects into DDLP slots; the
static obstacles remain visible in the RGB frames and are therefore handled by
the model background/environment pathways rather than by dynamic slots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Compatibility shim for older h5py releases used in the DDLP environment.
# h5py<=2.x internally references np.float, which was removed in NumPy 1.24.
# Defining the alias before importing h5py keeps the conversion script working
# without changing the environment or downgrading NumPy.
if not hasattr(np, "float"):
    np.float = float  # type: ignore[attr-defined]

import h5py


TRANSFORMS = {
    "identity",
    "flip_y",
    "flip_x",
    "swap_xy",
    "swap_xy_flip_y",
}


def _read_video(path: Path) -> np.ndarray:
    try:
        import imageio.v3 as iio

        frames = iio.imread(path)
    except Exception:
        try:
            import cv2

            capture = cv2.VideoCapture(str(path))
            decoded = []
            while True:
                ok, frame_bgr = capture.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                decoded.append(frame_rgb)
            capture.release()
            if not decoded:
                raise RuntimeError(f"OpenCV decoded zero frames from {path}")
            frames = np.stack(decoded, axis=0)
        except Exception:
            import imageio

            reader = imageio.get_reader(path)
            frames = np.stack([np.asarray(frame) for frame in reader], axis=0)
            reader.close()
    frames = np.asarray(frames)
    if frames.ndim != 4:
        raise ValueError(f"Expected video [T,H,W,C], got {frames.shape}: {path}")
    if frames.shape[-1] == 4:
        frames = frames[..., :3]
    if frames.shape[-1] != 3:
        raise ValueError(f"Expected RGB video, got {frames.shape}: {path}")
    if frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)
    return frames


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _episode_dirs(split_root: Path, max_episodes: int | None = None) -> list[Path]:
    dirs = sorted(path for path in split_root.iterdir() if path.is_dir())
    if max_episodes is not None:
        dirs = dirs[: int(max_episodes)]
    if not dirs:
        raise FileNotFoundError(f"No episode directories found under {split_root}")
    return dirs


def _apply_transform(
    positions_xy_world: np.ndarray,
    *,
    image_size: int,
    world_size: float,
    transform: str,
) -> np.ndarray:
    """Convert stage-2 world xy coordinates to image pixel xy coordinates."""
    xy = np.asarray(positions_xy_world, dtype=np.float32)
    xy = xy * (float(image_size) / float(world_size))
    if transform == "identity":
        return xy
    if transform == "flip_y":
        out = xy.copy()
        out[..., 1] = float(image_size) - out[..., 1]
        return out
    if transform == "flip_x":
        out = xy.copy()
        out[..., 0] = float(image_size) - out[..., 0]
        return out
    if transform == "swap_xy":
        return xy[..., ::-1].copy()
    if transform == "swap_xy_flip_y":
        out = xy[..., ::-1].copy()
        out[..., 1] = float(image_size) - out[..., 1]
        return out
    raise ValueError(f"Unknown coordinate transform: {transform}")


def _mask_centroids_xy(masks: np.ndarray, object_ids: np.ndarray) -> np.ndarray:
    centroids = []
    for object_id in object_ids:
        label = int(object_id) + 1
        yy, xx = np.nonzero(masks == label)
        if len(xx) == 0:
            centroids.append([np.nan, np.nan])
        else:
            # Pixel-center convention.
            centroids.append([float(xx.mean()) + 0.5, float(yy.mean()) + 0.5])
    return np.asarray(centroids, dtype=np.float32)


def _infer_coordinate_transform(
    episode_dir: Path,
    *,
    image_size: int,
    world_size: float,
    num_frames: int = 8,
) -> tuple[str, dict[str, float]]:
    state = np.load(episode_dir / "state.npz")
    masks_npz = np.load(episode_dir / "masks.npz")
    is_dynamic = state["is_dynamic"].astype(bool)
    dynamic_indices = np.where(is_dynamic)[0]
    object_ids = state["object_ids"][dynamic_indices]
    positions = state["positions_2d"][:num_frames, dynamic_indices]
    masks = masks_npz["masks"][:num_frames]

    scores = {}
    target = np.stack(
        [_mask_centroids_xy(mask, object_ids) for mask in masks],
        axis=0,
    )
    valid = np.isfinite(target).all(axis=-1)
    for transform in TRANSFORMS:
        candidate = _apply_transform(
            positions,
            image_size=image_size,
            world_size=world_size,
            transform=transform,
        )
        error = np.linalg.norm(candidate - target, axis=-1)
        scores[transform] = float(np.nanmean(error[valid]))
    best = min(scores, key=scores.get)
    return best, scores


def _write_split(
    *,
    source_root: Path,
    output_root: Path,
    split: str,
    image_size: int,
    world_size: float,
    coordinate_transform: str,
    compression: str | None,
    max_episodes: int | None,
) -> dict:
    split_root = source_root / split
    episodes = _episode_dirs(split_root, max_episodes=max_episodes)
    first_meta = _load_json(episodes[0] / "metadata.json")
    num_frames = int(first_meta["num_frames"])
    height = int(first_meta["height"])
    width = int(first_meta["width"])
    if height != image_size or width != image_size:
        raise ValueError(
            f"{split}: expected {image_size}x{image_size}, got {height}x{width}"
        )

    if coordinate_transform == "auto":
        resolved_transform, transform_scores = _infer_coordinate_transform(
            episodes[0],
            image_size=image_size,
            world_size=world_size,
        )
    else:
        resolved_transform = coordinate_transform
        transform_scores = {}
    if resolved_transform not in TRANSFORMS:
        raise ValueError(f"Unknown coordinate transform: {resolved_transform}")

    first_state = np.load(episodes[0] / "state.npz")
    dynamic_indices = np.where(first_state["is_dynamic"].astype(bool))[0]
    static_indices = np.where(~first_state["is_dynamic"].astype(bool))[0]
    num_dynamic = int(len(dynamic_indices))
    num_static = int(len(static_indices))

    output_root.mkdir(parents=True, exist_ok=True)
    output_file = output_root / f"{split}.hdf5"
    if output_file.exists():
        output_file.unlink()

    compression_arg = None if compression in {None, "none", "None"} else compression
    with h5py.File(output_file, "w") as h5:
        imgs = h5.create_dataset(
            "imgs",
            shape=(len(episodes), num_frames, image_size, image_size, 3),
            dtype=np.uint8,
            compression=compression_arg,
            chunks=(1, min(num_frames, 16), image_size, image_size, 3),
        )
        positions = h5.create_dataset(
            "positions",
            shape=(len(episodes), num_frames, num_dynamic, 2),
            dtype=np.float32,
            compression=compression_arg,
        )
        velocities = h5.create_dataset(
            "velocities",
            shape=(len(episodes), num_frames, num_dynamic, 2),
            dtype=np.float32,
            compression=compression_arg,
        )
        sizes = h5.create_dataset(
            "sizes",
            shape=(len(episodes), num_frames, num_dynamic),
            dtype=np.float32,
            compression=compression_arg,
        )
        ids = h5.create_dataset(
            "ids",
            shape=(len(episodes), num_frames, num_dynamic),
            dtype=np.float32,
            compression=compression_arg,
        )
        in_camera = h5.create_dataset(
            "in_camera",
            shape=(len(episodes), num_frames, num_dynamic),
            dtype=np.float32,
            compression=compression_arg,
        )
        present = h5.create_dataset(
            "present",
            shape=(len(episodes), num_frames, num_dynamic),
            dtype=np.float32,
            compression=compression_arg,
        )
        colors = h5.create_dataset(
            "colors",
            shape=(len(episodes), num_frames, num_dynamic, 3),
            dtype=np.float32,
            compression=compression_arg,
        )
        masses = h5.create_dataset(
            "masses",
            shape=(len(episodes), num_frames, num_dynamic),
            dtype=np.float32,
            compression=compression_arg,
        )
        shapes = h5.create_dataset(
            "shapes",
            shape=(len(episodes), num_frames, num_dynamic),
            dtype=np.float32,
            compression=compression_arg,
        )
        layers = h5.create_dataset(
            "layers",
            shape=(len(episodes), num_frames, num_dynamic),
            dtype=np.float32,
            compression=compression_arg,
        )

        if num_static:
            h5.create_dataset(
                "static_positions",
                shape=(len(episodes), num_frames, num_static, 2),
                dtype=np.float32,
                compression=compression_arg,
            )
            h5.create_dataset(
                "static_sizes",
                shape=(len(episodes), num_frames, num_static),
                dtype=np.float32,
                compression=compression_arg,
            )
            h5.create_dataset(
                "static_ids",
                shape=(len(episodes), num_frames, num_static),
                dtype=np.float32,
                compression=compression_arg,
            )

        for episode_index, episode_dir in enumerate(episodes):
            meta = _load_json(episode_dir / "metadata.json")
            if int(meta["num_frames"]) != num_frames:
                raise ValueError(
                    f"{episode_dir}: expected {num_frames} frames, "
                    f"got {meta['num_frames']}"
                )
            state = np.load(episode_dir / "state.npz")
            current_dynamic = np.where(state["is_dynamic"].astype(bool))[0]
            current_static = np.where(~state["is_dynamic"].astype(bool))[0]
            if not np.array_equal(current_dynamic, dynamic_indices):
                raise ValueError(
                    f"{episode_dir}: dynamic index layout differs from first episode"
                )
            frames = _read_video(episode_dir / "rgb.mp4")
            if frames.shape[:3] != (num_frames, image_size, image_size):
                raise ValueError(
                    f"{episode_dir}: expected video "
                    f"{(num_frames, image_size, image_size, 3)}, got {frames.shape}"
                )
            imgs[episode_index] = frames

            pos_px = _apply_transform(
                state["positions_2d"][:, dynamic_indices],
                image_size=image_size,
                world_size=world_size,
                transform=resolved_transform,
            )
            vel_px = state["velocities_2d"][:, dynamic_indices].astype(np.float32)
            vel_px *= float(image_size) / float(world_size)
            radius_px = (
                state["radii"][dynamic_indices].astype(np.float32)
                * float(image_size)
                / float(world_size)
            )
            diameter_px = 2.0 * radius_px

            positions[episode_index] = pos_px
            velocities[episode_index] = vel_px
            sizes[episode_index] = np.broadcast_to(
                diameter_px[None, :],
                (num_frames, num_dynamic),
            )
            ids[episode_index] = np.broadcast_to(
                (state["object_ids"][dynamic_indices].astype(np.float32) + 1.0)[None, :],
                (num_frames, num_dynamic),
            )
            in_camera[episode_index] = 1.0
            present[episode_index] = 1.0
            colors[episode_index] = np.broadcast_to(
                (state["colors"][dynamic_indices].astype(np.float32) / 255.0)[None],
                (num_frames, num_dynamic, 3),
            )
            masses[episode_index] = np.broadcast_to(
                state["mass"][dynamic_indices].astype(np.float32)[None],
                (num_frames, num_dynamic),
            )
            shapes[episode_index] = np.broadcast_to(
                state["shape_ids"][dynamic_indices].astype(np.float32)[None],
                (num_frames, num_dynamic),
            )
            layers[episode_index] = 0.0

            if num_static:
                static_pos_px = _apply_transform(
                    state["positions_2d"][:, current_static],
                    image_size=image_size,
                    world_size=world_size,
                    transform=resolved_transform,
                )
                static_radius_px = (
                    state["radii"][current_static].astype(np.float32)
                    * float(image_size)
                    / float(world_size)
                )
                h5["static_positions"][episode_index] = static_pos_px
                h5["static_sizes"][episode_index] = np.broadcast_to(
                    (2.0 * static_radius_px)[None],
                    (num_frames, num_static),
                )
                h5["static_ids"][episode_index] = np.broadcast_to(
                    (state["object_ids"][current_static].astype(np.float32) + 1.0)[None],
                    (num_frames, num_static),
                )

        h5.attrs["source_root"] = str(source_root)
        h5.attrs["split"] = split
        h5.attrs["image_size"] = int(image_size)
        h5.attrs["world_size"] = float(world_size)
        h5.attrs["coordinate_transform"] = resolved_transform
        h5.attrs["num_dynamic_objects"] = num_dynamic
        h5.attrs["num_static_objects"] = num_static

    return {
        "split": split,
        "output_file": str(output_file),
        "episodes": len(episodes),
        "frames_per_episode": num_frames,
        "num_dynamic_objects": num_dynamic,
        "num_static_objects": num_static,
        "coordinate_transform": resolved_transform,
        "coordinate_transform_scores_px": transform_scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/long_video_physics_v2v/data/datasets_64/stage2"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/data/stage2_balls_hdf5"
        ),
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--world-size", type=float, default=10.0)
    parser.add_argument(
        "--coordinate-transform",
        default="auto",
        choices=["auto", *sorted(TRANSFORMS)],
        help="World-to-image transform. 'auto' chooses using masks.npz centroids.",
    )
    parser.add_argument(
        "--compression",
        default="lzf",
        help="HDF5 compression filter: lzf, gzip, or none.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional smoke-test limit per split.",
    )
    args = parser.parse_args()

    summaries = []
    for split in args.splits:
        summaries.append(
            _write_split(
                source_root=args.source_root.expanduser().resolve(),
                output_root=args.output_root.expanduser().resolve(),
                split=split,
                image_size=args.image_size,
                world_size=args.world_size,
                coordinate_transform=args.coordinate_transform,
                compression=args.compression,
                max_episodes=args.max_episodes,
            )
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "conversion_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n")
    print(summary_path)


if __name__ == "__main__":
    main()
