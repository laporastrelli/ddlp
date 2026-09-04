#!/usr/bin/env python3
"""Check OBJ3D split layout, frame names, and representative PNG files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def episode_directories(split_dir: Path) -> list[Path]:
    episodes = [
        path for path in split_dir.iterdir() if path.is_dir() and path.name.isdigit()
    ]
    return sorted(episodes, key=lambda path: int(path.name))


def validate(root: Path, decode_all: bool) -> dict:
    summary = {"root": str(root.resolve()), "splits": {}}
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            raise AssertionError(f"missing split directory: {split_dir}")
        episodes = episode_directories(split_dir)
        if not episodes:
            raise AssertionError(f"no numeric episode directories in {split_dir}")

        split_frame_start = None
        for episode in episodes:
            paths = list(episode.glob("test_*.png"))
            indices = sorted(
                int(path.stem.partition("_")[-1]) for path in paths
            )
            frame_start = indices[0] if indices else None
            expected = (
                list(range(frame_start, frame_start + 100))
                if frame_start in (0, 1)
                else []
            )
            if indices != expected:
                raise AssertionError(
                    f"{episode}: expected exactly 100 consecutive frames "
                    "using either zero- or one-based indexing; "
                    f"found first={indices[:5]}, last={indices[-5:]}"
                )
            if split_frame_start is None:
                split_frame_start = frame_start
            elif frame_start != split_frame_start:
                raise AssertionError(
                    f"{episode}: inconsistent frame indexing; "
                    f"expected start {split_frame_start}, found {frame_start}"
                )

        selected = episodes if decode_all else sorted(
            {episodes[0], episodes[len(episodes) // 2], episodes[-1]},
            key=lambda path: int(path.name),
        )
        decoded = 0
        for episode in selected:
            decode_indices = (
                range(split_frame_start, split_frame_start + 100)
                if decode_all
                else (
                    split_frame_start,
                    split_frame_start + 49,
                    split_frame_start + 99,
                )
            )
            for index in decode_indices:
                path = episode / f"test_{index}.png"
                with Image.open(path) as image:
                    image.load()
                    if image.size != (128, 128):
                        raise AssertionError(
                            f"{path}: image size {image.size}, expected (128, 128)"
                        )
                decoded += 1

        summary["splits"][split] = {
            "episodes": len(episodes),
            "frames": len(episodes) * 100,
            "frame_index_start": split_frame_start,
            "decoded_images": decoded,
        }

    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path("/vol/bitbucket/lr4617/datasets/OBJ3D"),
    )
    parser.add_argument("--decode-all", action="store_true")
    args = parser.parse_args()
    validate(args.root.expanduser().resolve(), args.decode_all)


if __name__ == "__main__":
    main()
