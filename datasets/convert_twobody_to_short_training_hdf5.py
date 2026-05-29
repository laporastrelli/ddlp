#!/usr/bin/env python3
"""
Create a two-body HDF5 dataset with split-wise sequence lengths matched to a
reference dataset (e.g., three-body).

Default use case:
- Source: /data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5
- Reference: /data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5
- Output: /data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5_short_training

For each split (train/val/test), the script truncates the time axis (dim=1) of
all datasets in source HDF5 files to match the reference split time length.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Iterable, Tuple

import h5py


DEFAULT_SRC_ROOT = "/data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5"
DEFAULT_REF_ROOT = "/data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5"
DEFAULT_OUT_ROOT = "/data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5_short_training"
DEFAULT_SPLITS = ("train", "val", "test")
DEFAULT_KEYS = ("imgs", "positions", "sizes", "ids", "in_camera")


def _copy_attrs(src_obj, dst_obj) -> None:
    for k, v in src_obj.attrs.items():
        dst_obj.attrs[k] = v


def _safe_chunk_shape(
    desired_chunks: Tuple[int, ...], out_shape: Tuple[int, ...]
) -> Tuple[int, ...]:
    # Clip each chunk dim to output shape and ensure chunk dims are >= 1.
    clipped = tuple(max(1, min(int(c), int(s))) for c, s in zip(desired_chunks, out_shape))
    return clipped


def _pick_chunks(
    src_ds: h5py.Dataset, ref_ds: h5py.Dataset, out_shape: Tuple[int, ...]
) -> Tuple[int, ...]:
    # Prefer reference chunks if rank matches; fall back to source chunks.
    if ref_ds is not None and ref_ds.chunks is not None and len(ref_ds.chunks) == len(out_shape):
        return _safe_chunk_shape(ref_ds.chunks, out_shape)
    if src_ds.chunks is not None and len(src_ds.chunks) == len(out_shape):
        return _safe_chunk_shape(src_ds.chunks, out_shape)
    return None


def _iter_batches(n: int, batch_size: int) -> Iterable[Tuple[int, int]]:
    start = 0
    while start < n:
        end = min(start + batch_size, n)
        yield start, end
        start = end


def convert_split(
    src_path: Path,
    ref_path: Path,
    out_path: Path,
    keys: Iterable[str],
    batch_episodes: int = 64,
) -> None:
    with h5py.File(src_path, "r") as f_src, h5py.File(ref_path, "r") as f_ref:
        if "imgs" not in f_src or "imgs" not in f_ref:
            raise KeyError(f"'imgs' dataset missing in one of: {src_path}, {ref_path}")

        target_t = int(f_ref["imgs"].shape[1])
        src_t = int(f_src["imgs"].shape[1])
        if src_t < target_t:
            raise ValueError(
                f"Source split {src_path.name} has T={src_t}, smaller than target T={target_t}"
            )

        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        with h5py.File(tmp_path, "w") as f_out:
            _copy_attrs(f_src, f_out)

            for key in keys:
                if key not in f_src:
                    continue
                src_ds = f_src[key]
                ref_ds = f_ref[key] if key in f_ref else None

                src_shape = tuple(src_ds.shape)
                if len(src_shape) < 2:
                    raise ValueError(f"Dataset '{key}' in {src_path} has shape {src_shape}, expected rank>=2")
                if src_shape[1] < target_t:
                    raise ValueError(
                        f"Dataset '{key}' in {src_path} has time dim {src_shape[1]} < target {target_t}"
                    )

                out_shape = (src_shape[0], target_t, *src_shape[2:])
                chunks = _pick_chunks(src_ds, ref_ds, out_shape)

                dst_ds = f_out.create_dataset(
                    key,
                    shape=out_shape,
                    dtype=src_ds.dtype,
                    chunks=chunks,
                    compression=src_ds.compression,
                    compression_opts=src_ds.compression_opts,
                    shuffle=src_ds.shuffle,
                    fletcher32=src_ds.fletcher32,
                )
                _copy_attrs(src_ds, dst_ds)

                n_eps = out_shape[0]
                for start, end in _iter_batches(n_eps, batch_episodes):
                    dst_ds[start:end] = src_ds[start:end, :target_t, ...]

                print(
                    f"  {key:10s}: {src_shape} -> {out_shape}, "
                    f"chunks={dst_ds.chunks}, compression={dst_ds.compression}"
                )

        tmp_path.replace(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-root", default=DEFAULT_SRC_ROOT, help="Source two-body HDF5 root")
    parser.add_argument("--ref-root", default=DEFAULT_REF_ROOT, help="Reference HDF5 root for target split lengths")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT, help="Output HDF5 root")
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS), help="Splits to convert")
    parser.add_argument(
        "--keys",
        nargs="+",
        default=list(DEFAULT_KEYS),
        help="Dataset keys to convert (defaults to standard DDLP fields)",
    )
    parser.add_argument(
        "--batch-episodes",
        type=int,
        default=64,
        help="Episodes per copy batch (controls memory usage)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output split files",
    )
    args = parser.parse_args()

    src_root = Path(args.src_root)
    ref_root = Path(args.ref_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Source root   : {src_root}")
    print(f"Reference root: {ref_root}")
    print(f"Output root   : {out_root}")
    print(f"Splits        : {args.splits}")
    print()

    for split in args.splits:
        src_path = src_root / f"{split}.hdf5"
        ref_path = ref_root / f"{split}.hdf5"
        out_path = out_root / f"{split}.hdf5"

        if not src_path.exists():
            raise FileNotFoundError(f"Missing source split: {src_path}")
        if not ref_path.exists():
            raise FileNotFoundError(f"Missing reference split: {ref_path}")
        if out_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output split exists: {out_path}. Re-run with --overwrite to replace it."
            )

        print(f"[{split}] {src_path.name} -> {out_path.name}")
        convert_split(
            src_path=src_path,
            ref_path=ref_path,
            out_path=out_path,
            keys=args.keys,
            batch_episodes=args.batch_episodes,
        )
        print()

    print("Done.")


if __name__ == "__main__":
    main()
