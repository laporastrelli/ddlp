#!/usr/bin/env python3
"""Stage-0 helper to generate translation-diagnostic HDF5 datasets."""

import argparse
import shlex
import subprocess
from typing import List


def _build_twobody_cmd(args: argparse.Namespace) -> List[str]:
    cmd = [
        args.python,
        "/data2/users/lr4617/data_scripts/create_video_dataset_ddlp_df.py",
        "--mode",
        "create_shifted_hdf5_from_world",
        "--source_world_h5",
        args.twobody_source_world_h5,
        "--match_template_root",
        args.twobody_template_root,
        "--shifted_output_root",
        args.twobody_output_root,
        "--splits",
        *args.splits,
        "--deltas_px",
        args.deltas_px,
        "--fixed_radius_px",
        str(args.twobody_radius_px),
        "--position_tolerance_px",
        str(args.position_tolerance_px),
        "--template_image_mae_tol",
        str(args.template_image_mae_tol),
        "--template_image_max_tol",
        str(args.template_image_max_tol),
    ]
    if args.common_safe:
        cmd.append("--common_safe")
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def _build_threebody_cmd(args: argparse.Namespace) -> List[str]:
    cmd = [
        args.python,
        "/data2/users/lr4617/data_scripts/diffusion_forcing/create_video_three_body_filter.py",
        "--mode",
        "create_shifted_hdf5_from_world",
        "--source_world_h5",
        args.threebody_source_world_h5,
        "--match_template_root",
        args.threebody_template_root,
        "--shifted_output_root",
        args.threebody_output_root,
        "--splits",
        *args.splits,
        "--deltas_px",
        args.deltas_px,
        "--fixed_radius_px",
        str(args.threebody_radius_px),
        "--global_bounds_json",
        args.threebody_global_bounds_json,
        "--position_tolerance_px",
        str(args.position_tolerance_px),
        "--template_image_mae_tol",
        str(args.template_image_mae_tol),
        "--template_image_max_tol",
        str(args.template_image_max_tol),
    ]
    if args.common_safe:
        cmd.append("--common_safe")
    if args.overwrite:
        cmd.append("--overwrite")
    return cmd


def _run_or_print(cmd: List[str], dry_run: bool) -> None:
    print("\n$ " + " ".join(shlex.quote(c) for c in cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--system",
        choices=["twobody", "threebody", "both"],
        default="both",
        help="Which diagnostic dataset(s) to generate",
    )
    parser.add_argument(
        "--python",
        default="python3",
        help="Python executable used to launch source dataset scripts",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to generate",
    )
    parser.add_argument(
        "--deltas_px",
        default="0,0;1,0;0,1;2,0;0,2;4,0;0,4;8,0;0,8;4,4;-4,0;0,-4",
        help="Semicolon-separated list of shifts in pixels",
    )
    parser.add_argument(
        "--common_safe",
        action="store_true",
        help="Use common-safe intersection across all deltas",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output roots",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only print commands",
    )
    parser.add_argument("--position_tolerance_px", type=float, default=1e-3)
    parser.add_argument("--template_image_mae_tol", type=float, default=0.5)
    parser.add_argument("--template_image_max_tol", type=float, default=3.0)

    # Two-body defaults.
    parser.add_argument(
        "--twobody_source_world_h5",
        default=(
            "/data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5/"
            "circ_2body_training_TRUE_WORLD.h5.1"
        ),
    )
    parser.add_argument(
        "--twobody_template_root",
        default="/data2/users/lr4617/data_twobody_video/two_body_unified_BIG_hdf5_short_training",
    )
    parser.add_argument(
        "--twobody_output_root",
        default="/data2/users/lr4617/data_translation_diagnostics/twobody_world_shift",
    )
    parser.add_argument("--twobody_radius_px", type=int, default=5)

    # Three-body defaults.
    parser.add_argument(
        "--threebody_source_world_h5",
        default=(
            "/data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5/"
            "circ_3body_training_TRUE_WORLD.h5.1"
        ),
    )
    parser.add_argument(
        "--threebody_template_root",
        default="/data2/users/lr4617/data_threebody_video/three_body_unified_BIG_radius_3_hdf5",
    )
    parser.add_argument(
        "--threebody_output_root",
        default="/data2/users/lr4617/data_translation_diagnostics/threebody_world_shift",
    )
    parser.add_argument(
        "--threebody_global_bounds_json",
        default="/data2/users/lr4617/data_scripts/diffusion_forcing/three_body_filter_radius_report.json",
    )
    parser.add_argument("--threebody_radius_px", type=int, default=3)

    args = parser.parse_args()

    if args.system in ("twobody", "both"):
        _run_or_print(_build_twobody_cmd(args), dry_run=args.dry_run)
    if args.system in ("threebody", "both"):
        _run_or_print(_build_threebody_cmd(args), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
