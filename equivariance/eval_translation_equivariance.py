#!/usr/bin/env python3
"""Evaluate translation-shift consistency from Stage-0 shifted HDF5 roots."""

import argparse
import json
import os
from typing import Dict, List, Tuple

import h5py
import numpy as np

REQUIRED_STAGE0_SPLITS = ("train", "val", "test")
REQUIRED_HDF5_KEYS = ("imgs", "positions", "in_camera", "sizes", "ids")


def _parse_delta_from_label(label: str) -> Tuple[int, int]:
    # Expected format: dx+004_dy-002
    left, right = label.split("_")
    dx = int(left.replace("dx", ""))
    dy = int(right.replace("dy", ""))
    return dx, dy


def _compute_shift_error(
    zero_positions: np.ndarray,
    zero_source_indices: List[int],
    delta_positions: np.ndarray,
    delta_source_indices: List[int],
    expected_shift_xy: np.ndarray,
) -> Dict[str, float]:
    zero_src_to_row = {int(src): i for i, src in enumerate(zero_source_indices)}
    max_abs_err = 0.0
    mean_abs_err_acc = 0.0
    count = 0
    for row_d, src_idx in enumerate(delta_source_indices):
        row_0 = zero_src_to_row.get(int(src_idx))
        if row_0 is None:
            continue
        diff = delta_positions[row_d] - zero_positions[row_0]
        err = np.abs(diff - expected_shift_xy)
        max_abs_err = max(max_abs_err, float(err.max()))
        mean_abs_err_acc += float(err.mean())
        count += 1
    mean_abs_err = mean_abs_err_acc / max(1, count)
    return {
        "num_shared_rows": int(count),
        "max_abs_error_px": float(max_abs_err),
        "mean_abs_error_px": float(mean_abs_err),
    }


def _validate_stage0_contract(
    translation_root: str,
    meta: Dict,
    zero_label: str,
) -> Dict:
    violations: List[str] = []
    contract = {
        "required_splits": list(REQUIRED_STAGE0_SPLITS),
        "metadata_splits": list(meta.get("splits", [])),
        "common_safe": meta.get("common_safe", None),
        "ok": True,
        "violations": [],
    }

    metadata_splits = set(contract["metadata_splits"])
    missing_splits = [s for s in REQUIRED_STAGE0_SPLITS if s not in metadata_splits]
    if missing_splits:
        violations.append(
            "metadata.splits missing required Stage-0 split(s): "
            + ", ".join(missing_splits)
        )

    if meta.get("common_safe", None) is not True:
        violations.append(
            f"metadata.common_safe must be true for Stage-0 contract; got {meta.get('common_safe', None)!r}"
        )

    safe_all = meta.get("safe_source_indices", {})
    for split_name in REQUIRED_STAGE0_SPLITS:
        if split_name not in safe_all:
            violations.append(f"safe_source_indices missing split '{split_name}'")
            continue
        split_safe = safe_all[split_name]
        if zero_label not in split_safe:
            violations.append(
                f"safe_source_indices['{split_name}'] missing zero label '{zero_label}'"
            )
            continue

        zero_indices = [int(v) for v in split_safe[zero_label]]
        if meta.get("common_safe", None) is True:
            for delta_label, delta_indices in split_safe.items():
                delta_indices_int = [int(v) for v in delta_indices]
                if delta_indices_int != zero_indices:
                    violations.append(
                        f"common_safe=true violated for split='{split_name}', delta='{delta_label}': "
                        "safe_source_indices differ from zero-shift safe_source_indices"
                    )

        for delta_label, delta_indices in split_safe.items():
            delta_path = os.path.join(translation_root, delta_label, f"{split_name}.hdf5")
            if not os.path.exists(delta_path):
                violations.append(f"missing HDF5 file: {delta_path}")
                continue
            with h5py.File(delta_path, "r") as fd:
                for key in REQUIRED_HDF5_KEYS:
                    if key not in fd:
                        violations.append(f"{delta_path} missing required dataset '{key}'")
                if "imgs" in fd:
                    n_rows = int(fd["imgs"].shape[0])
                    expected_rows = int(len(delta_indices))
                    if n_rows != expected_rows:
                        violations.append(
                            f"{delta_path}: rows={n_rows} but safe_source_indices has {expected_rows}"
                        )

    contract["violations"] = violations
    contract["ok"] = len(violations) == 0
    return contract


def _evaluate_zero_shift_template_reproduction(
    translation_root: str,
    meta: Dict,
    zero_label: str,
    splits: List[str],
    chunk_size: int = 8,
) -> Dict:
    report = {
        "enabled": False,
        "match_template_root": meta.get("match_template_root", None),
        "splits": {},
    }

    template_root = meta.get("match_template_root", None)
    if template_root is None:
        report["error"] = "metadata has no match_template_root"
        return report
    if not os.path.isdir(template_root):
        report["error"] = f"match_template_root does not exist: {template_root}"
        return report

    safe_all = meta.get("safe_source_indices", {})
    report["enabled"] = True

    for split_name in splits:
        split_report: Dict[str, float] = {}
        report["splits"][split_name] = split_report
        split_safe = safe_all.get(split_name, {})
        if zero_label not in split_safe:
            split_report["error"] = f"missing safe_source_indices for {split_name}/{zero_label}"
            continue

        zero_path = os.path.join(translation_root, zero_label, f"{split_name}.hdf5")
        template_path = os.path.join(template_root, f"{split_name}.hdf5")
        if not os.path.exists(zero_path):
            split_report["error"] = f"missing zero-shift file: {zero_path}"
            continue
        if not os.path.exists(template_path):
            split_report["error"] = f"missing template split file: {template_path}"
            continue

        safe_src = [int(v) for v in split_safe[zero_label]]
        max_position_abs_error_px = 0.0
        mean_position_abs_error_acc = 0.0
        mean_position_abs_error_count = 0
        image_abs_sum = 0.0
        image_numel = 0
        image_max_abs_0_255 = 0.0
        compared_rows = 0

        with h5py.File(zero_path, "r") as f0, h5py.File(template_path, "r") as ft:
            if "imgs" not in f0 or "positions" not in f0:
                split_report["error"] = f"{zero_path} missing imgs/positions"
                continue
            if "imgs" not in ft or "positions" not in ft:
                split_report["error"] = f"{template_path} missing imgs/positions"
                continue

            n_zero = int(f0["imgs"].shape[0])
            n_template = int(ft["imgs"].shape[0])
            n_safe = int(len(safe_src))
            n_shared = min(n_zero, n_safe)

            valid_pairs = []
            invalid_safe_source_indices = 0
            for row_out in range(n_shared):
                src_idx = safe_src[row_out]
                if 0 <= src_idx < n_template:
                    valid_pairs.append((row_out, src_idx))
                else:
                    invalid_safe_source_indices += 1

            for chunk_start in range(0, len(valid_pairs), max(1, int(chunk_size))):
                chunk = valid_pairs[chunk_start : chunk_start + max(1, int(chunk_size))]
                out_rows = np.asarray([r for r, _ in chunk], dtype=np.int64)
                src_rows = np.asarray([s for _, s in chunk], dtype=np.int64)

                zero_imgs = f0["imgs"][out_rows].astype(np.int16, copy=False)
                tpl_imgs = ft["imgs"][src_rows].astype(np.int16, copy=False)
                img_abs = np.abs(zero_imgs - tpl_imgs)
                image_abs_sum += float(np.sum(img_abs, dtype=np.float64))
                image_numel += int(img_abs.size)
                if img_abs.size > 0:
                    image_max_abs_0_255 = max(image_max_abs_0_255, float(np.max(img_abs)))

                zero_pos = f0["positions"][out_rows]
                tpl_pos = ft["positions"][src_rows]
                pos_abs = np.abs(zero_pos - tpl_pos)
                if pos_abs.size > 0:
                    max_position_abs_error_px = max(
                        max_position_abs_error_px, float(np.max(pos_abs))
                    )
                    mean_position_abs_error_acc += float(np.mean(pos_abs))
                    mean_position_abs_error_count += 1

                compared_rows += int(len(chunk))

            split_report["num_rows_zero_shift_dataset"] = int(n_zero)
            split_report["num_rows_template_dataset"] = int(n_template)
            split_report["num_rows_safe_zero_mapping"] = int(n_safe)
            split_report["num_rows_compared"] = int(compared_rows)
            split_report["num_invalid_safe_source_indices"] = int(
                invalid_safe_source_indices
            )
            split_report["num_unpaired_zero_rows"] = int(max(0, n_zero - n_shared))
            split_report["num_unpaired_safe_rows"] = int(max(0, n_safe - n_shared))
            split_report["max_position_abs_error_px"] = float(max_position_abs_error_px)
            split_report["mean_position_abs_error_px"] = float(
                mean_position_abs_error_acc / max(1, mean_position_abs_error_count)
            )
            split_report["image_mae_abs_0_255"] = float(image_abs_sum / max(1, image_numel))
            split_report["image_max_abs_0_255"] = float(image_max_abs_0_255)

    return report


def evaluate_translation_root(
    translation_root: str,
    metadata_path: str,
) -> Dict:
    with open(metadata_path, "r") as f:
        meta = json.load(f)

    zero_label = None
    for delta in meta["deltas_px"]:
        if delta == [0, 0]:
            dx, dy = delta
            zero_label = f"dx{dx:+04d}_dy{dy:+04d}"
            break
    if zero_label is None:
        raise RuntimeError("Metadata is missing zero-shift delta [0, 0].")

    contract_report = _validate_stage0_contract(
        translation_root=translation_root,
        meta=meta,
        zero_label=zero_label,
    )
    if not contract_report["ok"]:
        raise RuntimeError(
            "Stage-0 contract validation failed:\n- "
            + "\n- ".join(contract_report["violations"])
        )

    report = {
        "translation_root": translation_root,
        "metadata_path": metadata_path,
        "stage0_contract": contract_report,
        "zero_shift_template_reproduction": _evaluate_zero_shift_template_reproduction(
            translation_root=translation_root,
            meta=meta,
            zero_label=zero_label,
            splits=list(REQUIRED_STAGE0_SPLITS),
        ),
        "splits": {},
    }

    for split_name in REQUIRED_STAGE0_SPLITS:
        split_safe = meta["safe_source_indices"][split_name]
        zero_path = os.path.join(translation_root, zero_label, f"{split_name}.hdf5")
        if not os.path.exists(zero_path):
            raise FileNotFoundError(zero_path)

        with h5py.File(zero_path, "r") as f0:
            zero_positions = f0["positions"][...]
            zero_in_camera = f0["in_camera"][...]
            zero_sizes = f0["sizes"][...]
            zero_ids = f0["ids"][...]

        split_report = {}
        for delta_label, delta_indices in split_safe.items():
            delta_path = os.path.join(translation_root, delta_label, f"{split_name}.hdf5")
            if not os.path.exists(delta_path):
                raise FileNotFoundError(delta_path)
            with h5py.File(delta_path, "r") as fd:
                positions = fd["positions"][...]
                in_camera = fd["in_camera"][...]
                sizes = fd["sizes"][...]
                ids = fd["ids"][...]

            dx, dy = _parse_delta_from_label(delta_label)
            shift_metrics = _compute_shift_error(
                zero_positions=zero_positions,
                zero_source_indices=split_safe[zero_label],
                delta_positions=positions,
                delta_source_indices=delta_indices,
                expected_shift_xy=np.array([dx, dy], dtype=np.float64),
            )

            size_match = True
            id_match = True
            in_camera_match = True
            in_camera_binary_01 = bool(
                np.logical_or(np.isclose(in_camera, 0.0), np.isclose(in_camera, 1.0)).all()
            )
            if delta_label != zero_label:
                zero_map = {int(src): i for i, src in enumerate(split_safe[zero_label])}
                for row_d, src_idx in enumerate(delta_indices):
                    row_0 = zero_map.get(int(src_idx))
                    if row_0 is None:
                        continue
                    if not np.array_equal(sizes[row_d], zero_sizes[row_0]):
                        size_match = False
                        break
                    if not np.array_equal(ids[row_d], zero_ids[row_0]):
                        id_match = False
                        break
                    if not np.array_equal(in_camera[row_d], zero_in_camera[row_0]):
                        in_camera_match = False
                        break

            split_report[delta_label] = {
                "num_rows": int(len(delta_indices)),
                "size_match_with_zero": bool(size_match),
                "id_match_with_zero": bool(id_match),
                "in_camera_match_with_zero": bool(in_camera_match),
                "in_camera_binary_01": bool(in_camera_binary_01),
                **shift_metrics,
            }

        report["splits"][split_name] = split_report

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--translation_root",
        required=True,
        help="Root containing dx±NNN_dy±NNN subfolders and translation_metadata.json",
    )
    parser.add_argument(
        "--metadata",
        default=None,
        help="Optional explicit metadata path (defaults to translation_root/translation_metadata.json)",
    )
    parser.add_argument(
        "--output_json",
        default=None,
        help="Optional output path for full evaluation JSON report",
    )
    args = parser.parse_args()

    metadata_path = args.metadata or os.path.join(
        args.translation_root, "translation_metadata.json"
    )
    report = evaluate_translation_root(
        translation_root=args.translation_root,
        metadata_path=metadata_path,
    )

    print("=" * 80)
    print("TRANSLATION EQUIVARIANCE SUMMARY")
    print("=" * 80)

    contract = report.get("stage0_contract", {})
    print(
        "Stage-0 contract: "
        f"ok={contract.get('ok', False)} "
        f"common_safe={contract.get('common_safe', None)} "
        f"splits={contract.get('metadata_splits', [])}"
    )

    zr = report.get("zero_shift_template_reproduction", {})
    print("Zero-shift template reproduction:")
    if zr.get("enabled", False):
        for split_name in REQUIRED_STAGE0_SPLITS:
            srep = zr.get("splits", {}).get(split_name, {})
            if "error" in srep:
                print(f"  {split_name}: ERROR: {srep['error']}")
                continue
            print(
                f"  {split_name}: rows={srep['num_rows_compared']} "
                f"pos_max={srep['max_position_abs_error_px']:.6e}px "
                f"img_mae={srep['image_mae_abs_0_255']:.6e} "
                f"img_max={srep['image_max_abs_0_255']:.6f}"
            )
    else:
        print(f"  disabled: {zr.get('error', 'unknown reason')}")

    for split_name, split_report in report["splits"].items():
        print(f"\n[{split_name}]")
        for delta_label, stats in split_report.items():
            print(
                f"  {delta_label:16s} rows={stats['num_rows']:5d} "
                f"shared={stats['num_shared_rows']:5d} "
                f"max_err={stats['max_abs_error_px']:.6f}px "
                f"mean_err={stats['mean_abs_error_px']:.6f}px "
                f"sizes_ok={stats['size_match_with_zero']} ids_ok={stats['id_match_with_zero']} "
                f"in_camera_ok={stats['in_camera_match_with_zero']} "
                f"in_camera_binary01={stats['in_camera_binary_01']}"
            )

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved full report to: {args.output_json}")


if __name__ == "__main__":
    main()
