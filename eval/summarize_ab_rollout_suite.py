#!/usr/bin/env python3
"""Summarize A/B rollout evaluations across checkpoint/training variants."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


DEFAULT_EVALS = [
    ("stage1_last", "rollout_eval"),
    ("stage1_best_lpips", "rollout_eval_best_lpips"),
    ("stage2_frame_from_last_best", "rollout_eval_stage2_frame_from_last_best"),
    ("stage2_frame_from_last_last", "rollout_eval_stage2_frame_from_last_last"),
    ("stage2_latent_from_last_best", "rollout_eval_stage2_latent_from_last_best"),
    ("stage2_latent_from_last_last", "rollout_eval_stage2_latent_from_last_last"),
    (
        "stage2_frame_from_best_lpips_best",
        "rollout_eval_stage2_frame_from_best_lpips_best",
    ),
    (
        "stage2_frame_from_best_lpips_last",
        "rollout_eval_stage2_frame_from_best_lpips_last",
    ),
    (
        "stage2_latent_from_best_lpips_best",
        "rollout_eval_stage2_latent_from_best_lpips_best",
    ),
    (
        "stage2_latent_from_best_lpips_last",
        "rollout_eval_stage2_latent_from_best_lpips_last",
    ),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls"
        ),
    )
    parser.add_argument("--cells", nargs="+", default=["A", "B"])
    parser.add_argument(
        "--eval",
        dest="evals",
        action="append",
        default=[],
        help=(
            "Evaluation entry as label=relative_or_absolute_dir. "
            "Can be repeated. Defaults to the standard A/B suite."
        ),
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=None,
        help="Output prefix without extension. Defaults to <root>/rollout_eval_suite_summary.",
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Fail if any default/requested evaluation directory is missing.",
    )
    return parser.parse_args()


def _read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    try:
        value = float(value)
    except Exception:
        return str(value)
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def _entry_path(root, raw_path):
    path = Path(raw_path)
    return path if path.is_absolute() else root / path


def _parse_entries(root, requested):
    if requested:
        entries = []
        for item in requested:
            if "=" not in item:
                raise ValueError(f"--eval must have form label=path, got {item!r}")
            label, raw_path = item.split("=", 1)
            entries.append((label, _entry_path(root, raw_path)))
        return entries
    return [(label, root / rel_path) for label, rel_path in DEFAULT_EVALS]


def _flatten_summary(label, cell, summary):
    frame = summary.get("frame", {})
    state = summary.get("supervised_state", {})
    physics = summary.get("physics_unsupervised", {})
    slot = summary.get("slot_selection", {})
    oracle = slot.get("oracle_upper_bound", {})
    metadata = summary.get("metadata", {})
    return {
        "variant": label,
        "cell": cell,
        "checkpoint": metadata.get("checkpoint", ""),
        "checkpoint_epoch": metadata.get("checkpoint_epoch", ""),
        "pred_mse": frame.get("mean_mse_prediction"),
        "final_mse": frame.get("final_mse"),
        "pred_psnr": frame.get("mean_psnr_prediction"),
        "pred_ssim": frame.get("mean_ssim_prediction"),
        "pred_lpips": frame.get("mean_lpips_prediction"),
        "pos_de_px": state.get("position_de_mean"),
        "fde_px": state.get("fde"),
        "velocity_mse": state.get("velocity_mse_mean"),
        "coverage_6px": state.get("all_object_coverage_6px"),
        "missing_6px": state.get("missing_object_rate_6px"),
        "free_momentum_drift": physics.get("free_flight_momentum_step_drift"),
        "free_kinetic_drift": physics.get("free_flight_kinetic_step_drift"),
        "free_acceleration": physics.get("free_flight_acceleration_norm"),
        "off_contact_impulse": physics.get("off_contact_impulse_ratio"),
        "overlap_rate": physics.get("overlap_rate"),
        "oracle_all3_6px": oracle.get("oracle_best3_all3_6px"),
        "oracle_mean_err_px": oracle.get("oracle_best3_mean_error_px"),
    }


def _float_or_nan(value):
    try:
        return float(value)
    except Exception:
        return math.nan


def _delta_rows(rows, cells):
    by_variant = {}
    for row in rows:
        by_variant.setdefault(row["variant"], {})[row["cell"]] = row
    deltas = []
    if len(cells) < 2:
        return deltas
    a, b = cells[0], cells[1]
    metrics = [
        "pred_mse",
        "pred_lpips",
        "pos_de_px",
        "fde_px",
        "velocity_mse",
        "free_momentum_drift",
        "free_kinetic_drift",
        "off_contact_impulse",
        "coverage_6px",
    ]
    for variant, cell_rows in by_variant.items():
        if a not in cell_rows or b not in cell_rows:
            continue
        out = {"variant": variant, "comparison": f"{b}-{a}"}
        for metric in metrics:
            bv = _float_or_nan(cell_rows[b].get(metric))
            av = _float_or_nan(cell_rows[a].get(metric))
            out[f"{metric}_delta"] = bv - av
            if not math.isnan(av) and abs(av) > 1.0e-12:
                out[f"{metric}_relative_delta"] = (bv - av) / abs(av)
            else:
                out[f"{metric}_relative_delta"] = math.nan
        deltas.append(out)
    return deltas


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    args = parse_args()
    root = args.root.resolve()
    output_prefix = (
        args.output_prefix.resolve()
        if args.output_prefix is not None
        else root / "rollout_eval_suite_summary"
    )
    entries = _parse_entries(root, args.evals)
    rows = []
    missing = []
    for label, eval_dir in entries:
        if not eval_dir.is_dir():
            missing.append((label, eval_dir))
            continue
        for cell in args.cells:
            summary_path = eval_dir / cell / "rollout_eval_summary.json"
            if not summary_path.is_file():
                missing.append((f"{label}:{cell}", summary_path))
                continue
            rows.append(_flatten_summary(label, cell, _read_json(summary_path)))

    if missing and args.require_all:
        details = "\n".join(f"{label}: {path}" for label, path in missing)
        raise FileNotFoundError(f"Missing evaluation outputs:\n{details}")

    delta_rows = _delta_rows(rows, args.cells)
    _write_csv(output_prefix.with_suffix(".csv"), rows)
    _write_csv(
        output_prefix.with_name(output_prefix.name + "_deltas").with_suffix(".csv"),
        delta_rows,
    )

    md = []
    md.append("# A/B rollout evaluation suite summary\n")
    if missing:
        md.append("## Missing/skipped evaluations\n")
        for label, path in missing:
            md.append(f"- `{label}`: `{path}`")
        md.append("")

    md.append("## Per-cell headline metrics\n")
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                str(row["variant"]),
                str(row["cell"]),
                _fmt(row["pred_mse"], 6),
                _fmt(row["pred_lpips"], 4),
                _fmt(row["pos_de_px"], 3),
                _fmt(row["fde_px"], 3),
                _fmt(row["velocity_mse"], 4),
                _fmt(row["free_momentum_drift"], 4),
                _fmt(row["free_kinetic_drift"], 4),
                _fmt(row["coverage_6px"], 3),
            ]
        )
    md.append(
        _markdown_table(
            [
                "variant",
                "cell",
                "pred MSE",
                "pred LPIPS",
                "pos DE px",
                "FDE px",
                "vel MSE",
                "free mom drift",
                "free KE drift",
                "coverage 6px",
            ],
            table_rows,
        )
    )

    if delta_rows:
        md.append("\n## B minus A deltas\n")
        delta_table = []
        for row in delta_rows:
            delta_table.append(
                [
                    str(row["variant"]),
                    _fmt(row["pred_mse_delta"], 6),
                    _fmt(100.0 * row["pred_mse_relative_delta"], 1) + "%",
                    _fmt(row["pred_lpips_delta"], 4),
                    _fmt(row["pos_de_px_delta"], 3),
                    _fmt(row["velocity_mse_delta"], 4),
                    _fmt(row["free_momentum_drift_delta"], 4),
                    _fmt(row["coverage_6px_delta"], 3),
                ]
            )
        md.append(
            _markdown_table(
                [
                    "variant",
                    "Δ MSE",
                    "rel Δ MSE",
                    "Δ LPIPS",
                    "Δ pos DE",
                    "Δ vel MSE",
                    "Δ free mom drift",
                    "Δ coverage 6px",
                ],
                delta_table,
            )
        )
        md.append(
            "\nFor error metrics, negative B-A is better for B. "
            "For coverage, positive B-A is better for B.\n"
        )

    md.append("## Output files\n")
    md.append(f"- `{output_prefix.with_suffix('.csv')}`")
    md.append(
        f"- `{output_prefix.with_name(output_prefix.name + '_deltas').with_suffix('.csv')}`"
    )

    output_prefix.with_suffix(".md").write_text("\n".join(md) + "\n")
    print(f"Wrote {output_prefix.with_suffix('.md')}")
    print(f"Wrote {output_prefix.with_suffix('.csv')}")
    print(
        "Wrote "
        f"{output_prefix.with_name(output_prefix.name + '_deltas').with_suffix('.csv')}"
    )


if __name__ == "__main__":
    main()
