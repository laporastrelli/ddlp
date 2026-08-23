#!/usr/bin/env python3
"""Rank A/B rollout-finetuned checkpoints and augment the Stage-1 comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    f"/tmp/matplotlib-{os.environ.get('USER', 'ddlp')}",
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_RUN_ROOT = Path(
    "/data2/users/lr4617/ddlp_minimal_equivariant/outputs/matrix_a_g/balls"
)

SCORE_METRICS = [
    ("pred_mse", ("frame", "mean_mse_prediction"), 1.0, 6),
    ("pred_lpips", ("frame", "mean_lpips_prediction"), 1.0, 4),
    ("pos_de_px", ("supervised_state", "position_de_mean"), 1.0, 3),
    ("fde_px", ("supervised_state", "fde"), 0.5, 3),
    ("velocity_mse", ("supervised_state", "velocity_mse_mean"), 0.5, 4),
]

REPORT_METRICS = [
    *SCORE_METRICS,
    ("final_mse", ("frame", "final_mse"), 0.0, 6),
    ("final_lpips", ("frame", "final_lpips"), 0.0, 4),
    ("coverage_6px", ("supervised_state", "all_object_coverage_6px"), 0.0, 3),
    ("missing_6px", ("supervised_state", "missing_object_rate_6px"), 0.0, 3),
    (
        "free_momentum_drift",
        ("physics_unsupervised", "free_flight_momentum_step_drift"),
        0.0,
        4,
    ),
    (
        "free_kinetic_drift",
        ("physics_unsupervised", "free_flight_kinetic_step_drift"),
        0.0,
        4,
    ),
    (
        "free_acceleration",
        ("physics_unsupervised", "free_flight_acceleration_norm"),
        0.0,
        4,
    ),
    (
        "off_contact_impulse",
        ("physics_unsupervised", "off_contact_impulse_ratio"),
        0.0,
        4,
    ),
    ("overlap_rate", ("physics_unsupervised", "overlap_rate"), 0.0, 4),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--sweep-root",
        type=Path,
        default=DEFAULT_RUN_ROOT / "rollout_eval_finetune_sweep",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=DEFAULT_RUN_ROOT / "rollout_eval_best_lpips",
    )
    parser.add_argument("--cells", nargs="+", default=["A", "B"])
    parser.add_argument("--output-prefix", type=Path, default=None)
    parser.add_argument("--augment-dir", type=Path, default=None)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--copy-best",
        action="store_true",
        help="Copy selected best eval directories instead of symlinking them.",
    )
    parser.add_argument(
        "--overwrite-augment",
        action="store_true",
        help="Replace existing A_finetuned_best/B_finetuned_best outputs.",
    )
    return parser.parse_args()


def _read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _nested(payload: dict, keys: tuple[str, ...]):
    current = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _float_or_nan(value):
    try:
        out = float(value)
    except Exception:
        return math.nan
    return out


def _finite(value) -> bool:
    return math.isfinite(_float_or_nan(value))


def _fmt(value, digits=4):
    value = _float_or_nan(value)
    if math.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _load_baselines(baseline_dir: Path, cells: list[str]) -> dict[str, dict]:
    baselines = {}
    for cell in cells:
        path = baseline_dir / cell / "rollout_eval_summary.json"
        if path.is_file():
            baselines[cell] = _read_json(path)
    return baselines


def _metric_values(summary: dict) -> dict:
    out = {}
    for name, keys, _weight, _digits in REPORT_METRICS:
        out[name] = _nested(summary, keys)
    return out


def _score_row(row: dict, baseline_metrics: dict) -> tuple[bool, float, list[str]]:
    weighted = 0.0
    total_weight = 0.0
    problems = []
    for name, _keys, weight, _digits in SCORE_METRICS:
        candidate = _float_or_nan(row.get(name))
        baseline = _float_or_nan(baseline_metrics.get(name))
        if weight <= 0:
            continue
        if not math.isfinite(candidate):
            problems.append(f"{name}=nonfinite")
            continue
        if not math.isfinite(baseline) or abs(baseline) <= 1.0e-12:
            problems.append(f"{name}=no_baseline")
            continue
        ratio = candidate / baseline
        row[f"{name}_delta"] = candidate - baseline
        row[f"{name}_ratio_vs_stage1"] = ratio
        weighted += weight * ratio
        total_weight += weight
    if problems or total_weight <= 0:
        return False, math.nan, problems
    return True, weighted / total_weight, problems


def _baseline_row(cell: str, summary: dict, baseline_dir: Path) -> dict:
    metadata = summary.get("metadata", {})
    row = {
        "source_type": "stage1_best_lpips",
        "rank": "",
        "rankable": True,
        "cell": cell,
        "label": f"{cell}__stage1_best_lpips",
        "stage": "stage1",
        "checkpoint_name": Path(metadata.get("checkpoint", "")).name,
        "checkpoint_path": metadata.get("checkpoint", ""),
        "checkpoint_epoch": metadata.get("checkpoint_epoch", ""),
        "output_dir": str((baseline_dir / cell).resolve()),
        "summary_path": str((baseline_dir / cell / "rollout_eval_summary.json").resolve()),
        "loss_family": "stage1",
        "source_checkpoint": "",
        "checkpoint_horizon": "",
        "checkpoint_kind": "best_lpips",
        "weighted_score_vs_stage1": 1.0,
        "score_improvement_vs_stage1": 0.0,
        "rank_notes": "",
    }
    row.update(_metric_values(summary))
    for name, _keys, _weight, _digits in SCORE_METRICS:
        row[f"{name}_delta"] = 0.0
        row[f"{name}_ratio_vs_stage1"] = 1.0
    return row


def _candidate_row(entry: dict, baseline_metrics: dict) -> dict:
    cell = entry["cell"]
    summary_path = Path(entry["output_dir"]) / cell / "rollout_eval_summary.json"
    row = {
        "source_type": "finetuned",
        "rank": "",
        "rankable": False,
        "cell": cell,
        "label": entry["label"],
        "stage": entry["stage"],
        "checkpoint_name": entry["checkpoint_name"],
        "checkpoint_path": entry["checkpoint_path"],
        "checkpoint_epoch": "",
        "output_dir": entry["output_dir"],
        "summary_path": str(summary_path),
        "loss_family": entry.get("loss_family", ""),
        "source_checkpoint": entry.get("source_checkpoint", ""),
        "stage2_loss_mode": entry.get("stage2_loss_mode", ""),
        "stage2_train_modules": entry.get("stage2_train_modules", ""),
        "stage2_rollout_horizons": entry.get("stage2_rollout_horizons", ""),
        "stage2_lr": entry.get("stage2_lr", ""),
        "stage2_run_seed": entry.get("stage2_run_seed", ""),
        "stage2_require_factorized_position_prior": entry.get(
            "stage2_require_factorized_position_prior",
            "",
        ),
        "source_checkpoint_sha256": entry.get(
            "source_checkpoint_sha256",
            "",
        ),
        "checkpoint_sha256": entry.get("checkpoint_sha256", ""),
        "checkpoint_horizon": entry.get("checkpoint_horizon"),
        "checkpoint_kind": entry.get("checkpoint_kind", ""),
        "checkpoint_epoch_index": entry.get(
            "checkpoint_epoch_index",
            "",
        ),
        "stage_has_horizon_checkpoints": entry.get("stage_has_horizon_checkpoints", ""),
        "weighted_score_vs_stage1": math.nan,
        "score_improvement_vs_stage1": math.nan,
        "rank_notes": "",
    }
    if not summary_path.is_file():
        row["rank_notes"] = "missing_summary"
        return row

    summary = _read_json(summary_path)
    metadata = summary.get("metadata", {})
    row["checkpoint_epoch"] = metadata.get("checkpoint_epoch", "")
    row.update(_metric_values(summary))
    for name, _keys, _weight, _digits in SCORE_METRICS:
        row[f"{name}_delta"] = math.nan
        row[f"{name}_ratio_vs_stage1"] = math.nan

    rankable, score, problems = _score_row(row, baseline_metrics)
    row["rankable"] = rankable
    row["weighted_score_vs_stage1"] = score
    row["score_improvement_vs_stage1"] = 1.0 - score if math.isfinite(score) else math.nan
    row["rank_notes"] = ";".join(problems)
    return row


def _rank_rows(rows: list[dict], cells: list[str]) -> list[dict]:
    ranked = [dict(row) for row in rows if row["source_type"] == "finetuned"]
    for cell in cells:
        cell_rows = [
            row
            for row in ranked
            if row["cell"] == cell
            and row.get("rankable") is True
            and _finite(row.get("weighted_score_vs_stage1"))
        ]
        cell_rows.sort(key=lambda row: float(row["weighted_score_vs_stage1"]))
        for idx, row in enumerate(cell_rows, start=1):
            row["rank"] = idx
    ranked.sort(
        key=lambda row: (
            row["cell"],
            0 if row.get("rankable") is True else 1,
            _float_or_nan(row.get("weighted_score_vs_stage1")),
            row["label"],
        )
    )
    return ranked


def _best_by_cell(ranked_rows: list[dict], cells: list[str]) -> dict[str, dict]:
    best = {}
    for cell in cells:
        candidates = [
            row
            for row in ranked_rows
            if row["cell"] == cell
            and row.get("rankable") is True
            and _finite(row.get("weighted_score_vs_stage1"))
        ]
        if candidates:
            candidates.sort(key=lambda row: float(row["weighted_score_vs_stage1"]))
            best[cell] = candidates[0]
    return best


def _missing_best_message(cells: list[str], ranked_rows: list[dict]) -> str:
    missing = [
        cell
        for cell in cells
        if not any(
            row["cell"] == cell
            and row.get("rankable") is True
            and _finite(row.get("weighted_score_vs_stage1"))
            for row in ranked_rows
        )
    ]
    if not missing:
        return ""

    notes = {}
    for row in ranked_rows:
        if row["cell"] in missing:
            note = row.get("rank_notes") or "unrankable"
            notes[note] = notes.get(note, 0) + 1
    note_summary = ", ".join(f"{note}: {count}" for note, count in sorted(notes.items()))
    return (
        "No rankable finetuned rollout evaluations were found for cells: "
        + ", ".join(missing)
        + ". "
        + (
            f"Unranked candidate reasons: {note_summary}. "
            if note_summary
            else "The manifest has no finetuned checkpoint entries for those cells. "
        )
        + "Run the finetuned checkpoint rollout evaluation sweep first, then rerun this summarizer."
    )


def _replace_path(path: Path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _augment_best(
    *,
    augment_dir: Path,
    best: dict[str, dict],
    copy_best: bool,
    overwrite: bool,
) -> dict[str, str]:
    augment_dir.mkdir(parents=True, exist_ok=True)
    destinations = {}
    for cell, row in best.items():
        src = Path(row["output_dir"]) / cell
        dest = augment_dir / f"{cell}_finetuned_best"
        if dest.exists() or dest.is_symlink():
            if overwrite:
                _replace_path(dest)
            else:
                destinations[cell] = f"exists:{dest}"
                continue
        if copy_best:
            shutil.copytree(src, dest)
        else:
            dest.symlink_to(src.resolve(), target_is_directory=True)
        destinations[cell] = str(dest)
    return destinations


DISPLAY_LABELS = {
    "free_flight_acceleration_norm": "Free flight acceleration",
    "free_flight_momentum_step_drift": "Free flight momentum drift",
    "free_flight_kinetic_step_drift": "Free flight kinetic drift",
}


def _plot_curves(
    *,
    output_dir: Path,
    series: list[tuple[str, Path]],
    filename: str,
    csv_name: str,
    metrics: list[str],
    title: str,
):
    fig, axes = plt.subplots(len(metrics), 1, figsize=(9, 3.0 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]
    for axis, metric in zip(axes, metrics):
        for label, cell_dir in series:
            csv_path = cell_dir / csv_name
            if not csv_path.is_file():
                continue
            rows = _read_csv(csv_path)
            timesteps = [int(float(row["timestep"])) for row in rows]
            values = [_float_or_nan(row.get(metric, "")) for row in rows]
            axis.plot(
                timesteps,
                values,
                label=label,
                linestyle="--" if "finetuned" in label.casefold() else "-",
            )
        axis.set_ylabel(DISPLAY_LABELS.get(metric, metric.replace("_", " ")), fontsize=12)
        axis.tick_params(axis="both", labelsize=11)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=11)
    axes[-1].set_xlabel("timestep", fontsize=12)
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    out = output_dir / filename
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _write_augmented_reports(
    *,
    augment_dir: Path,
    baseline_dir: Path,
    best: dict[str, dict],
    baselines: dict[str, dict],
    selection_payload: dict,
):
    comparison_rows = []
    summaries = {}
    series = []
    for cell, baseline_summary in baselines.items():
        baseline_metrics = _metric_values(baseline_summary)
        summaries[cell] = baseline_summary
        series.append((f"{cell} stage1", baseline_dir / cell))
        comparison_rows.append(
            {
                "cell": cell,
                "variant": "stage1_best_lpips",
                "label": f"{cell} stage1",
                "checkpoint": baseline_summary.get("metadata", {}).get("checkpoint", ""),
                **baseline_metrics,
            }
        )
        if cell not in best:
            continue
        best_dir = Path(best[cell]["output_dir"]) / cell
        best_summary = _read_json(best_dir / "rollout_eval_summary.json")
        best_metrics = _metric_values(best_summary)
        summaries[f"{cell}_finetuned_best"] = best_summary
        series.append((f"{cell} finetuned", best_dir))
        row = {
            "cell": cell,
            "variant": "finetuned_best",
            "label": best[cell]["label"],
            "stage": best[cell]["stage"],
            "checkpoint": best[cell]["checkpoint_path"],
            "weighted_score_vs_stage1": best[cell]["weighted_score_vs_stage1"],
            "score_improvement_vs_stage1": best[cell]["score_improvement_vs_stage1"],
            **best_metrics,
        }
        for name, _keys, _weight, _digits in SCORE_METRICS:
            base = _float_or_nan(baseline_metrics.get(name))
            cand = _float_or_nan(best_metrics.get(name))
            row[f"{name}_delta"] = cand - base
            row[f"{name}_ratio_vs_stage1"] = cand / base if abs(base) > 1.0e-12 else math.nan
        comparison_rows.append(row)

    _write_csv(augment_dir / "stage1_vs_finetuned_best.csv", comparison_rows)
    _write_json(augment_dir / "all_rollout_eval_summaries_augmented.json", summaries)
    _write_json(augment_dir / "finetune_best_selection.json", selection_payload)

    plots = []
    if series:
        plots.append(
            _plot_curves(
                output_dir=augment_dir,
                series=series,
                filename="stage1_vs_finetuned_best_frame_metrics.png",
                csv_name="frame_metrics_per_timestep.csv",
                metrics=["mse", "psnr", "ssim", "lpips"],
                title="Stage-1 best-LPIPS vs selected finetuned checkpoints: frame metrics",
            )
        )
        plots.append(
            _plot_curves(
                output_dir=augment_dir,
                series=series,
                filename="stage1_vs_finetuned_best_position_metrics.png",
                csv_name="supervised_state_metrics_per_timestep.csv",
                metrics=["position_de", "position_mse", "running_ade", "velocity_mse"],
                title="Stage-1 best-LPIPS vs selected finetuned checkpoints: state metrics",
            )
        )
        plots.append(
            _plot_curves(
                output_dir=augment_dir,
                series=series,
                filename="stage1_vs_finetuned_best_physics_metrics.png",
                csv_name="physics_unsupervised_metrics_per_timestep.csv",
                metrics=[
                    "free_flight_acceleration_norm",
                    "free_flight_momentum_step_drift",
                    "free_flight_kinetic_step_drift",
                ],
                title="Stage-1 best-LPIPS vs selected finetuned checkpoints: physics metrics",
            )
        )

    md = ["# Stage-1 Best-LPIPS vs Selected Finetuned Checkpoints\n"]
    table_rows = []
    for row in comparison_rows:
        table_rows.append(
            [
                str(row.get("cell", "")),
                str(row.get("variant", "")),
                _fmt(row.get("pred_mse"), 6),
                _fmt(row.get("pred_lpips"), 4),
                _fmt(row.get("pos_de_px"), 3),
                _fmt(row.get("fde_px"), 3),
                _fmt(row.get("velocity_mse"), 4),
                _fmt(row.get("weighted_score_vs_stage1"), 4)
                if "weighted_score_vs_stage1" in row
                else "1.0000",
            ]
        )
    md.append(
        _markdown_table(
            [
                "cell",
                "variant",
                "pred MSE",
                "pred LPIPS",
                "pos DE px",
                "FDE px",
                "vel MSE",
                "score",
            ],
            table_rows,
        )
    )
    md.append("\n## Plots\n")
    for plot in plots:
        md.append(f"- [{plot.name}]({plot.name})")
    augment_dir.joinpath("stage1_vs_finetuned_best_summary.md").write_text(
        "\n".join(md) + "\n"
    )


def _write_selection_reports(
    *,
    output_prefix: Path,
    manifest: dict,
    all_rows: list[dict],
    ranked_rows: list[dict],
    best: dict[str, dict],
    baselines: dict[str, dict],
    augment_destinations: dict[str, str],
):
    _write_csv(output_prefix.with_suffix(".csv"), all_rows)
    _write_csv(
        output_prefix.with_name(output_prefix.name + "_ranked").with_suffix(".csv"),
        ranked_rows,
    )

    selection_payload = {
        "schema_version": 1,
        "score": {
            "interpretation": "lower is better; weighted average of candidate metric divided by Stage-1 best-LPIPS metric",
            "metrics": [
                {"name": name, "json_path": list(keys), "weight": weight}
                for name, keys, weight, _digits in SCORE_METRICS
            ],
        },
        "manifest": {
            "path": manifest.get("path", ""),
            "num_entries": manifest.get("num_entries", len(manifest.get("entries", []))),
        },
        "best_by_cell": best,
        "augment_destinations": augment_destinations,
    }
    best_json = output_prefix.with_name("finetune_best_selection").with_suffix(".json")
    best_md = output_prefix.with_name("finetune_best_selection").with_suffix(".md")
    _write_json(best_json, selection_payload)

    md = ["# Finetuned Checkpoint Selection\n"]
    md.append(
        "Rank score is a weighted average of candidate metrics divided by the matching Stage-1 best-LPIPS baseline. Lower is better.\n"
    )
    chosen_rows = []
    for cell, row in best.items():
        baseline = _metric_values(baselines[cell])
        chosen_rows.append(
            [
                cell,
                str(row.get("rank", "")),
                row["stage"],
                row["checkpoint_name"],
                _fmt(row["weighted_score_vs_stage1"], 4),
                _fmt(100.0 * row["score_improvement_vs_stage1"], 1) + "%",
                _fmt(row["pred_mse"], 6),
                _fmt(row["pred_lpips"], 4),
                _fmt(row["pos_de_px"], 3),
                _fmt(row["velocity_mse"], 4),
                _fmt(row["pred_mse_delta"], 6),
                _fmt(row["pos_de_px_delta"], 3),
                _fmt(baseline["pred_mse"], 6),
                _fmt(baseline["pos_de_px"], 3),
            ]
        )
    md.append("## Selected Best\n")
    md.append(
        _markdown_table(
            [
                "cell",
                "rank",
                "stage",
                "checkpoint",
                "score",
                "score improvement",
                "pred MSE",
                "pred LPIPS",
                "pos DE px",
                "vel MSE",
                "Δ pred MSE",
                "Δ pos DE",
                "stage1 MSE",
                "stage1 pos DE",
            ],
            chosen_rows,
        )
    )

    md.append("\n## Top Ranked Candidates\n")
    top_rows = []
    for cell in sorted({row["cell"] for row in ranked_rows}):
        candidates = [
            row
            for row in ranked_rows
            if row["cell"] == cell and row.get("rankable") is True
        ][:10]
        for row in candidates:
            top_rows.append(
                [
                    cell,
                    str(row.get("rank", "")),
                    row["stage"],
                    row["checkpoint_name"],
                    _fmt(row["weighted_score_vs_stage1"], 4),
                    _fmt(row["pred_mse"], 6),
                    _fmt(row["pred_lpips"], 4),
                    _fmt(row["pos_de_px"], 3),
                    _fmt(row["free_momentum_drift"], 4),
                ]
            )
    md.append(
        _markdown_table(
            [
                "cell",
                "rank",
                "stage",
                "checkpoint",
                "score",
                "pred MSE",
                "pred LPIPS",
                "pos DE px",
                "free mom drift",
            ],
            top_rows,
        )
    )

    skipped = [row for row in ranked_rows if row.get("rankable") is not True]
    if skipped:
        md.append("\n## Unranked Candidates\n")
        md.append(f"{len(skipped)} candidates were left unranked due to missing or non-finite primary metrics.\n")

    md.append("## Output Files\n")
    md.append(f"- `{output_prefix.with_suffix('.csv')}`")
    md.append(
        f"- `{output_prefix.with_name(output_prefix.name + '_ranked').with_suffix('.csv')}`"
    )
    md.append(f"- `{best_json}`")
    best_md.write_text("\n".join(md) + "\n")
    return selection_payload, best_json, best_md


def main():
    args = parse_args()
    sweep_root = args.sweep_root.resolve()
    baseline_dir = args.baseline_dir.resolve()
    manifest_path = (
        args.manifest.resolve()
        if args.manifest is not None
        else sweep_root / "finetune_checkpoint_manifest.json"
    )
    output_prefix = (
        args.output_prefix.resolve()
        if args.output_prefix is not None
        else sweep_root / "finetune_checkpoint_sweep"
    )

    manifest = _read_json(manifest_path)
    manifest["path"] = str(manifest_path)
    baselines = _load_baselines(baseline_dir, args.cells)
    missing_baselines = [cell for cell in args.cells if cell not in baselines]
    if missing_baselines:
        raise FileNotFoundError(
            "Missing baseline rollout summaries for cells: "
            + ", ".join(missing_baselines)
        )
    baseline_metrics = {
        cell: _metric_values(summary) for cell, summary in baselines.items()
    }

    all_rows = [
        _baseline_row(cell, baselines[cell], baseline_dir)
        for cell in args.cells
        if cell in baselines
    ]
    for entry in manifest.get("entries", []):
        if entry["cell"] not in args.cells:
            continue
        all_rows.append(_candidate_row(entry, baseline_metrics[entry["cell"]]))

    ranked_rows = _rank_rows(all_rows, args.cells)
    best = _best_by_cell(ranked_rows, args.cells)

    augment_destinations = {}
    if not args.no_augment and args.augment_dir is not None and best:
        augment_destinations = _augment_best(
            augment_dir=args.augment_dir.resolve(),
            best=best,
            copy_best=args.copy_best,
            overwrite=args.overwrite_augment,
        )

    selection_payload, best_json, best_md = _write_selection_reports(
        output_prefix=output_prefix,
        manifest=manifest,
        all_rows=all_rows,
        ranked_rows=ranked_rows,
        best=best,
        baselines=baselines,
        augment_destinations=augment_destinations,
    )

    if not args.no_augment and args.augment_dir is not None and best:
        _write_augmented_reports(
            augment_dir=args.augment_dir.resolve(),
            baseline_dir=baseline_dir,
            best=best,
            baselines=baselines,
            selection_payload=selection_payload,
        )

    print(f"Wrote {output_prefix.with_suffix('.csv')}")
    print(
        "Wrote "
        f"{output_prefix.with_name(output_prefix.name + '_ranked').with_suffix('.csv')}"
    )
    print(f"Wrote {best_json}")
    print(f"Wrote {best_md}")
    if augment_destinations:
        for cell, dest in augment_destinations.items():
            print(f"Augmented {cell}: {dest}")

    missing_best_message = _missing_best_message(args.cells, ranked_rows)
    if not args.no_augment and args.augment_dir is not None and missing_best_message:
        raise SystemExit(missing_best_message)


if __name__ == "__main__":
    main()
