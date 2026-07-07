#!/usr/bin/env python3
"""Summarize reconstruction performance for patch-proposal Stage 1b runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_RUNS = [
    "/data2/users/lr4617/outputs/030626_173044_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_rgb_residual",
    "/data2/users/lr4617/outputs/030626_105559_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_topk_variance_mixed_mask",
    "/data2/users/lr4617/outputs/030626_105512_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms_mixed_mask",
    "/data2/users/lr4617/outputs/020626_233524_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_topk_variance",
    "/data2/users/lr4617/outputs/020626_233515_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms",
    "/data2/users/lr4617/outputs/020626_162328_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_variance_nms",
    "/data2/users/lr4617/outputs/020626_162328_twobody_ddlp_stage1b_patch_control_twobody_bg_RGB_v1_recentred_correct_proposal_topk_variance",
]

SELECTION_LABELS = {
    "variance_nms": "NMS",
    "nms": "NMS",
    "topk_variance": "Top-k",
    "variance_topk": "Top-k",
    "topk": "Top-k",
}

RECENTER_LABELS = {
    "alpha": "alpha",
    "alpha_rgb_bgdiff": "alpha * RGB-bg residual",
    "rgb_bgdiff": "RGB-bg residual",
}

SELECTION_ORDER = ["NMS", "Top-k"]
RECENTER_ORDER = ["alpha", "alpha * RGB-bg residual", "RGB-bg residual"]

FLOAT = r"[-+]?(?:nan|inf|\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass
class RunSummary:
    output_dir: str
    run_name: str
    proposal_selection: str
    recenter_source: str
    recenter_weight_mode: str
    recenter_update_position: bool | None
    n_kp_enc: int | None
    topk: int | None
    best_train_rec: float | None
    best_train_epoch: int | None
    latest_train_rec: float | None
    latest_train_epoch: int | None
    best_val_rec: float | None
    best_val_epoch: int | None
    latest_val_rec: float | None
    latest_val_epoch: int | None
    best_lpips: float | None
    best_lpips_epoch: int | None
    best_psnr: float | None
    best_psnr_epoch: int | None
    best_ssim: float | None
    best_ssim_epoch: int | None
    latest_lpips: float | None
    latest_psnr: float | None
    latest_ssim: float | None


def finite_or_none(value: str | float | int | None) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def best_pair(items: Iterable[tuple[int | None, float]], mode: str) -> tuple[int | None, float | None]:
    valid = [(epoch, value) for epoch, value in items if finite_or_none(value) is not None]
    if not valid:
        return None, None
    if mode == "min":
        return min(valid, key=lambda item: item[1])
    if mode == "max":
        return max(valid, key=lambda item: item[1])
    raise ValueError(f"unknown mode: {mode}")


def load_hparams(run_dir: Path) -> dict:
    hparams_path = run_dir / "hparams.json"
    if not hparams_path.exists():
        raise FileNotFoundError(f"missing hparams.json: {hparams_path}")
    with hparams_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_latest_image_metrics(run_dir: Path) -> tuple[float | None, float | None, float | None]:
    metrics_path = run_dir / "last_val_image_metrics.json"
    if not metrics_path.exists():
        return None, None, None
    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    return (
        finite_or_none(metrics.get("lpips")),
        finite_or_none(metrics.get("psnr")),
        finite_or_none(metrics.get("ssim")),
    )


def parse_log(run_dir: Path) -> dict:
    log_path = run_dir / "log.txt"
    if not log_path.exists():
        raise FileNotFoundError(f"missing log.txt: {log_path}")

    epoch_re = re.compile(r"^\s*epoch\s+(\d+)\s+summary\b")
    train_re = re.compile(rf"^\s*loss:\s*({FLOAT}),\s*rec:\s*({FLOAT}),\s*kl:", re.IGNORECASE)
    val_re = re.compile(rf"^\s*validation loss:\s*({FLOAT})", re.IGNORECASE)
    metric_re = re.compile(
        rf"^\s*validation:\s*lpips:\s*({FLOAT}),\s*psnr:\s*({FLOAT}),\s*ssim:\s*({FLOAT})",
        re.IGNORECASE,
    )

    current_epoch: int | None = None
    train_rec: list[tuple[int | None, float]] = []
    val_rec: list[tuple[int | None, float]] = []
    lpips: list[tuple[int | None, float]] = []
    psnr: list[tuple[int | None, float]] = []
    ssim: list[tuple[int | None, float]] = []

    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            epoch_match = epoch_re.search(line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                continue

            train_match = train_re.search(line)
            if train_match:
                rec = finite_or_none(train_match.group(2))
                if rec is not None:
                    train_rec.append((current_epoch, rec))
                continue

            val_match = val_re.search(line)
            if val_match:
                rec = finite_or_none(val_match.group(1))
                if rec is not None:
                    val_rec.append((current_epoch, rec))
                continue

            metric_match = metric_re.search(line)
            if metric_match:
                lpips_value = finite_or_none(metric_match.group(1))
                psnr_value = finite_or_none(metric_match.group(2))
                ssim_value = finite_or_none(metric_match.group(3))
                if lpips_value is not None:
                    lpips.append((current_epoch, lpips_value))
                if psnr_value is not None:
                    psnr.append((current_epoch, psnr_value))
                if ssim_value is not None:
                    ssim.append((current_epoch, ssim_value))

    best_train_epoch, best_train = best_pair(train_rec, "min")
    best_val_epoch, best_val = best_pair(val_rec, "min")
    best_lpips_epoch, best_lpips = best_pair(lpips, "min")
    best_psnr_epoch, best_psnr = best_pair(psnr, "max")
    best_ssim_epoch, best_ssim = best_pair(ssim, "max")

    latest_train_epoch, latest_train = train_rec[-1] if train_rec else (None, None)
    latest_val_epoch, latest_val = val_rec[-1] if val_rec else (None, None)
    latest_lpips = lpips[-1][1] if lpips else None
    latest_psnr = psnr[-1][1] if psnr else None
    latest_ssim = ssim[-1][1] if ssim else None

    return {
        "best_train_rec": best_train,
        "best_train_epoch": best_train_epoch,
        "latest_train_rec": latest_train,
        "latest_train_epoch": latest_train_epoch,
        "best_val_rec": best_val,
        "best_val_epoch": best_val_epoch,
        "latest_val_rec": latest_val,
        "latest_val_epoch": latest_val_epoch,
        "best_lpips": best_lpips,
        "best_lpips_epoch": best_lpips_epoch,
        "best_psnr": best_psnr,
        "best_psnr_epoch": best_psnr_epoch,
        "best_ssim": best_ssim,
        "best_ssim_epoch": best_ssim_epoch,
        "latest_lpips": latest_lpips,
        "latest_psnr": latest_psnr,
        "latest_ssim": latest_ssim,
    }


def summarize_run(run_dir: Path) -> RunSummary:
    hparams = load_hparams(run_dir)
    log_summary = parse_log(run_dir)
    latest_lpips, latest_psnr, latest_ssim = load_latest_image_metrics(run_dir)

    selection_raw = str(hparams.get("proposal_selection_method", "topk_variance"))
    recenter_raw = str(hparams.get("recenter_weight_mode", "alpha"))

    return RunSummary(
        output_dir=str(run_dir),
        run_name=run_dir.name,
        proposal_selection=SELECTION_LABELS.get(selection_raw, selection_raw),
        recenter_source=RECENTER_LABELS.get(recenter_raw, recenter_raw),
        recenter_weight_mode=recenter_raw,
        recenter_update_position=hparams.get("recenter_update_position"),
        n_kp_enc=hparams.get("n_kp_enc"),
        topk=hparams.get("topk"),
        latest_lpips=latest_lpips if latest_lpips is not None else log_summary["latest_lpips"],
        latest_psnr=latest_psnr if latest_psnr is not None else log_summary["latest_psnr"],
        latest_ssim=latest_ssim if latest_ssim is not None else log_summary["latest_ssim"],
        **{key: value for key, value in log_summary.items() if not key.startswith("latest_l") and key not in {"latest_psnr", "latest_ssim"}},
    )


def best_run(runs: list[RunSummary]) -> RunSummary | None:
    scored = [run for run in runs if run.best_val_rec is not None]
    if not scored:
        return None
    return min(scored, key=lambda run: run.best_val_rec)


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_group_cell(runs: list[RunSummary]) -> str:
    if not runs:
        return "-"
    best = best_run(runs)
    if best is None:
        return f"n/a; n={len(runs)}"
    parts = [
        f"best {fmt(best.best_val_rec)} @ e{best.best_val_epoch}",
        f"latest {fmt(best.latest_val_rec)}",
    ]
    if len(runs) > 1:
        parts.append(f"n={len(runs)}")
    return "; ".join(parts)


def make_markdown_table(summaries: list[RunSummary]) -> str:
    groups: dict[tuple[str, str], list[RunSummary]] = {}
    for summary in summaries:
        groups.setdefault((summary.proposal_selection, summary.recenter_source), []).append(summary)

    lines = [
        "| Proposal selection | alpha | alpha * RGB-bg residual | RGB-bg residual |",
        "| --- | --- | --- | --- |",
    ]
    for selection in SELECTION_ORDER:
        cells = [selection]
        for recenter in RECENTER_ORDER:
            cells.append(format_group_cell(groups.get((selection, recenter), [])))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_csv(path: Path, summaries: list[RunSummary]) -> None:
    rows = [asdict(summary) for summary in summaries]
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="*",
        type=Path,
        help="Output directories to summarize. Defaults to the patch-proposal run list from the practical plan update.",
    )
    parser.add_argument("--markdown-out", type=Path, help="Write the no-run-id Markdown table to this file.")
    parser.add_argument("--csv-out", type=Path, help="Write the per-run CSV summary to this file.")
    parser.add_argument("--json-out", type=Path, help="Write the per-run JSON summary to this file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dirs = args.runs or [Path(path) for path in DEFAULT_RUNS]
    summaries = [summarize_run(run_dir) for run_dir in run_dirs]
    summaries.sort(key=lambda item: (item.proposal_selection, item.recenter_source, item.run_name))

    table = make_markdown_table(summaries)
    print(table)
    print()
    print("Detailed per-run summary:")
    for summary in summaries:
        print(
            f"- {summary.run_name}: selection={summary.proposal_selection}, "
            f"recenter={summary.recenter_source}, best_val={fmt(summary.best_val_rec)} "
            f"@ e{summary.best_val_epoch}, latest_val={fmt(summary.latest_val_rec)}, "
            f"best_train={fmt(summary.best_train_rec)} @ e{summary.best_train_epoch}"
        )

    if args.markdown_out:
        args.markdown_out.write_text(table + "\n", encoding="utf-8")
    if args.csv_out:
        write_csv(args.csv_out, summaries)
    if args.json_out:
        args.json_out.write_text(json.dumps([asdict(summary) for summary in summaries], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
