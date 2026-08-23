#!/usr/bin/env python3
"""Summarize scaled simulator residuals and direct first-step G interventions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics.residual_scaling import (  # noqa: E402
    bootstrap_mean_interval,
    local_log_scaling_exponent,
    persistent_saturation_time,
    reduction_factor,
    scale_token,
    vector_mse_curves,
)


DEFAULT_ROOT = Path(
    "outputs/matrix_a_g/balls/G_v4_warmstart_first_step_residual_scaling"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-dir", type=Path, default=DEFAULT_ROOT / "simulator")
    parser.add_argument(
        "--direct-dir",
        type=Path,
        default=DEFAULT_ROOT / "direct_g_intervention",
    )
    parser.add_argument(
        "--direct-every-step-dir",
        type=Path,
        default=None,
        help="Optional direct-G every-step intervention result directory.",
    )
    parser.add_argument(
        "--residual-input",
        type=Path,
        default=Path(
            "outputs/matrix_a_g/balls/"
            "perturbation_amplification_g_v4_warmstart_posterior_residual/"
            "inputs/G_v4_warmstart_residuals.npz"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "comparison")
    parser.add_argument("--cell", default="G_v4_warmstart")
    parser.add_argument("--source", default="posterior_residual")
    parser.add_argument("--mode", default="position_velocity")
    parser.add_argument("--anchor", type=int, default=10)
    parser.add_argument("--bootstrap-samples", type=int, default=300)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--saturation-derangements", type=int, default=3)
    parser.add_argument("--saturation-persistence", type=int, default=5)
    parser.add_argument(
        "--exclude-episode-ids",
        default="",
        help="Comma-separated dataset episode IDs omitted from aggregation.",
    )
    return parser.parse_args()


def _parse_episode_ids(value: str) -> set[int]:
    return {
        int(piece.strip())
        for piece in str(value).split(",")
        if piece.strip()
    }


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _seed_for(base: int, *parts: object) -> int:
    text = ":".join(str(part) for part in (base, *parts))
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _align_episode_axis(
    values: np.ndarray,
    source_episode_ids: np.ndarray,
    target_episode_ids: np.ndarray,
) -> np.ndarray:
    lookup = {
        int(episode): index
        for index, episode in enumerate(source_episode_ids)
    }
    missing = [
        int(episode)
        for episode in target_episode_ids
        if int(episode) not in lookup
    ]
    if missing:
        raise ValueError(f"Episode alignment failed; missing {missing[:10]}")
    indices = np.asarray(
        [lookup[int(episode)] for episode in target_episode_ids],
        dtype=np.int64,
    )
    return values[indices]


def _normalized_frame_mse_curves(
    values: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    diff = (
        values.astype(np.float32) - target.astype(np.float32)
    ) / 255.0
    return np.mean(diff * diff, axis=(2, 3, 4), dtype=np.float64)


def _position_saturation_ceiling(
    gt: np.ndarray,
    derangements: int,
) -> np.ndarray:
    count = min(int(derangements), max(0, gt.shape[0] - 1))
    if count <= 0:
        raise ValueError("At least two episodes are required for saturation")
    curves = []
    for shift in range(1, count + 1):
        curves.append(vector_mse_curves(np.roll(gt, shift, axis=0), gt))
    return np.mean(np.stack(curves, axis=0), axis=(0, 1))


def _frame_saturation_ceiling(
    gt: np.ndarray,
    derangements: int,
    *,
    batch_size: int = 8,
) -> np.ndarray:
    count = min(int(derangements), max(0, gt.shape[0] - 1))
    if count <= 0:
        raise ValueError("At least two episodes are required for saturation")
    total = np.zeros(gt.shape[1], dtype=np.float64)
    denominator = 0
    indices = np.arange(gt.shape[0])
    for shift in range(1, count + 1):
        shifted = np.roll(indices, shift)
        for start in range(0, gt.shape[0], int(batch_size)):
            stop = min(gt.shape[0], start + int(batch_size))
            total += _normalized_frame_mse_curves(
                gt[shifted[start:stop]],
                gt[start:stop],
            ).sum(axis=0)
            denominator += stop - start
    return total / max(1, denominator)


def _stratum_masks(
    rows: list[dict[str, str]],
    episode_ids: np.ndarray,
    *,
    cell: str,
    anchor: int,
) -> dict[str, np.ndarray]:
    lookup = {
        int(row["episode_index"]): row
        for row in rows
        if row["cell"] == cell and int(row["anchor"]) == int(anchor)
    }
    missing = [int(ep) for ep in episode_ids if int(ep) not in lookup]
    if missing:
        raise ValueError(f"Missing state strata for episodes {missing[:10]}")
    selected = [lookup[int(ep)] for ep in episode_ids]
    masks = {
        "all": np.ones(episode_ids.shape[0], dtype=bool),
        "free_flight": np.asarray(
            [row["state_stratum"] == "free_flight" for row in selected]
        ),
        "collision_conditioned": np.asarray(
            [
                row["state_stratum"] == "collision_conditioned"
                for row in selected
            ]
        ),
    }
    future_names = [
        "future_contact_1_5",
        "future_contact_6_20",
        "future_contact_after_20",
        "no_future_contact",
    ]
    for name in future_names:
        masks[name] = np.asarray(
            [row.get("future_contact_stratum") == name for row in selected]
        )
    return masks


def _load_simulator_curves(
    *,
    root: Path,
    cell: str,
    source: str,
    mode: str,
    anchor: int,
    scales: np.ndarray,
    episode_ids: np.ndarray,
    gt_positions: np.ndarray,
    gt_frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[float, Path]]:
    position_curves = []
    frame_curves = []
    frame_paths = {}
    base = (
        root
        / f"model={cell}"
        / f"source={source}"
        / f"anchor_{anchor:03d}"
        / mode
    )
    for scale in scales:
        scale_dir = base / f"scale={scale_token(float(scale))}"
        states = _load_npz(scale_dir / "simulated_states.npz")
        positions = _align_episode_axis(
            states["positions"],
            states["episode_indices"],
            episode_ids,
        )
        if positions.shape != gt_positions.shape:
            raise ValueError(
                f"Simulator positions have shape {positions.shape}, "
                f"expected {gt_positions.shape}"
            )
        position_curves.append(vector_mse_curves(positions, gt_positions))
        frames_path = scale_dir / "simulated_frames.npz"
        frame_bundle = _load_npz(frames_path)
        frames = _align_episode_axis(
            frame_bundle["frames"],
            frame_bundle["episode_indices"],
            episode_ids,
        )
        frame_curves.append(_normalized_frame_mse_curves(frames, gt_frames))
        frame_paths[float(scale)] = frames_path
    return (
        np.stack(position_curves, axis=0),
        np.stack(frame_curves, axis=0),
        frame_paths,
    )


def _curve_statistics(
    curves: np.ndarray,
    mask: np.ndarray,
    *,
    bootstrap_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not bool(mask.any()):
        raise ValueError("Cannot summarize an empty episode subset")
    means = []
    lowers = []
    uppers = []
    for scale_index in range(curves.shape[0]):
        mean, lower, upper = bootstrap_mean_interval(
            curves[scale_index, mask],
            samples=bootstrap_samples,
            seed=_seed_for(seed, scale_index),
        )
        means.append(mean)
        lowers.append(lower)
        uppers.append(upper)
    return np.stack(means), np.stack(lowers), np.stack(uppers)


def _plot_overview(
    *,
    out_path: Path,
    subset: str,
    scales: np.ndarray,
    stats: dict[str, dict[str, np.ndarray]],
    position_ceiling: np.ndarray,
    frame_ceiling: np.ndarray,
    persistence: int,
) -> None:
    sources = ["simulator", "direct_g"]
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(scales)))
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    time = np.arange(stats["simulator"]["position_mean"].shape[1])
    for row_index, source in enumerate(sources):
        pos = stats[source]["position_mean"]
        frame = stats[source]["frame_mean"]
        for scale_index, scale in enumerate(scales):
            label = f"{scale:g}"
            axes[row_index, 0].plot(
                time, pos[scale_index], color=colors[scale_index], label=label
            )
            axes[row_index, 1].plot(
                time, frame[scale_index], color=colors[scale_index], label=label
            )
        pos_norm = pos / np.maximum(position_ceiling[None], 1.0e-12)
        image = axes[row_index, 2].imshow(
            pos_norm,
            aspect="auto",
            origin="lower",
            extent=[0, time[-1], -0.5, len(scales) - 0.5],
            vmin=0.0,
            vmax=max(1.0, float(np.nanpercentile(pos_norm, 99))),
            cmap="magma",
        )
        fig.colorbar(image, ax=axes[row_index, 2], label="position MSE / ceiling")
        axes[row_index, 2].set_yticks(np.arange(len(scales)))
        axes[row_index, 2].set_yticklabels([f"{scale:g}" for scale in scales])
        positive = scales > 0.0
        x_values = -np.log2(scales[positive])
        pos_t90 = [
            persistent_saturation_time(
                curve,
                position_ceiling,
                persistence=persistence,
            )
            for curve in pos[positive]
        ]
        frame_t90 = [
            persistent_saturation_time(
                curve,
                frame_ceiling,
                persistence=persistence,
            )
            for curve in frame[positive]
        ]
        axes[row_index, 3].plot(
            x_values,
            np.where(np.asarray(pos_t90) < 0, np.nan, pos_t90),
            marker="o",
            label="position",
        )
        axes[row_index, 3].plot(
            x_values,
            np.where(np.asarray(frame_t90) < 0, np.nan, frame_t90),
            marker="s",
            label="frame",
        )
        axes[row_index, 0].set_ylabel(
            f"{'Simulator' if source == 'simulator' else 'Direct G'}\nMSE"
        )
        axes[row_index, 2].set_ylabel("residual scale")
        axes[row_index, 3].set_ylabel("persistent 90% saturation step")
        axes[row_index, 3].legend()
    axes[0, 0].set_title("Position MSE response")
    axes[0, 1].set_title("Frame MSE response")
    axes[0, 2].set_title("Normalized position response")
    axes[0, 3].set_title("Saturation time")
    for axis in axes[:, :2].flat:
        axis.set_xlabel("relative timestep after first forecast")
        axis.grid(alpha=0.25)
    axes[0, 0].legend(title="alpha", ncol=2, fontsize=8)
    for axis in axes[:, 3].flat:
        axis.set_xlabel("-log2(alpha)")
        axis.grid(alpha=0.25)
    fig.suptitle(
        "First-step posterior-residual scaling response "
        f"({subset.replace('_', ' ')})",
        fontsize=16,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _plot_source_comparison(
    *,
    out_path: Path,
    metric_name: str,
    scales: np.ndarray,
    simulator: np.ndarray,
    direct_g: np.ndarray,
    direct_label: str = "direct G",
    title: str | None = None,
) -> None:
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(scales)))
    fig, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    time = np.arange(simulator.shape[1])
    for index, scale in enumerate(scales):
        axis.plot(
            time,
            simulator[index],
            color=colors[index],
            linestyle="--",
            linewidth=1.8,
        )
        axis.plot(
            time,
            direct_g[index],
            color=colors[index],
            linestyle="-",
            linewidth=1.8,
            label=f"alpha={scale:g}",
        )
    axis.plot([], [], color="black", linestyle="--", label="true simulator")
    axis.plot([], [], color="black", linestyle="-", label=direct_label)
    axis.set_xlabel("relative timestep after first forecast")
    axis.set_ylabel(metric_name)
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=9)
    axis.set_title(
        title or f"Simulator versus direct-G {metric_name} response"
    )
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _plot_ratio_heatmap(
    out_path: Path,
    scales: np.ndarray,
    direct: np.ndarray,
    simulator: np.ndarray,
) -> None:
    ratio = direct / np.maximum(simulator, 1.0e-12)
    fig, axis = plt.subplots(figsize=(12, 5), constrained_layout=True)
    image = axis.imshow(
        ratio,
        aspect="auto",
        origin="lower",
        extent=[0, ratio.shape[1] - 1, -0.5, len(scales) - 0.5],
        cmap="coolwarm",
        vmin=0.5,
        vmax=1.5,
    )
    axis.set_yticks(np.arange(len(scales)))
    axis.set_yticklabels([f"{scale:g}" for scale in scales])
    axis.set_xlabel("relative timestep after first forecast")
    axis.set_ylabel("residual scale")
    axis.set_title("Direct-G position MSE / perturbed-simulator position MSE")
    fig.colorbar(image, ax=axis, label="error ratio")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _plot_response_by_scale(
    out_path: Path,
    scales: np.ndarray,
    simulator: np.ndarray,
    direct: np.ndarray,
) -> None:
    positive = scales > 0.0
    positive_scales = scales[positive]
    selected_times = sorted(
        set(
            min(simulator.shape[1] - 1, value)
            for value in (0, 5, 10, 20, 40, 89)
        )
    )
    colors = plt.cm.plasma(np.linspace(0.05, 0.95, len(selected_times)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for axis, values, title in [
        (axes[0], simulator, "True simulator"),
        (axes[1], direct, "Direct G"),
    ]:
        for color, timestep in zip(colors, selected_times):
            curve = values[positive, timestep]
            axis.loglog(
                positive_scales,
                curve,
                marker="o",
                color=color,
                label=f"t={timestep}",
            )
            reference = curve[-1] * positive_scales**2
            axis.loglog(
                positive_scales,
                reference,
                color=color,
                linestyle=":",
                alpha=0.35,
            )
        axis.set_xlabel("residual scale alpha")
        axis.set_ylabel("position MSE")
        axis.set_title(title)
        axis.grid(alpha=0.25, which="both")
    axes[0].legend(ncol=2, fontsize=9)
    fig.suptitle("Response versus residual scale; dotted curves show alpha^2")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _plot_local_exponent(
    out_path: Path,
    scales: np.ndarray,
    simulator: np.ndarray,
    direct: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for axis, values, title in [
        (axes[0], simulator, "True simulator"),
        (axes[1], direct, "Direct G"),
    ]:
        centers, exponent = local_log_scaling_exponent(scales, values)
        image = axis.imshow(
            exponent,
            aspect="auto",
            origin="lower",
            extent=[0, exponent.shape[1] - 1, -0.5, len(centers) - 0.5],
            cmap="viridis",
            vmin=0.0,
            vmax=2.5,
        )
        axis.set_yticks(np.arange(len(centers)))
        axis.set_yticklabels([f"{value:.3g}" for value in centers])
        axis.set_xlabel("relative timestep after first forecast")
        axis.set_ylabel("geometric-mean scale")
        axis.set_title(title)
        fig.colorbar(image, ax=axis, label="local log-log exponent")
    fig.suptitle("Local position-MSE scaling exponent")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _render_qualitative_dashboards(
    *,
    direct_dir: Path,
    simulator_frame_paths: dict[float, Path],
    residuals: dict[str, np.ndarray],
    residual_rows: np.ndarray,
    anchor: int,
    output_dir: Path,
) -> list[str]:
    direct_path = direct_dir / "direct_g_qualitative_frames.npz"
    if not direct_path.is_file():
        return []
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Skipping qualitative MP4s because Pillow is unavailable.")
        return []
    direct = _load_npz(direct_path)
    scales = direct["scales"].astype(np.float64)
    desired = [0.0, 0.25, 0.5, 0.75, 1.0]
    scale_indices = [
        int(np.argmin(np.abs(scales - value)))
        for value in desired
    ]
    episodes = direct["episode_indices"].astype(np.int64)
    residual_episode_ids = residuals["episode_indices"].astype(np.int64)
    row_lookup = {
        int(episode): int(row)
        for episode, row in zip(residual_episode_ids, np.arange(len(residual_episode_ids)))
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for direct_episode_index, episode in enumerate(episodes):
        residual_row = row_lookup[int(episode)]
        gt = residuals["gt_frames_hwc_uint8"][residual_row, anchor:]
        simulator_frames = {}
        for scale_index in scale_indices:
            scale = float(scales[scale_index])
            bundle = _load_npz(simulator_frame_paths[scale])
            aligned = _align_episode_axis(
                bundle["frames"],
                bundle["episode_indices"],
                np.asarray([episode]),
            )
            simulator_frames[scale] = aligned[0]
        path = output_dir / f"episode_{int(episode):04d}_scaled_dashboard.mp4"
        cell_size = 128
        header = 24
        width = 3 * cell_size
        height = len(scale_indices) * (cell_size + header)
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                "10",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )
        try:
            for timestep in range(gt.shape[0]):
                canvas = Image.new(
                    "RGB",
                    (width, height),
                    "white",
                )
                draw = ImageDraw.Draw(canvas)
                for row_index, scale_index in enumerate(scale_indices):
                    scale = float(scales[scale_index])
                    images = [
                        gt[timestep],
                        simulator_frames[scale][timestep],
                        direct["frames"][
                            scale_index, direct_episode_index, timestep
                        ],
                    ]
                    y = row_index * (cell_size + header)
                    draw.text((3, y + 3), f"alpha={scale:g}", fill="black")
                    if row_index == 0:
                        for column, label in enumerate(
                            ["GT", "perturbed simulator", "direct G"]
                        ):
                            draw.text(
                                (column * cell_size + 35, y + 3),
                                label,
                                fill="black",
                            )
                    for column, frame in enumerate(images):
                        image = Image.fromarray(frame).resize(
                            (cell_size, cell_size),
                            resample=Image.Resampling.NEAREST,
                        )
                        canvas.paste(
                            image,
                            (column * cell_size, y + header),
                        )
                process.stdin.write(np.asarray(canvas).tobytes())
        finally:
            if process.stdin is not None:
                process.stdin.close()
            return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(
                f"ffmpeg failed with status {return_code} while writing {path}"
            )
        outputs.append(str(path))
    return outputs


def main() -> None:
    args = parse_args()
    args.simulator_dir = args.simulator_dir.resolve()
    args.direct_dir = args.direct_dir.resolve()
    if args.direct_every_step_dir is not None:
        args.direct_every_step_dir = args.direct_every_step_dir.resolve()
    args.residual_input = args.residual_input.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    excluded_episode_ids = _parse_episode_ids(args.exclude_episode_ids)

    residuals = _load_npz(args.residual_input)
    direct = _load_npz(args.direct_dir / "direct_g_scaled_rollouts.npz")
    scales = direct["scales"].astype(np.float64)
    episode_ids = direct["episode_indices"].astype(np.int64)
    residual_rows = direct["residual_rows"].astype(np.int64)
    keep = ~np.isin(
        episode_ids,
        np.asarray(sorted(excluded_episode_ids), dtype=np.int64),
    )
    episode_ids = episode_ids[keep]
    residual_rows = residual_rows[keep]
    if episode_ids.size < 2:
        raise ValueError(
            "At least two episodes must remain after exclusions"
        )
    anchor = int(direct["anchor"])
    if anchor != int(args.anchor):
        raise ValueError(f"Direct anchor {anchor} != requested {args.anchor}")
    num_steps = int(direct["comparison_steps"])
    gt_positions = residuals["gt_q_px_xy"][
        residual_rows, anchor : anchor + num_steps
    ]
    gt_frames = residuals["gt_frames_hwc_uint8"][
        residual_rows, anchor : anchor + num_steps
    ]
    direct_position = direct["position_mse_curves"][:, keep].astype(
        np.float64
    )
    direct_frame = direct["frame_mse_curves"][:, keep].astype(np.float64)
    every_step_position = None
    every_step_frame = None
    if args.direct_every_step_dir is not None:
        every_step = _load_npz(
            args.direct_every_step_dir / "direct_g_scaled_rollouts.npz"
        )
        np.testing.assert_allclose(
            every_step["scales"],
            scales,
            rtol=0.0,
            atol=0.0,
        )
        every_episode_ids = every_step["episode_indices"].astype(np.int64)
        lookup = {
            int(episode): index
            for index, episode in enumerate(every_episode_ids)
        }
        missing = [
            int(episode)
            for episode in episode_ids
            if int(episode) not in lookup
        ]
        if missing:
            raise ValueError(
                "Every-step direct-G output is missing selected episodes: "
                f"{missing[:10]}"
            )
        every_indices = np.asarray(
            [lookup[int(episode)] for episode in episode_ids],
            dtype=np.int64,
        )
        every_step_position = every_step["position_mse_curves"][
            :, every_indices
        ].astype(np.float64)
        every_step_frame = every_step["frame_mse_curves"][
            :, every_indices
        ].astype(np.float64)
    simulator_position, simulator_frame, simulator_frame_paths = (
        _load_simulator_curves(
            root=args.simulator_dir,
            cell=args.cell,
            source=args.source,
            mode=args.mode,
            anchor=anchor,
            scales=scales,
            episode_ids=episode_ids,
            gt_positions=gt_positions,
            gt_frames=gt_frames,
        )
    )
    strata_rows = _read_csv(args.simulator_dir / "anchor_state_strata.csv")
    masks = _stratum_masks(
        strata_rows,
        episode_ids,
        cell=args.cell,
        anchor=anchor,
    )
    position_ceiling = _position_saturation_ceiling(
        gt_positions,
        args.saturation_derangements,
    )
    frame_ceiling = _frame_saturation_ceiling(
        gt_frames,
        args.saturation_derangements,
    )

    sources = {
        "simulator": {
            "position": simulator_position,
            "frame": simulator_frame,
        },
        "direct_g": {
            "position": direct_position,
            "frame": direct_frame,
        },
    }
    if every_step_position is not None and every_step_frame is not None:
        sources["direct_g_every_step"] = {
            "position": every_step_position,
            "frame": every_step_frame,
        }
    curve_rows = []
    summary_rows = []
    subset_stats = {}
    for subset, mask in masks.items():
        if not bool(mask.any()):
            continue
        stats = {}
        for source, metrics in sources.items():
            stats[source] = {}
            for metric in ("position", "frame"):
                mean, lower, upper = _curve_statistics(
                    metrics[metric],
                    mask,
                    bootstrap_samples=int(args.bootstrap_samples),
                    seed=_seed_for(args.bootstrap_seed, subset, source, metric),
                )
                stats[source][f"{metric}_mean"] = mean
                stats[source][f"{metric}_lower"] = lower
                stats[source][f"{metric}_upper"] = upper
                ceiling = (
                    position_ceiling if metric == "position" else frame_ceiling
                )
                for scale_index, scale in enumerate(scales):
                    t90 = persistent_saturation_time(
                        mean[scale_index],
                        ceiling,
                        persistence=int(args.saturation_persistence),
                    )
                    summary_rows.append(
                        {
                            "subset": subset,
                            "num_episodes": int(mask.sum()),
                            "source": source,
                            "metric": metric,
                            "residual_scale": float(scale),
                            "error_reduction_factor": reduction_factor(scale),
                            "mean_over_time": float(mean[scale_index].mean()),
                            "final": float(mean[scale_index, -1]),
                            "auc": float(np.trapz(mean[scale_index])),
                            "persistent_t90": t90,
                        }
                    )
                    for timestep in range(num_steps):
                        curve_rows.append(
                            {
                                "subset": subset,
                                "num_episodes": int(mask.sum()),
                                "source": source,
                                "metric": metric,
                                "residual_scale": float(scale),
                                "relative_timestep": timestep,
                                "mean": float(mean[scale_index, timestep]),
                                "ci95_lower": float(
                                    lower[scale_index, timestep]
                                ),
                                "ci95_upper": float(
                                    upper[scale_index, timestep]
                                ),
                                "saturation_ceiling": float(
                                    ceiling[timestep]
                                ),
                            }
                        )
        subset_stats[subset] = stats
        subset_dir = args.output_dir / f"subset={subset}"
        _plot_overview(
            out_path=subset_dir / "scaled_residual_response_overview.png",
            subset=subset,
            scales=scales,
            stats=stats,
            position_ceiling=position_ceiling,
            frame_ceiling=frame_ceiling,
            persistence=int(args.saturation_persistence),
        )

    all_stats = subset_stats["all"]
    _plot_source_comparison(
        out_path=args.output_dir / "simulator_vs_G_position_response.png",
        metric_name="position MSE",
        scales=scales,
        simulator=all_stats["simulator"]["position_mean"],
        direct_g=all_stats["direct_g"]["position_mean"],
        direct_label="direct G, first-step intervention",
        title="Simulator versus direct-G position MSE response, first step",
    )
    _plot_source_comparison(
        out_path=(
            args.output_dir
            / "simulator_vs_G_position_response_first_timestep.png"
        ),
        metric_name="position MSE",
        scales=scales,
        simulator=all_stats["simulator"]["position_mean"],
        direct_g=all_stats["direct_g"]["position_mean"],
        direct_label="direct G, first-step intervention",
        title="Simulator versus direct-G position MSE response, first step",
    )
    _plot_source_comparison(
        out_path=args.output_dir / "simulator_vs_G_frame_response.png",
        metric_name="frame MSE",
        scales=scales,
        simulator=all_stats["simulator"]["frame_mean"],
        direct_g=all_stats["direct_g"]["frame_mean"],
        direct_label="direct G, first-step intervention",
        title="Simulator versus direct-G frame MSE response, first step",
    )
    _plot_source_comparison(
        out_path=(
            args.output_dir
            / "simulator_vs_G_frame_response_first_timestep.png"
        ),
        metric_name="frame MSE",
        scales=scales,
        simulator=all_stats["simulator"]["frame_mean"],
        direct_g=all_stats["direct_g"]["frame_mean"],
        direct_label="direct G, first-step intervention",
        title="Simulator versus direct-G frame MSE response, first step",
    )
    if "direct_g_every_step" in all_stats:
        _plot_source_comparison(
            out_path=(
                args.output_dir
                / "simulator_vs_G_position_response_every_timestep.png"
            ),
            metric_name="position MSE",
            scales=scales,
            simulator=all_stats["simulator"]["position_mean"],
            direct_g=all_stats["direct_g_every_step"]["position_mean"],
            direct_label="direct G, every-step intervention",
            title=(
                "Simulator versus direct-G position MSE response, "
                "every step"
            ),
        )
        _plot_source_comparison(
            out_path=(
                args.output_dir
                / "simulator_vs_G_frame_response_every_timestep.png"
            ),
            metric_name="frame MSE",
            scales=scales,
            simulator=all_stats["simulator"]["frame_mean"],
            direct_g=all_stats["direct_g_every_step"]["frame_mean"],
            direct_label="direct G, every-step intervention",
            title=(
                "Simulator versus direct-G frame MSE response, every step"
            ),
        )
    _plot_ratio_heatmap(
        args.output_dir / "G_over_simulator_error_ratio_heatmap.png",
        scales,
        all_stats["direct_g"]["position_mean"],
        all_stats["simulator"]["position_mean"],
    )
    _plot_response_by_scale(
        args.output_dir / "response_vs_scale_selected_times.png",
        scales,
        all_stats["simulator"]["position_mean"],
        all_stats["direct_g"]["position_mean"],
    )
    _plot_local_exponent(
        args.output_dir / "local_scaling_exponent.png",
        scales,
        all_stats["simulator"]["position_mean"],
        all_stats["direct_g"]["position_mean"],
    )
    _write_csv(args.output_dir / "scaled_response_curves.csv", curve_rows)
    _write_csv(args.output_dir / "scaled_response_metrics.csv", summary_rows)
    reference_payload = {
        "scales": scales,
        "episode_indices": episode_ids,
        "excluded_episode_indices": np.asarray(
            sorted(excluded_episode_ids),
            dtype=np.int64,
        ),
        "position_saturation_ceiling": position_ceiling,
        "frame_saturation_ceiling": frame_ceiling,
        "simulator_position_mse_curves": simulator_position,
        "simulator_frame_mse_curves": simulator_frame,
        "direct_g_position_mse_curves": direct_position,
        "direct_g_frame_mse_curves": direct_frame,
    }
    if every_step_position is not None and every_step_frame is not None:
        reference_payload.update(
            {
                "direct_g_every_step_position_mse_curves": (
                    every_step_position
                ),
                "direct_g_every_step_frame_mse_curves": every_step_frame,
            }
        )
    np.savez_compressed(
        args.output_dir / "scaled_response_reference.npz",
        **reference_payload,
    )

    dashboards = _render_qualitative_dashboards(
        direct_dir=args.direct_dir,
        simulator_frame_paths=simulator_frame_paths,
        residuals=residuals,
        residual_rows=residual_rows,
        anchor=anchor,
        output_dir=args.output_dir / "qualitative",
    )
    all_rows = [
        row
        for row in summary_rows
        if row["subset"] == "all" and row["metric"] == "position"
    ]
    lookup = {
        (row["source"], float(row["residual_scale"])): row
        for row in all_rows
    }
    lines = [
        "# First-Step Residual-Scaling Diagnostic",
        "",
        f"- First forecast array index: `{anchor}`",
        f"- One-based frame: `{anchor + 1}`",
        f"- Evaluation states: `{num_steps}`",
        f"- Episodes: `{len(episode_ids)}`",
        (
            "- Excluded episodes: `"
            + (
                ", ".join(str(value) for value in sorted(excluded_episode_ids))
                if excluded_episode_ids
                else "none"
            )
            + "`"
        ),
        (
            "- Residual scales: `"
            + ", ".join(f"{value:g}" for value in scales)
            + "`"
        ),
        "",
        "## Position Response",
        "",
        "| alpha | reduction factor | simulator mean | direct G mean | "
        "simulator T90 | direct G T90 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scale in scales:
        sim = lookup[("simulator", float(scale))]
        direct_row = lookup[("direct_g", float(scale))]
        factor = reduction_factor(float(scale))
        factor_text = "inf" if math.isinf(factor) else f"{factor:.3f}"
        lines.append(
            f"| {scale:g} | {factor_text} | "
            f"{sim['mean_over_time']:.4f} | "
            f"{direct_row['mean_over_time']:.4f} | "
            f"{sim['persistent_t90']} | {direct_row['persistent_t90']} |"
        )
    if every_step_position is not None:
        lines.extend(
            [
                "",
                "## Every-Step Direct-G Position Response",
                "",
                "| alpha | mean position MSE | persistent T90 |",
                "| ---: | ---: | ---: |",
            ]
        )
        for scale in scales:
            row = lookup[("direct_g_every_step", float(scale))]
            lines.append(
                f"| {scale:g} | {row['mean_over_time']:.4f} | "
                f"{row['persistent_t90']} |"
            )
    lines.extend(
        [
            "",
            "## Subsets",
            "",
            "| subset | episodes |",
            "| --- | ---: |",
        ]
    )
    for subset, mask in masks.items():
        lines.append(f"| {subset.replace('_', ' ')} | {int(mask.sum())} |")
    if dashboards:
        lines.extend(["", "## Qualitative Dashboards", ""])
        lines.extend(f"- `{path}`" for path in dashboards)
    (args.output_dir / "scaled_response_summary.md").write_text(
        "\n".join(lines) + "\n"
    )
    metadata = {
        "simulator_dir": str(args.simulator_dir),
        "direct_dir": str(args.direct_dir),
        "direct_every_step_dir": (
            None
            if args.direct_every_step_dir is None
            else str(args.direct_every_step_dir)
        ),
        "residual_input": str(args.residual_input),
        "output_dir": str(args.output_dir),
        "cell": args.cell,
        "source": args.source,
        "mode": args.mode,
        "anchor_array_index": anchor,
        "forecast_step": 1,
        "excluded_episode_ids": sorted(excluded_episode_ids),
        "scales": scales.tolist(),
        "bootstrap_samples": int(args.bootstrap_samples),
        "saturation_derangements": int(args.saturation_derangements),
        "saturation_persistence": int(args.saturation_persistence),
        "qualitative_dashboards": dashboards,
    }
    _write_json(args.output_dir / "scaled_response_metadata.json", metadata)
    print(f"Wrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
