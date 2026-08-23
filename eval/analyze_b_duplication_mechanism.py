#!/usr/bin/env python3
"""Causal latent ablations for cell-B long-horizon object duplication.

The probe leaves the checkpoint unchanged.  It first produces one deterministic
cell-B latent rollout, then decodes counterfactual versions of that same
position trajectory:

* redundant slots masked only at rendering time,
* future presence frozen at the last conditioning frame,
* scale, content, or all non-position attributes frozen,
* the attribute prior re-run while dormant-slot (or every-slot) positions are
  held fixed only in the attribute-prior input,
* a true three-particle position rollout using only the slots selected during
  burn-in, followed by redundant-slot masking in the decoder.

This distinguishes spatial unmasking by position drift from a learned
position-conditioned change in presence/appearance, and distinguishes
render-time masking from removal of redundant particles from the dynamics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader, Subset


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = (
    REPO_DIR / "outputs/matrix_a_g/balls/B/seed_0/stage1"
)
DEFAULT_CHECKPOINT = DEFAULT_RUN_DIR / "saves/stage1_native_best_lpips.pth"
DEFAULT_OUTPUT_DIR = (
    REPO_DIR
    / "outputs/matrix_a_g/balls/rollout_eval_long_horizon_960"
    / "B_duplication_mechanism"
)

WINDOWS = (
    ("conditioning", 0, 10),
    ("short_10_100", 10, 100),
    ("early_long_100_240", 100, 240),
    ("late_long_240_end", 240, None),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", choices=("valid", "val", "test"), default="test")
    parser.add_argument("--horizon", type=int, default=360)
    parser.add_argument("--cond-steps", type=int, default=10)
    parser.add_argument("--max-episodes", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--decode-time-chunk", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-active", type=int, default=3)
    parser.add_argument("--slot-nms-distance-px", type=float, default=8.0)
    parser.add_argument("--background-threshold", type=float, default=0.12)
    parser.add_argument("--min-component-area", type=float, default=12.0)
    parser.add_argument(
        "--motion-only-active-dynamics",
        action="store_true",
        help=(
            "Skip image decoding and compare selected-slot motion in the "
            "baseline six-particle rollout against a three-particle rollout."
        ),
    )
    return parser.parse_args()


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_config(run_dir):
    with (run_dir / "hparams.json").open() as handle:
        return json.load(handle)


def _pad_video(video, horizon):
    if video.shape[1] >= horizon:
        return video[:, :horizon]
    pad = video[:, -1:].expand(-1, horizon - video.shape[1], -1, -1, -1)
    return torch.cat([video, pad], dim=1)


def _slot_masks(active_ids, num_slots, device):
    active = torch.zeros(
        active_ids.shape[0], num_slots, device=device, dtype=torch.bool
    )
    active.scatter_(
        1,
        torch.as_tensor(active_ids, device=device, dtype=torch.long),
        True,
    )
    return active, ~active


def _freeze_future(value, cond_steps):
    output = value.clone()
    output[:, cond_steps:] = value[:, cond_steps - 1 : cond_steps].expand(
        -1,
        value.shape[1] - cond_steps,
        *([-1] * (value.ndim - 2)),
    )
    return output


def _variant_latents(
    base,
    variant,
    cond_steps,
    inactive_mask,
    model,
    position_counterfactuals,
):
    values = {key: value.clone() for key, value in base.items()}
    if variant in position_counterfactuals:
        values["z_pos"] = position_counterfactuals[variant].clone()
        if variant == "position_active_only_dynamics":
            future = values["z_obj_on"][:, cond_steps:]
            future.masked_fill_(inactive_mask[:, None, :], 0.0)
        return values
    if variant == "baseline":
        return values
    if variant == "inactive_masked":
        future = values["z_obj_on"][:, cond_steps:]
        future.masked_fill_(inactive_mask[:, None, :], 0.0)
        return values
    if variant == "presence_frozen":
        values["z_obj_on"] = _freeze_future(values["z_obj_on"], cond_steps)
        return values
    if variant == "scale_frozen":
        values["z_scale"] = _freeze_future(values["z_scale"], cond_steps)
        return values
    if variant == "features_frozen":
        values["z_features"] = _freeze_future(values["z_features"], cond_steps)
        return values
    if variant == "all_attributes_frozen":
        for key in (
            "z_scale",
            "z_obj_on",
            "z_depth",
            "z_features",
            "z_bg_features",
        ):
            values[key] = _freeze_future(values[key], cond_steps)
        return values
    if variant not in {"attribute_q_inactive_fixed", "attribute_q_all_fixed"}:
        raise ValueError(f"Unknown variant: {variant}")

    q_for_attributes = values["z_pos"].clone()
    if variant == "attribute_q_all_fixed":
        q_for_attributes[:, cond_steps:] = q_for_attributes[
            :, cond_steps - 1 : cond_steps
        ].expand(
            -1,
            q_for_attributes.shape[1] - cond_steps,
            -1,
            -1,
        )
    else:
        future_q = q_for_attributes[:, cond_steps:]
        fixed_q = q_for_attributes[
            :, cond_steps - 1 : cond_steps
        ].expand(
            -1,
            q_for_attributes.shape[1] - cond_steps,
            -1,
            -1,
        )
        future_q.copy_(
            torch.where(
                inactive_mask[:, None, :, None],
                fixed_q,
                future_q,
            )
        )
    (
        values["z_scale"],
        values["z_obj_on"],
        values["z_depth"],
        values["z_features"],
        values["z_bg_features"],
    ) = model.attribute_dyn_module.sample_with_positions(
        q_for_attributes,
        base["z_scale"][:, :cond_steps],
        base["z_obj_on"][:, :cond_steps],
        base["z_depth"][:, :cond_steps],
        base["z_features"][:, :cond_steps],
        base["z_bg_features"][:, :cond_steps],
        steps=base["z_pos"].shape[1] - cond_steps,
        deterministic=True,
    )
    return values


def _paired_active_indices(q, active_mask, cond_steps):
    """Map every redundant slot to its nearest selected slot at burn-in."""
    reference = q[:, cond_steps - 1]
    distance = torch.linalg.vector_norm(
        reference[:, :, None] - reference[:, None, :],
        dim=-1,
    )
    distance = distance.masked_fill(~active_mask[:, None, :], float("inf"))
    pair_ids = distance.argmin(dim=-1)
    slot_ids = torch.arange(q.shape[2], device=q.device)[None]
    return torch.where(active_mask, slot_ids, pair_ids)


def _copy_redundant_from_pair(value, inactive_mask, pair_ids, *, slot_dim):
    gather_shape = list(value.shape)
    gather_shape[slot_dim] = pair_ids.shape[1]
    index_shape = [pair_ids.shape[0]] + [1] * (value.ndim - 1)
    index_shape[slot_dim] = pair_ids.shape[1]
    index = pair_ids.view(*index_shape).expand(*gather_shape)
    paired = torch.gather(value, slot_dim, index)
    mask_shape = [inactive_mask.shape[0]] + [1] * (value.ndim - 1)
    mask_shape[slot_dim] = inactive_mask.shape[1]
    mask = inactive_mask.view(*mask_shape)
    return torch.where(mask, paired, value)


def _gather_selected_slots(value, active_ids, *, slot_dim):
    gather_shape = list(value.shape)
    gather_shape[slot_dim] = active_ids.shape[1]
    index_shape = [active_ids.shape[0]] + [1] * (value.ndim - 1)
    index_shape[slot_dim] = active_ids.shape[1]
    index = active_ids.view(*index_shape).expand(*gather_shape)
    return torch.gather(value, slot_dim, index)


def _scatter_selected_slots(value, selected, active_ids, *, slot_dim):
    output = value.clone()
    index_shape = [active_ids.shape[0]] + [1] * (value.ndim - 1)
    index_shape[slot_dim] = active_ids.shape[1]
    index = active_ids.view(*index_shape).expand_as(selected)
    return output.scatter(slot_dim, index, selected)


def _position_counterfactuals(
    model,
    base,
    *,
    cond,
    cond_steps,
    num_static_frames,
    active_ids,
    inactive_mask,
    pair_ids,
    active_only=False,
):
    """Re-run only B's position prior under duplicate-pair interventions."""
    q_context = base["z_pos"][:, :cond_steps]
    scale_static = base["z_scale"][
        :, :num_static_frames
    ].mean(dim=1)
    content_static = base["z_features"][:, cond_steps - 1]

    def flatten(name):
        value = base[name][:, :cond_steps]
        return value.reshape(-1, *value.shape[2:])

    foreground = model.fg_module.decode_all(
        flatten("z_pos"),
        flatten("z_features"),
        flatten("z_obj_on"),
        z_depth=flatten("z_depth"),
        z_scale=flatten("z_scale"),
    )
    bg_mask = foreground["bg_mask"].view(
        q_context.shape[0],
        cond_steps,
        *foreground["bg_mask"].shape[1:],
    )
    environment_tokens = None
    if hasattr(model.position_dyn_module, "encode_environment"):
        environment_tokens = model.position_dyn_module.encode_environment(
            cond[:, :num_static_frames],
            bg_mask[:, :num_static_frames],
        )

    q_snapped = _copy_redundant_from_pair(
        q_context,
        inactive_mask,
        pair_ids,
        slot_dim=2,
    )
    scale_paired = _copy_redundant_from_pair(
        scale_static,
        inactive_mask,
        pair_ids,
        slot_dim=1,
    )
    content_paired = _copy_redundant_from_pair(
        content_static,
        inactive_mask,
        pair_ids,
        slot_dim=1,
    )

    def rollout(q, scale, content):
        return model.position_dyn_module.sample(
            q,
            steps=base["z_pos"].shape[1] - cond_steps,
            scale=scale,
            content=content,
            environment_tokens=environment_tokens,
            deterministic=True,
        )

    q_active = _gather_selected_slots(
        q_context,
        active_ids,
        slot_dim=2,
    )
    scale_active = _gather_selected_slots(
        scale_static,
        active_ids,
        slot_dim=1,
    )
    content_active = _gather_selected_slots(
        content_static,
        active_ids,
        slot_dim=1,
    )
    active_rollout = rollout(q_active, scale_active, content_active)
    active_output = _scatter_selected_slots(
        base["z_pos"],
        active_rollout,
        active_ids,
        slot_dim=2,
    )
    if active_only:
        del foreground, bg_mask
        return {"position_active_only_dynamics": active_output}, math.nan

    output = {
        "position_q_history_snapped": rollout(
            q_snapped,
            scale_static,
            content_static,
        ),
        "position_static_attrs_paired": rollout(
            q_context,
            scale_paired,
            content_paired,
        ),
        "position_q_and_attrs_paired": rollout(
            q_snapped,
            scale_paired,
            content_paired,
        ),
        "position_active_only_dynamics": active_output,
    }
    replay = rollout(q_context, scale_static, content_static)
    replay_error = float(
        (replay - base["z_pos"]).abs().max().detach().cpu()
    )
    del foreground, bg_mask, replay
    return output, replay_error


def _gather_active_numpy(q, active_ids):
    return np.stack(
        [
            q[episode][:, active_ids[episode]]
            for episode in range(q.shape[0])
        ],
        axis=0,
    )


def _motion_summary(q, active_ids, *, cond_steps, pixel_scale):
    position = _gather_active_numpy(
        np.asarray(q, dtype=np.float32),
        np.asarray(active_ids, dtype=np.int64),
    )
    position = position * float(pixel_scale)
    velocity = np.diff(position, axis=1)
    speed = np.linalg.norm(velocity, axis=-1)
    kinetic = 0.5 * np.square(speed).sum(axis=-1)
    post_start = min(int(cond_steps), speed.shape[1] - 1)
    post_end = min(post_start + 10, speed.shape[1])
    late_start = min(240, speed.shape[1] - 1)

    speed_initial = float(speed[:, 0].mean())
    speed_post = float(speed[:, post_start:post_end].mean())
    speed_late = float(speed[:, late_start:].mean())
    speed_final = float(speed[:, -1].mean())
    kinetic_initial = float(kinetic[:, 0].mean())
    kinetic_post = float(kinetic[:, post_start:post_end].mean())
    kinetic_late = float(kinetic[:, late_start:].mean())
    kinetic_final = float(kinetic[:, -1].mean())
    eps = 1.0e-8
    return {
        "speed_initial_t0_t1": speed_initial,
        "speed_postcond_t10_t19": speed_post,
        "speed_late_t240_end": speed_late,
        "speed_final": speed_final,
        "speed_final_over_initial": speed_final / (speed_initial + eps),
        "speed_final_over_postcond": speed_final / (speed_post + eps),
        "kinetic_initial_t0_t1": kinetic_initial,
        "kinetic_postcond_t10_t19": kinetic_post,
        "kinetic_late_t240_end": kinetic_late,
        "kinetic_final": kinetic_final,
        "kinetic_final_over_initial": kinetic_final
        / (kinetic_initial + eps),
        "kinetic_final_over_postcond": kinetic_final
        / (kinetic_post + eps),
    }


def _cohort_motion_metrics(
    saved,
    *,
    num_batches,
    cond_steps,
    pixel_scale,
):
    baseline_q = np.concatenate(
        [
            saved[f"batch_{batch_index:03d}_z_pos"]
            for batch_index in range(num_batches)
        ],
        axis=0,
    )
    active_only_q = np.concatenate(
        [
            saved[
                f"batch_{batch_index:03d}_"
                "position_active_only_dynamics_z_pos"
            ]
            for batch_index in range(num_batches)
        ],
        axis=0,
    )
    active_ids = np.concatenate(
        [
            saved[f"batch_{batch_index:03d}_active_slot_ids"]
            for batch_index in range(num_batches)
        ],
        axis=0,
    )
    baseline_motion = _motion_summary(
        baseline_q,
        active_ids,
        cond_steps=cond_steps,
        pixel_scale=pixel_scale,
    )
    return {
        "baseline_six_particle_dynamics": baseline_motion,
        "decoder_mask_only": dict(baseline_motion),
        "position_active_only_dynamics": _motion_summary(
            active_only_q,
            active_ids,
            cond_steps=cond_steps,
            pixel_scale=pixel_scale,
        ),
    }


def _paired_distances(q, inactive_mask, pair_ids, *, pixel_scale):
    paired_q = _copy_redundant_from_pair(
        q,
        inactive_mask,
        pair_ids,
        slot_dim=2,
    )
    distance = (
        torch.linalg.vector_norm(q - paired_q, dim=-1)
        * float(pixel_scale)
    )
    return _gather_slot_group(
        distance.detach().cpu().numpy(),
        inactive_mask.detach().cpu().numpy(),
    )


def _decode_metrics(
    model,
    values,
    *,
    time_chunk,
    background_threshold,
    min_component_area,
    n_expected_objects,
):
    from eval.metrics.frame_unsupervised import _compute_frame_metric_arrays

    episodes, horizon, slots = values["z_pos"].shape[:3]
    metric_names = (
        "visible_component_count",
        "extra_component_rate",
        "foreground_area_px",
        "mean_component_area_px",
        "mean_component_aspect_ratio",
        "edge_energy",
    )
    metrics = {
        name: np.full((episodes, horizon), np.nan, dtype=np.float32)
        for name in metric_names
    }
    alpha_mass = np.full(
        (episodes, horizon, slots), np.nan, dtype=np.float32
    )
    for start in range(0, horizon, time_chunk):
        end = min(horizon, start + time_chunk)
        length = end - start

        def flatten(name):
            value = values[name][:, start:end]
            return value.reshape(episodes * length, *value.shape[2:])

        decoded = model.decode_all(
            flatten("z_pos"),
            flatten("z_features"),
            flatten("z_bg_features"),
            flatten("z_obj_on"),
            z_depth=flatten("z_depth"),
            z_scale=flatten("z_scale"),
        )
        frames = (
            decoded["rec"]
            .clamp(0.0, 1.0)
            .view(episodes, length, *decoded["rec"].shape[1:])
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        batch_metrics = _compute_frame_metric_arrays(
            frames,
            n_expected_objects=n_expected_objects,
            background_threshold=background_threshold,
            min_component_area=min_component_area,
            compute_components=True,
        )
        for name in metric_names:
            metrics[name][:, start:end] = batch_metrics[name]
        alpha = decoded["alpha_masks"].view(
            episodes,
            length,
            slots,
            *decoded["alpha_masks"].shape[-2:],
        )
        alpha_mass[:, start:end] = (
            alpha.sum(dim=(-2, -1)).detach().cpu().numpy().astype(np.float32)
        )
        del decoded, frames, batch_metrics, alpha
    return metrics, alpha_mass


def _gather_slot_group(values, mask):
    values = np.asarray(values)
    mask = np.asarray(mask, dtype=bool)
    if values.ndim != 3 or mask.shape != (values.shape[0], values.shape[2]):
        raise ValueError(f"Cannot gather values {values.shape} with mask {mask.shape}")
    return values.transpose(0, 2, 1)[mask]


def _window_rows(
    variant,
    metrics,
    alpha_mass,
    obj_on,
    active_mask,
    paired_distance,
    horizon,
):
    rows = []
    for label, start, requested_end in WINDOWS:
        end = horizon if requested_end is None else min(horizon, requested_end)
        if start >= end:
            continue
        row = {
            "variant": variant,
            "window": label,
            "start": start,
            "end": end,
        }
        for name, value in metrics.items():
            row[name] = float(np.nanmean(value[:, start:end]))
        row["inactive_alpha_mass"] = float(
            np.nanmean(_gather_slot_group(alpha_mass[:, start:end], ~active_mask))
        )
        row["active_alpha_mass"] = float(
            np.nanmean(_gather_slot_group(alpha_mass[:, start:end], active_mask))
        )
        row["inactive_presence"] = float(
            np.nanmean(_gather_slot_group(obj_on[:, start:end], ~active_mask))
        )
        row["active_presence"] = float(
            np.nanmean(_gather_slot_group(obj_on[:, start:end], active_mask))
        )
        distance = paired_distance.reshape(
            active_mask.shape[0],
            -1,
            paired_distance.shape[-1],
        )[:, :, start:end]
        row["paired_distance_px"] = float(np.nanmean(distance))
        row["paired_separation_rate_gt8px"] = float(
            np.nanmean(distance > 8.0)
        )
        row["paired_separation_rate_gt12px"] = float(
            np.nanmean(distance > 12.0)
        )
        separated_pairs = (distance > 8.0).sum(axis=1).reshape(-1)
        extra_components = np.maximum(
            metrics["visible_component_count"][:, start:end] - 3.0,
            0.0,
        ).reshape(-1)
        row["separated_pairs_vs_extra_components_pearson_r"] = _safe_corr(
            separated_pairs,
            extra_components,
        )["pearson_r"]
        rows.append(row)
    return rows


def _safe_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]
    y = y[keep]
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return {
            "n": int(x.size),
            "pearson_r": math.nan,
            "pearson_p": math.nan,
            "spearman_r": math.nan,
            "spearman_p": math.nan,
        }
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    pearson_r, pearson_p = pearson
    spearman_r, spearman_p = spearman
    return {
        "n": int(x.size),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
    }


def _latent_correlations(base, alpha_mass, active_mask, cond_steps):
    q = base["z_pos"].detach().cpu().numpy()
    obj_on = base["z_obj_on"].detach().cpu().numpy()
    displacement = np.linalg.norm(
        q - q[:, cond_steps - 1 : cond_steps],
        axis=-1,
    )
    inactive = ~active_mask
    inactive_disp_final = displacement[:, -1][inactive]
    inactive_disp_max = displacement[:, cond_steps:].max(axis=1)[inactive]
    inactive_presence_gain = (
        obj_on[:, -1] - obj_on[:, cond_steps - 1]
    )[inactive]
    inactive_alpha_gain = (
        alpha_mass[:, -1] - alpha_mass[:, cond_steps - 1]
    )[inactive]
    return {
        "final_displacement_vs_final_presence_gain": _safe_corr(
            inactive_disp_final, inactive_presence_gain
        ),
        "final_displacement_vs_final_alpha_gain": _safe_corr(
            inactive_disp_final, inactive_alpha_gain
        ),
        "max_displacement_vs_final_presence_gain": _safe_corr(
            inactive_disp_max, inactive_presence_gain
        ),
        "max_displacement_vs_final_alpha_gain": _safe_corr(
            inactive_disp_max, inactive_alpha_gain
        ),
    }


def _build_report(metadata, rows, correlations, motion_metrics):
    by_variant = {}
    for row in rows:
        by_variant[(row["variant"], row["window"])] = row

    def value(variant, window, metric):
        return by_variant[(variant, window)][metric]

    variants = []
    for variant in dict.fromkeys(row["variant"] for row in rows):
        if (variant, "late_long_240_end") not in by_variant:
            continue
        variants.append(
            [
                variant,
                f"{value(variant, 'late_long_240_end', 'visible_component_count'):.3f}",
                f"{value(variant, 'late_long_240_end', 'extra_component_rate'):.3f}",
                f"{value(variant, 'late_long_240_end', 'foreground_area_px'):.1f}",
                f"{value(variant, 'late_long_240_end', 'paired_distance_px'):.2f}",
                f"{value(variant, 'late_long_240_end', 'paired_separation_rate_gt8px'):.3f}",
                f"{value(variant, 'late_long_240_end', 'inactive_presence'):.3f}",
            ]
        )
    table = [
        "| variant | visible components | extra rate | foreground px | paired distance px | pairs >8px | dormant presence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    table.extend("| " + " | ".join(row) + " |" for row in variants)
    motion_table = [
        "| motion intervention | late speed (px/frame) | final/early speed | late kinetic energy | final/early kinetic |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant, metric in motion_metrics.items():
        motion_table.append(
            "| "
            + " | ".join(
                [
                    variant,
                    f"{metric['speed_late_t240_end']:.3f}",
                    f"{metric['speed_final_over_postcond']:.3f}",
                    f"{metric['kinetic_late_t240_end']:.3f}",
                    f"{metric['kinetic_final_over_postcond']:.3f}",
                ]
            )
            + " |"
        )

    baseline_short = value(
        "baseline", "short_10_100", "visible_component_count"
    )
    baseline_late = value(
        "baseline", "late_long_240_end", "visible_component_count"
    )
    masked_late = value(
        "inactive_masked", "late_long_240_end", "visible_component_count"
    )
    frozen_presence_late = value(
        "presence_frozen", "late_long_240_end", "visible_component_count"
    )
    static_late = value(
        "all_attributes_frozen",
        "late_long_240_end",
        "visible_component_count",
    )
    fixed_q_late = value(
        "attribute_q_inactive_fixed",
        "late_long_240_end",
        "visible_component_count",
    )
    paired_q_attrs_late = value(
        "position_q_and_attrs_paired",
        "late_long_240_end",
        "visible_component_count",
    )
    baseline_pair_separation = value(
        "baseline",
        "late_long_240_end",
        "paired_separation_rate_gt8px",
    )
    lines = [
        "# Cell-B object-duplication mechanism probe",
        "",
        (
            f"Deterministic test-set checkpoint probe on {metadata['num_episodes']} "
            f"episodes, horizon {metadata['horizon']}, conditioning "
            f"{metadata['cond_steps']} frames."
        ),
        "",
        "## Causal ablations (late window)",
        "",
        *table,
        "",
        "## Direct readout",
        "",
        (
            f"- Baseline visible components rise from {baseline_short:.3f} at "
            f"t=10–99 to {baseline_late:.3f} at t=240–"
            f"{metadata['horizon'] - 1}."
        ),
        (
            f"- Masking only the three conditioning-inactive slots in the "
            f"decoder changes the late count from {baseline_late:.3f} to "
            f"{masked_late:.3f}; this does not alter the six-particle position "
            f"rollout."
        ),
        (
            f"- Freezing only presence gives {frozen_presence_late:.3f}; "
            f"freezing all attributes gives {static_late:.3f}."
        ),
        (
            f"- Holding inactive positions fixed only as inputs to the attribute "
            f"prior gives {fixed_q_late:.3f}; decoded positions remain the "
            f"baseline position rollout."
        ),
        (
            f"- In the baseline, {baseline_pair_separation:.1%} of redundant/"
            f"selected slot pairs are more than 8 px apart in the late window. "
            f"Snapping redundant conditioning histories and copying their paired "
            f"static scale/content before re-running only the position prior gives "
            f"{paired_q_attrs_late:.3f} visible components."
        ),
        (
            f"- The direct position-prior replay differs from `model.sample` by "
            f"at most {metadata['position_replay_max_abs_latent_error']:.3g} "
            f"in normalized latent coordinates."
        ),
        "",
        "## Motion after redundant-slot interventions",
        "",
        *motion_table,
        "",
        (
            "The rendering-only mask necessarily has the same selected-slot "
            "motion as baseline. `position_active_only_dynamics` instead removes "
            "the redundant nodes before the position prior is rolled out and "
            "then renders only the three selected slots."
        ),
        "",
        "## Dormant-slot position/visibility correlations",
        "",
        "```json",
        json.dumps(correlations, indent=2, allow_nan=True),
        "```",
        "",
        "See `window_metrics.csv`, `motion_metrics.json`, "
        "`latent_correlations.json`, and `mechanism_arrays.npz` for the "
        "numerical evidence.",
    ]
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    if args.horizon <= args.cond_steps:
        raise ValueError("--horizon must exceed --cond-steps")
    device = torch.device(args.device)
    config = _load_config(args.run_dir)

    from datasets.get_dataset import get_video_dataset
    from eval.eval_full_rollout_mse import build_model, load_checkpoint
    from eval.metrics import slot_selection

    model = build_model(config, device)
    checkpoint = load_checkpoint(model, args.checkpoint, device)
    model.eval()
    if model.attribute_dyn_module is None:
        raise RuntimeError("Cell-B checkpoint has no factorized attribute prior")

    split = "val" if args.split in {"valid", "val"} else args.split
    dataset = get_video_dataset(
        config["ds"],
        root=config["root"],
        seq_len=min(args.horizon, 100),
        mode=split,
        image_size=int(config["image_size"]),
        dataset_kwargs=config.get("dataset_kwargs"),
    )
    episode_ids = np.arange(
        min(int(args.max_episodes), len(dataset)), dtype=np.int64
    )
    loader = DataLoader(
        Subset(dataset, episode_ids.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    variants = (
        ("position_active_only_dynamics",)
        if args.motion_only_active_dynamics
        else (
            "baseline",
            "inactive_masked",
            "presence_frozen",
            "scale_frozen",
            "features_frozen",
            "all_attributes_frozen",
            "attribute_q_inactive_fixed",
            "attribute_q_all_fixed",
            "position_q_history_snapped",
            "position_static_attrs_paired",
            "position_q_and_attrs_paired",
            "position_active_only_dynamics",
        )
    )
    all_rows = []
    saved = {
        "episode_ids": episode_ids,
    }
    baseline_corr_chunks = []
    replay_errors = []
    offset = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            real_video = batch[0].to(device, non_blocking=True)
            video = _pad_video(real_video, args.horizon)
            cond = video[:, : args.cond_steps].contiguous()
            cond_out = model(
                cond,
                x_prior=cond,
                deterministic=True,
                forward_dyn=False,
                num_static_frames=min(
                    int(config.get("num_static_frames", 4)),
                    args.cond_steps,
                ),
                use_tracking_encoder=True,
                run_dynamics=False,
                offset_scale=1.0,
            )
            batch_size = video.shape[0]
            slots = model.n_kp_enc
            alpha = cond_out["alpha_masks"].view(
                batch_size,
                args.cond_steps,
                slots,
                *cond_out["alpha_masks"].shape[-2:],
            )
            cond_alpha_mass = alpha.sum(dim=(-2, -1)).cpu().numpy()
            cond_q = cond_out["mu_q"].view(
                batch_size, args.cond_steps, slots, 2
            ).cpu().numpy()
            cond_q_px = slot_selection.latent_yx_to_pixel_xy(
                cond_q,
                image_size=int(config["image_size"]),
                kp_range=tuple(config.get("kp_range", (-1, 1))),
            )
            selection = slot_selection.select_active_slots_from_burnin(
                cond_alpha_mass,
                cond_q_px,
                cond_steps=args.cond_steps,
                n_active=args.n_active,
                min_distance_px=args.slot_nms_distance_px,
            )
            active_ids = selection.active_slot_ids
            active_mask, inactive_mask = _slot_masks(
                active_ids, slots, device
            )
            _, z_out = model.sample(
                video,
                cond_steps=args.cond_steps,
                num_steps=args.horizon - args.cond_steps,
                deterministic=True,
                bg_masks_from_fg=False,
                return_z=True,
                detach_z=False,
                decode=False,
            )
            base = {
                key: z_out[key]
                for key in (
                    "z_pos",
                    "z_scale",
                    "z_obj_on",
                    "z_depth",
                    "z_features",
                    "z_bg_features",
                )
            }
            pair_ids = _paired_active_indices(
                base["z_pos"],
                active_mask,
                args.cond_steps,
            )
            num_static_frames = min(
                int(config.get("num_static_frames", 4)),
                args.cond_steps,
            )
            (
                position_counterfactuals,
                replay_error,
            ) = _position_counterfactuals(
                model,
                base,
                cond=cond,
                cond_steps=args.cond_steps,
                num_static_frames=num_static_frames,
                active_ids=torch.as_tensor(
                    active_ids,
                    device=device,
                    dtype=torch.long,
                ),
                inactive_mask=inactive_mask,
                pair_ids=pair_ids,
                active_only=args.motion_only_active_dynamics,
            )
            replay_errors.append(replay_error)
            if args.motion_only_active_dynamics:
                saved[f"batch_{batch_index:03d}_z_pos"] = (
                    base["z_pos"].cpu().numpy().astype(np.float32)
                )
                saved[f"batch_{batch_index:03d}_active_slot_ids"] = (
                    active_ids.astype(np.int64)
                )
                saved[
                    f"batch_{batch_index:03d}_"
                    "position_active_only_dynamics_z_pos"
                ] = (
                    position_counterfactuals[
                        "position_active_only_dynamics"
                    ]
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                offset += batch_size
                del (
                    video,
                    real_video,
                    cond,
                    cond_out,
                    alpha,
                    z_out,
                    base,
                    position_counterfactuals,
                    pair_ids,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            for variant in variants:
                values = _variant_latents(
                    base,
                    variant,
                    args.cond_steps,
                    inactive_mask,
                    model,
                    position_counterfactuals,
                )
                metrics, alpha_mass = _decode_metrics(
                    model,
                    values,
                    time_chunk=args.decode_time_chunk,
                    background_threshold=args.background_threshold,
                    min_component_area=args.min_component_area,
                    n_expected_objects=args.n_active,
                )
                rows = _window_rows(
                    variant,
                    metrics,
                    alpha_mass,
                    values["z_obj_on"].cpu().numpy(),
                    active_mask.cpu().numpy(),
                    _paired_distances(
                        values["z_pos"],
                        inactive_mask,
                        pair_ids,
                        pixel_scale=(
                            (int(config["image_size"]) - 1)
                            / (
                                float(config.get("kp_range", (-1, 1))[1])
                                - float(config.get("kp_range", (-1, 1))[0])
                            )
                        ),
                    ),
                    args.horizon,
                )
                for row in rows:
                    row["batch_index"] = batch_index
                    row["episode_start"] = int(offset)
                    row["episode_end"] = int(offset + batch_size)
                all_rows.extend(rows)
                prefix = f"batch_{batch_index:03d}_{variant}"
                saved[f"{prefix}_visible_component_count"] = metrics[
                    "visible_component_count"
                ]
                saved[f"{prefix}_foreground_area_px"] = metrics[
                    "foreground_area_px"
                ]
                saved[f"{prefix}_alpha_mass"] = alpha_mass
                saved[f"{prefix}_obj_on"] = (
                    values["z_obj_on"].cpu().numpy().astype(np.float32)
                )
                if variant.startswith("position_"):
                    saved[f"{prefix}_z_pos"] = (
                        values["z_pos"].cpu().numpy().astype(np.float32)
                    )
                if variant == "baseline":
                    saved[f"batch_{batch_index:03d}_z_pos"] = (
                        values["z_pos"].cpu().numpy().astype(np.float32)
                    )
                    saved[f"batch_{batch_index:03d}_active_slot_ids"] = (
                        active_ids.astype(np.int64)
                    )
                    baseline_corr_chunks.append(
                        _latent_correlations(
                            base,
                            alpha_mass,
                            active_mask.cpu().numpy(),
                            args.cond_steps,
                        )
                    )
                del values, metrics, alpha_mass
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            offset += batch_size
            del (
                video,
                real_video,
                cond,
                cond_out,
                alpha,
                z_out,
                base,
                position_counterfactuals,
                pair_ids,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.motion_only_active_dynamics:
        pixel_scale = (
            (int(config["image_size"]) - 1)
            / (
                float(config.get("kp_range", (-1, 1))[1])
                - float(config.get("kp_range", (-1, 1))[0])
            )
        )
        motion_metrics = _cohort_motion_metrics(
            saved,
            num_batches=len(loader),
            cond_steps=args.cond_steps,
            pixel_scale=pixel_scale,
        )
        payload = {
            "cell": "B",
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_epoch": (
                checkpoint.get("epoch")
                if isinstance(checkpoint, dict)
                else None
            ),
            "split": split,
            "episode_ids": episode_ids.tolist(),
            "num_episodes": int(episode_ids.size),
            "horizon": int(args.horizon),
            "cond_steps": int(args.cond_steps),
            "active_slot_rule": "conditioning alpha mass plus spatial NMS",
            "interpretation": {
                "decoder_mask_only": (
                    "The redundant slots are hidden only after the original "
                    "six-particle position rollout, so selected-slot motion is "
                    "identical to baseline."
                ),
                "position_active_only_dynamics": (
                    "Only the three burn-in-selected slots are passed through "
                    "the unchanged position prior; redundant nodes cannot send "
                    "pair/contact messages."
                ),
            },
            "motion_metrics": motion_metrics,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / "active_only_motion_metrics.json"
        _write_json(output_path, payload)
        print(output_path)
        return

    # Aggregate batch-level windows with episode-count weighting.
    aggregate_rows = []
    for variant in variants:
        for label, _, _ in WINDOWS:
            selected = [
                row
                for row in all_rows
                if row["variant"] == variant and row["window"] == label
            ]
            if not selected:
                continue
            weights = np.asarray(
                [row["episode_end"] - row["episode_start"] for row in selected],
                dtype=np.float64,
            )
            aggregate = {
                "variant": variant,
                "window": label,
                "start": selected[0]["start"],
                "end": selected[0]["end"],
            }
            for key in selected[0]:
                if key in {
                    "variant",
                    "window",
                    "start",
                    "end",
                    "batch_index",
                    "episode_start",
                    "episode_end",
                }:
                    continue
                aggregate[key] = float(
                    np.average(
                        np.asarray([row[key] for row in selected]),
                        weights=weights,
                    )
                )
            aggregate_rows.append(aggregate)

    # Recompute correlations globally from compact saved batch arrays.
    global_disp = []
    global_disp_max = []
    global_presence = []
    global_alpha = []
    for batch_index in range(len(loader)):
        q = saved[f"batch_{batch_index:03d}_z_pos"]
        active_ids = saved[f"batch_{batch_index:03d}_active_slot_ids"]
        active = np.zeros(q.shape[::2], dtype=bool)
        # q.shape[::2] is [episodes, slots] for [E,T,K,2].
        for episode, ids in enumerate(active_ids):
            active[episode, ids] = True
        inactive = ~active
        obj = saved[f"batch_{batch_index:03d}_baseline_obj_on"]
        alpha = saved[f"batch_{batch_index:03d}_baseline_alpha_mass"]
        disp = np.linalg.norm(
            q - q[:, args.cond_steps - 1 : args.cond_steps],
            axis=-1,
        )
        global_disp.append(disp[:, -1][inactive])
        global_disp_max.append(disp[:, args.cond_steps :].max(axis=1)[inactive])
        global_presence.append(
            (obj[:, -1] - obj[:, args.cond_steps - 1])[inactive]
        )
        global_alpha.append(
            (alpha[:, -1] - alpha[:, args.cond_steps - 1])[inactive]
        )
    global_disp = np.concatenate(global_disp)
    global_disp_max = np.concatenate(global_disp_max)
    global_presence = np.concatenate(global_presence)
    global_alpha = np.concatenate(global_alpha)
    correlations = {
        "final_displacement_vs_final_presence_gain": _safe_corr(
            global_disp, global_presence
        ),
        "final_displacement_vs_final_alpha_gain": _safe_corr(
            global_disp, global_alpha
        ),
        "max_displacement_vs_final_presence_gain": _safe_corr(
            global_disp_max, global_presence
        ),
        "max_displacement_vs_final_alpha_gain": _safe_corr(
            global_disp_max, global_alpha
        ),
    }
    pixel_scale = (
        (int(config["image_size"]) - 1)
        / (
            float(config.get("kp_range", (-1, 1))[1])
            - float(config.get("kp_range", (-1, 1))[0])
        )
    )
    baseline_q = np.concatenate(
        [
            saved[f"batch_{batch_index:03d}_z_pos"]
            for batch_index in range(len(loader))
        ],
        axis=0,
    )
    active_only_q = np.concatenate(
        [
            saved[
                f"batch_{batch_index:03d}_"
                "position_active_only_dynamics_z_pos"
            ]
            for batch_index in range(len(loader))
        ],
        axis=0,
    )
    active_ids_all = np.concatenate(
        [
            saved[f"batch_{batch_index:03d}_active_slot_ids"]
            for batch_index in range(len(loader))
        ],
        axis=0,
    )
    baseline_motion = _motion_summary(
        baseline_q,
        active_ids_all,
        cond_steps=args.cond_steps,
        pixel_scale=pixel_scale,
    )
    motion_metrics = {
        "baseline_six_particle_dynamics": baseline_motion,
        "decoder_mask_only": dict(baseline_motion),
        "position_active_only_dynamics": _motion_summary(
            active_only_q,
            active_ids_all,
            cond_steps=args.cond_steps,
            pixel_scale=pixel_scale,
        ),
    }

    metadata = {
        "cell": "B",
        "run_dir": str(args.run_dir.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": (
            checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
        ),
        "split": split,
        "episode_ids": episode_ids.tolist(),
        "num_episodes": int(episode_ids.size),
        "horizon": int(args.horizon),
        "cond_steps": int(args.cond_steps),
        "n_kp_enc": int(model.n_kp_enc),
        "n_active": int(args.n_active),
        "active_slot_rule": "conditioning alpha mass plus spatial NMS",
        "position_replay_max_abs_latent_error": float(max(replay_errors)),
        "variants": list(variants),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / "metadata.json", metadata)
    _write_csv(args.output_dir / "window_metrics_by_batch.csv", all_rows)
    _write_csv(args.output_dir / "window_metrics.csv", aggregate_rows)
    _write_json(args.output_dir / "motion_metrics.json", motion_metrics)
    _write_json(args.output_dir / "latent_correlations.json", correlations)
    np.savez_compressed(args.output_dir / "mechanism_arrays.npz", **saved)
    (args.output_dir / "report.md").write_text(
        _build_report(
            metadata,
            aggregate_rows,
            correlations,
            motion_metrics,
        ),
        encoding="utf-8",
    )
    print(args.output_dir / "report.md")


if __name__ == "__main__":
    main()
