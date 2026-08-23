#!/usr/bin/env python3
"""Evaluate a frozen native-delta DDLP followed by one-shot refinement."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from datasets.get_dataset import get_video_dataset
from eval import eval_ab_prior_rollout as rollout_eval
from eval.eval_full_rollout_mse import build_model as build_prior_model
from eval.eval_full_rollout_mse import load_checkpoint as load_prior_checkpoint
from modules.trajectory_refiner import build_refiner_from_checkpoint
from train_prior_rollout import _sha256_file
from utils.trajectory_refinement import (
    apply_displacement_residual,
    build_refiner_features,
    build_refiner_input_from_z_out,
    decode_refined_positions,
    replace_future_positions,
    require_native_delta_prior,
)


class RefinedRolloutModel(nn.Module):
    """Adapter preserving the evaluator's DDLP interface."""

    def __init__(self, prior, refiner, cond_steps, collect_diagnostics=True):
        super().__init__()
        self.prior = prior
        self.refiner = refiner
        self.cond_steps = int(cond_steps)
        self.collect_diagnostics = bool(collect_diagnostics)
        self.diagnostic_batches = []

    @property
    def n_kp_enc(self):
        return self.prior.n_kp_enc

    @property
    def num_static_frames(self):
        return self.prior.num_static_frames

    def forward(self, *args, **kwargs):
        return self.prior(*args, **kwargs)

    def _record_diagnostics(self, video, inputs, residual, refined_q):
        if not self.collect_diagnostics:
            return
        sequence = self.cond_steps + residual.shape[1]
        posterior = self.prior(
            video[:, :sequence],
            x_prior=video[:, :sequence],
            deterministic=True,
            forward_dyn=False,
            num_static_frames=min(self.num_static_frames, self.cond_steps),
            use_tracking_encoder=True,
            run_dynamics=False,
            offset_scale=1.0,
        )
        posterior_q = posterior["mu_q"].reshape(
            video.shape[0], sequence, self.n_kp_enc, 2
        )
        future = slice(self.cond_steps, sequence)
        previous = slice(self.cond_steps - 1, sequence - 1)
        target_d = posterior_q[:, future] - posterior_q[:, previous]
        target_residual = target_d - inputs["d_prior"]
        correction_norm = torch.linalg.vector_norm(residual, dim=-1)
        displacement_norm = torch.linalg.vector_norm(inputs["d_prior"], dim=-1)
        cosine = torch.nn.functional.cosine_similarity(
            residual,
            target_residual,
            dim=-1,
            eps=1e-8,
        )
        self.diagnostic_batches.append(
            {
                "residual_target_mse": (
                    residual - target_residual
                ).square().mean(dim=(1, 2, 3)).cpu().numpy(),
                "correction_norm": correction_norm.mean(dim=(1, 2)).cpu().numpy(),
                "correction_to_prior_displacement_ratio": (
                    correction_norm.mean(dim=(1, 2))
                    / displacement_norm.mean(dim=(1, 2)).clamp_min(1e-8)
                ).cpu().numpy(),
                "correction_target_cosine": cosine.mean(dim=(1, 2)).cpu().numpy(),
                "prior_to_refined_position_change": (
                    refined_q - inputs["q_prior"]
                ).square().sum(dim=-1).sqrt().mean(dim=(1, 2)).cpu().numpy(),
                "early_position_change": (
                    refined_q[:, : min(5, refined_q.shape[1])]
                    - inputs["q_prior"][:, : min(5, refined_q.shape[1])]
                ).square().sum(dim=-1).sqrt().mean(dim=(1, 2)).cpu().numpy(),
            }
        )

    @torch.inference_mode()
    def sample(
        self,
        x,
        num_steps=10,
        deterministic=True,
        bg_masks_from_fg=False,
        cond_steps=None,
        num_static_frames=None,
        return_z=False,
        detach_z=True,
        decode=True,
        **kwargs,
    ):
        cond_steps = self.cond_steps if cond_steps is None else int(cond_steps)
        if cond_steps != self.cond_steps:
            raise ValueError(
                f"Refiner was configured for cond_steps={self.cond_steps}, got {cond_steps}"
            )
        _, z_out = self.prior.sample(
            x,
            num_steps=num_steps,
            deterministic=deterministic,
            bg_masks_from_fg=bg_masks_from_fg,
            cond_steps=cond_steps,
            num_static_frames=num_static_frames,
            return_z=True,
            detach_z=True,
            decode=False,
            **kwargs,
        )
        inputs = build_refiner_input_from_z_out(z_out, cond_steps, num_steps)
        features = build_refiner_features(inputs)
        residual = self.refiner(features)
        _, refined_q = apply_displacement_residual(
            inputs["q_context_last"], inputs["d_prior"], residual
        )
        self._record_diagnostics(x, inputs, residual, refined_q)
        if decode:
            reconstruction, refined_z = decode_refined_positions(
                self.prior, z_out, refined_q, cond_steps
            )
        else:
            reconstruction = None
            refined_z = replace_future_positions(z_out, refined_q, cond_steps)
        if detach_z:
            refined_z = {key: value.detach() for key, value in refined_z.items()}
        if return_z:
            return reconstruction, refined_z
        return reconstruction


def _summarize_diagnostics(batches):
    if not batches:
        return {}
    names = sorted(batches[0])
    summary = {}
    for name in names:
        values = np.concatenate([np.asarray(batch[name]) for batch in batches])
        summary[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "num_episodes": int(values.size),
        }
    return summary


def _base_args(args):
    return SimpleNamespace(
        repo_dir=args.repo_dir,
        run_root=args.run_root,
        cells=[args.cell],
        stage=args.stage,
        checkpoint=args.prior_checkpoint,
        expected_loaded_checkpoint_epoch=None,
        checkpoint_reference_epoch=None,
        checkpoint_provenance="frozen native-delta prior plus one-shot residual refiner",
        split=args.split,
        dataset_root=args.dataset_root,
        dataset_manifest=None,
        expected_episodes=args.expected_episodes,
        horizon=args.horizon,
        unsupervised_only=False,
        compute_unsupervised_frame_metrics=False,
        cond_steps=args.cond_steps,
        batch_size=args.batch_size,
        device=args.device,
        max_episodes=args.max_episodes,
        episode_ids_file=args.episode_ids_file,
        n_active=args.n_active,
        slot_selection_mode=args.slot_selection_mode,
        slot_nms_distance_px=args.slot_nms_distance_px,
        radius_px=args.radius_px,
        contact_margin_px=args.contact_margin_px,
        metric_batch_size=args.metric_batch_size,
        skip_perceptual=args.skip_perceptual,
        stream_supervised_frame_metrics=True,
        save_supervised_episode_metrics=True,
        no_rendered_frame_metrics=False,
        frame_unsup_bg_threshold=0.12,
        frame_unsup_background_mode="border_median",
        frame_unsup_min_component_area=12.0,
        frame_unsup_expected_components=None,
        frame_unsup_no_components=False,
        save_lite_arrays=True,
        save_episode_diagnostics=False,
        save_perturbation_inputs=False,
        perturbation_input_dir=None,
        no_save_arrays=True,
        merge_root_summary=False,
        skip_root_summary=True,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )


def evaluate(args):
    refiner_path = args.refiner_checkpoint.expanduser().resolve()
    if not refiner_path.is_file():
        raise FileNotFoundError(f"Refiner checkpoint not found: {refiner_path}")
    refiner_payload = torch.load(str(refiner_path), map_location="cpu")
    holder = {}

    def builder(config, device):
        require_native_delta_prior(config)
        prior = build_prior_model(config, device)
        refiner = build_refiner_from_checkpoint(refiner_payload).to(device).eval()
        adapter = RefinedRolloutModel(prior, refiner, args.cond_steps)
        holder["adapter"] = adapter
        return adapter

    def loader(adapter, checkpoint_path, device):
        payload = load_prior_checkpoint(adapter.prior, checkpoint_path, device)
        expected_sha = refiner_payload.get("prior_checkpoint_sha256")
        actual_sha = _sha256_file(checkpoint_path)
        if expected_sha and actual_sha != expected_sha:
            raise RuntimeError(
                "Evaluation prior differs from the refiner's frozen source: "
                f"{actual_sha} != {expected_sha}"
            )
        return payload

    base_args = _base_args(args)
    result = rollout_eval._collect_cell_rollout(
        cell=args.cell,
        args=base_args,
        build_model=builder,
        load_checkpoint=loader,
        get_video_dataset=get_video_dataset,
        slot_selection=__import__("eval.metrics.slot_selection", fromlist=["dummy"]),
    )
    if args.dry_run:
        print(json.dumps(result, indent=2))
        return
    config, arrays, metadata, precomputed = result
    metadata.update(
        {
            "cell": args.label,
            "prior_cell": args.cell,
            "refiner_checkpoint": str(refiner_path),
            "refiner_checkpoint_epoch": refiner_payload.get("epoch"),
            "refiner_mode": refiner_payload.get("refiner_mode"),
            "refiner_horizon": refiner_payload.get("refiner_horizon"),
            "refiner_architecture": refiner_payload.get("refiner_architecture"),
            "all_slots_refined": True,
            "active_slot_mask": None,
        }
    )
    cell_dir = args.output_dir / args.label
    cell_dir.mkdir(parents=True, exist_ok=True)
    rollout_eval._write_json(cell_dir / "metadata.json", metadata)
    lite_keys = [
        "pred_q_all_latent_yx",
        "pred_q_all_px_xy",
        "active_slot_ids",
        "episode_indices",
        "gt_pos_px_xy",
    ]
    np.savez_compressed(
        cell_dir / "rollout_lite_arrays.npz",
        **{key: arrays[key] for key in lite_keys if key in arrays},
    )
    summary = rollout_eval._compute_and_write_metrics(
        cell_dir, arrays, metadata, base_args, precomputed=precomputed
    )
    diagnostics = _summarize_diagnostics(holder["adapter"].diagnostic_batches)
    rollout_eval._write_json(cell_dir / "refiner_diagnostics.json", diagnostics)
    summary["refiner"] = diagnostics
    rollout_eval._write_json(cell_dir / "rollout_eval_summary.json", summary)
    rollout_eval._write_json(args.output_dir / f"{args.label}_summary.json", summary)
    print(f"Wrote refined rollout evaluation to {cell_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path("/data2/users/lr4617/ddlp_minimal_equivariant"),
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--stage", default="stage1")
    parser.add_argument("--prior-checkpoint", default="best_lpips")
    parser.add_argument("--refiner-checkpoint", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--split", default="valid", choices=["valid", "val", "test"])
    parser.add_argument("--expected-episodes", type=int)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--cond-steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--metric-batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--episode-ids-file", type=Path)
    parser.add_argument("--n-active", type=int, default=3)
    parser.add_argument(
        "--slot-selection-mode", choices=["nms", "direct"], default="nms"
    )
    parser.add_argument("--slot-nms-distance-px", type=float, default=8.0)
    parser.add_argument("--radius-px", type=float, default=4.0)
    parser.add_argument("--contact-margin-px", type=float, default=1.0)
    parser.add_argument("--skip-perceptual", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
