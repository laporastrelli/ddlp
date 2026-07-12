"""Frame-space rollout metrics."""

from __future__ import annotations

import math

import numpy as np
import torch


def mse_psnr_per_timestep(pred_frames, gt_frames, *, max_value=1.0):
    pred = np.asarray(pred_frames, dtype=np.float32)
    gt = np.asarray(gt_frames, dtype=np.float32)
    if pred.shape != gt.shape:
        raise ValueError(f"pred and gt frames must match, got {pred.shape}, {gt.shape}")
    mse_seq = ((pred - gt) ** 2).mean(axis=tuple(range(2, pred.ndim)))
    mse_t = mse_seq.mean(axis=0)
    mse_std_t = mse_seq.std(axis=0)
    psnr_t = 20.0 * np.log10(float(max_value)) - 10.0 * np.log10(np.maximum(mse_t, 1.0e-12))
    return mse_seq, mse_t, mse_std_t, psnr_t


def _optional_piqa_metrics(pred_frames, gt_frames, *, device="cpu", batch_size=64):
    try:
        from piqa import LPIPS, SSIM
    except Exception:
        return None, "piqa_unavailable"

    pred = torch.as_tensor(pred_frames, dtype=torch.float32)
    gt = torch.as_tensor(gt_frames, dtype=torch.float32)
    if pred.ndim != 5:
        raise ValueError(f"expected [E,T,C,H,W], got {tuple(pred.shape)}")
    episodes, timesteps = pred.shape[:2]
    flat_pred = pred.reshape(episodes * timesteps, *pred.shape[2:])
    flat_gt = gt.reshape(episodes * timesteps, *gt.shape[2:])
    dev = torch.device(device)
    ssim_metric = SSIM(reduction="none").to(dev)
    lpips_metric = LPIPS(network="vgg", reduction="none").to(dev)
    ssim_values = []
    lpips_values = []
    with torch.inference_mode():
        for start in range(0, flat_pred.shape[0], int(batch_size)):
            end = min(start + int(batch_size), flat_pred.shape[0])
            x = flat_pred[start:end].to(dev)
            y = flat_gt[start:end].to(dev)
            ssim_values.append(ssim_metric(x, y).detach().cpu())
            lpips_values.append(lpips_metric(x, y).detach().cpu())
    ssim = torch.cat(ssim_values).reshape(episodes, timesteps).numpy()
    lpips = torch.cat(lpips_values).reshape(episodes, timesteps).numpy()
    return {"ssim": ssim, "lpips": lpips}, None


def compute_frame_metrics(
    pred_frames,
    gt_frames,
    *,
    cond_steps=10,
    device="cpu",
    metric_batch_size=64,
    compute_perceptual=True,
):
    """Compute frame-space metrics per timestep."""
    mse_seq, mse_t, mse_std_t, psnr_t = mse_psnr_per_timestep(pred_frames, gt_frames)
    optional = None
    optional_error = None
    if compute_perceptual:
        optional, optional_error = _optional_piqa_metrics(
            pred_frames,
            gt_frames,
            device=device,
            batch_size=metric_batch_size,
        )

    per_timestep = []
    for t in range(len(mse_t)):
        row = {
            "timestep": int(t),
            "phase": "conditioning" if t < int(cond_steps) else "prediction",
            "mse": float(mse_t[t]),
            "mse_std": float(mse_std_t[t]),
            "psnr": float(psnr_t[t]),
        }
        if optional is not None:
            row["ssim"] = float(optional["ssim"][:, t].mean())
            row["lpips"] = float(optional["lpips"][:, t].mean())
        else:
            row["ssim"] = math.nan
            row["lpips"] = math.nan
        per_timestep.append(row)

    pred_mask = np.arange(len(mse_t)) >= int(cond_steps)
    summary = {
        "mean_mse_all": float(mse_t.mean()),
        "mean_mse_conditioning": float(mse_t[~pred_mask].mean()) if (~pred_mask).any() else math.nan,
        "mean_mse_prediction": float(mse_t[pred_mask].mean()) if pred_mask.any() else math.nan,
        "final_mse": float(mse_t[-1]),
        "mean_psnr_prediction": float(psnr_t[pred_mask].mean()) if pred_mask.any() else math.nan,
        "final_psnr": float(psnr_t[-1]),
        "perceptual_metrics_error": optional_error,
    }
    if optional is not None:
        ssim_t = optional["ssim"].mean(axis=0)
        lpips_t = optional["lpips"].mean(axis=0)
        summary.update(
            {
                "mean_ssim_prediction": float(ssim_t[pred_mask].mean()) if pred_mask.any() else math.nan,
                "final_ssim": float(ssim_t[-1]),
                "mean_lpips_prediction": float(lpips_t[pred_mask].mean()) if pred_mask.any() else math.nan,
                "final_lpips": float(lpips_t[-1]),
            }
        )
    return per_timestep, summary
