"""Frame-space rollout metrics."""

from __future__ import annotations

import math

import numpy as np
import torch


class StreamingFrameMetricsAccumulator:
    """Accumulate supervised frame metrics without retaining decoded videos."""

    def __init__(
        self,
        *,
        horizon,
        cond_steps=10,
        device="cpu",
        metric_batch_size=64,
        compute_perceptual=True,
    ):
        self.horizon = int(horizon)
        self.cond_steps = int(cond_steps)
        self.device = torch.device(device)
        self.metric_batch_size = int(metric_batch_size)
        self.compute_perceptual = bool(compute_perceptual)
        self._episode_indices = []
        self._mse = []
        self._ssim = []
        self._lpips = []
        self._optional_error = None
        self._perceptual_failure_chunks = 0
        self._ssim_metric = None
        self._lpips_metric = None

        if self.compute_perceptual:
            try:
                from piqa import LPIPS, SSIM

                self._ssim_metric = SSIM(reduction="none").to(self.device)
                self._lpips_metric = LPIPS(network="vgg", reduction="none").to(
                    self.device
                )
            except Exception:
                self._optional_error = "piqa_unavailable"

    @staticmethod
    def _flatten_metric(values, expected):
        values = values.detach().float().cpu().reshape(-1).numpy()
        if values.size != int(expected):
            raise ValueError(
                f"Expected {expected} frame-metric values, got {values.shape}"
            )
        return values

    def update(self, pred_frames, gt_frames, *, episode_indices):
        pred = torch.as_tensor(pred_frames, dtype=torch.float32)
        gt = torch.as_tensor(gt_frames, dtype=torch.float32)
        if pred.shape != gt.shape or pred.ndim != 5:
            raise ValueError(
                "pred_frames and gt_frames must match with shape [B,T,C,H,W], "
                f"got {tuple(pred.shape)} and {tuple(gt.shape)}"
            )
        if int(pred.shape[1]) != self.horizon:
            raise ValueError(
                f"Expected horizon {self.horizon}, got {int(pred.shape[1])}"
            )
        episode_indices = np.asarray(episode_indices, dtype=np.int64)
        if episode_indices.shape != (int(pred.shape[0]),):
            raise ValueError(
                "episode_indices must have one value per batch item; got "
                f"{episode_indices.shape} for batch {int(pred.shape[0])}"
            )

        mse = ((pred - gt) ** 2).mean(dim=(2, 3, 4)).cpu().numpy()
        self._episode_indices.append(episode_indices)
        self._mse.append(mse.astype(np.float32, copy=False))

        if self._ssim_metric is None or self._lpips_metric is None:
            return

        flat_pred = pred.reshape(-1, *pred.shape[2:])
        flat_gt = gt.reshape(-1, *gt.shape[2:])
        ssim_values = []
        lpips_values = []
        with torch.inference_mode():
            for start in range(0, flat_pred.shape[0], self.metric_batch_size):
                end = min(start + self.metric_batch_size, flat_pred.shape[0])
                x = flat_pred[start:end].to(self.device)
                y = flat_gt[start:end].to(self.device)
                count = end - start
                finite = torch.isfinite(x).flatten(1).all(dim=1)
                finite &= torch.isfinite(y).flatten(1).all(dim=1)
                finite &= (x >= 0.0).flatten(1).all(dim=1)
                finite &= (x <= 1.0).flatten(1).all(dim=1)
                finite &= (y >= 0.0).flatten(1).all(dim=1)
                finite &= (y <= 1.0).flatten(1).all(dim=1)
                ssim_chunk = np.full(count, np.nan, dtype=np.float32)
                lpips_chunk = np.full(count, np.nan, dtype=np.float32)
                if finite.any():
                    finite_indices = finite.detach().cpu().numpy()
                    finite_count = int(finite.sum().item())
                    try:
                        ssim_chunk[finite_indices] = self._flatten_metric(
                            self._ssim_metric(x[finite], y[finite]), finite_count
                        )
                        lpips_chunk[finite_indices] = self._flatten_metric(
                            self._lpips_metric(x[finite], y[finite]), finite_count
                        )
                    except AssertionError:
                        # PIQA validates its input range internally. Preserve the
                        # rollout and mark this chunk unavailable if that guard
                        # still rejects a numerically unstable generated frame.
                        self._perceptual_failure_chunks += 1
                ssim_values.append(ssim_chunk)
                lpips_values.append(lpips_chunk)
        shape = (int(pred.shape[0]), self.horizon)
        self._ssim.append(np.concatenate(ssim_values).reshape(shape))
        self._lpips.append(np.concatenate(lpips_values).reshape(shape))

    def finalize(self):
        if not self._mse:
            raise ValueError("No frame batches were accumulated")
        episode_metrics = {
            "episode_indices": np.concatenate(self._episode_indices, axis=0),
            "mse": np.concatenate(self._mse, axis=0),
        }
        optional = None
        if self._ssim and self._lpips:
            episode_metrics["ssim"] = np.concatenate(self._ssim, axis=0)
            episode_metrics["lpips"] = np.concatenate(self._lpips, axis=0)
            optional = {
                "ssim": episode_metrics["ssim"],
                "lpips": episode_metrics["lpips"],
            }
        optional_error = self._optional_error
        if self._perceptual_failure_chunks:
            optional_error = (
                "piqa_rejected_invalid_generated_frames:"
                f"{self._perceptual_failure_chunks}_chunks"
            )
        rows, summary = _summarize_episode_frame_metrics(
            episode_metrics["mse"],
            optional=optional,
            optional_error=optional_error,
            cond_steps=self.cond_steps,
        )
        return rows, summary, episode_metrics


def mse_psnr_per_timestep(pred_frames, gt_frames, *, max_value=1.0):
    pred = np.asarray(pred_frames, dtype=np.float32)
    gt = np.asarray(gt_frames, dtype=np.float32)
    if pred.shape != gt.shape:
        raise ValueError(f"pred and gt frames must match, got {pred.shape}, {gt.shape}")
    mse_seq = ((pred - gt) ** 2).mean(axis=tuple(range(2, pred.ndim)))
    mse_t = np.nanmean(mse_seq, axis=0)
    mse_std_t = np.nanstd(mse_seq, axis=0)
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
    mse_seq, _, _, _ = mse_psnr_per_timestep(pred_frames, gt_frames)
    optional = None
    optional_error = None
    if compute_perceptual:
        optional, optional_error = _optional_piqa_metrics(
            pred_frames,
            gt_frames,
            device=device,
            batch_size=metric_batch_size,
        )

    return _summarize_episode_frame_metrics(
        mse_seq,
        optional=optional,
        optional_error=optional_error,
        cond_steps=cond_steps,
    )


def _summarize_episode_frame_metrics(
    mse_seq,
    *,
    optional=None,
    optional_error=None,
    cond_steps=10,
    max_value=1.0,
):
    mse_seq = np.asarray(mse_seq, dtype=np.float32)
    if mse_seq.ndim != 2:
        raise ValueError(f"Expected per-episode MSE [E,T], got {mse_seq.shape}")
    finite = np.isfinite(mse_seq)
    mse_t = np.nanmean(mse_seq, axis=0)
    mse_std_t = np.nanstd(mse_seq, axis=0)
    psnr_t = 20.0 * np.log10(float(max_value)) - 10.0 * np.log10(
        np.maximum(mse_t, 1.0e-12)
    )
    per_timestep = []
    for t in range(len(mse_t)):
        row = {
            "timestep": int(t),
            "phase": "conditioning" if t < int(cond_steps) else "prediction",
            "mse": float(mse_t[t]),
            "mse_std": float(mse_std_t[t]),
            "psnr": float(psnr_t[t]),
            "finite_rate": float(finite[:, t].mean()),
        }
        if optional is not None:
            row["ssim"] = float(np.nanmean(optional["ssim"][:, t]))
            row["lpips"] = float(np.nanmean(optional["lpips"][:, t]))
        else:
            row["ssim"] = math.nan
            row["lpips"] = math.nan
        per_timestep.append(row)

    pred_mask = np.arange(len(mse_t)) >= int(cond_steps)
    summary = {
        "mean_mse_all": float(np.nanmean(mse_t)),
        "mean_mse_conditioning": float(np.nanmean(mse_t[~pred_mask])) if (~pred_mask).any() else math.nan,
        "mean_mse_prediction": float(np.nanmean(mse_t[pred_mask])) if pred_mask.any() else math.nan,
        "final_mse": float(mse_t[-1]),
        "mean_psnr_prediction": float(np.nanmean(psnr_t[pred_mask])) if pred_mask.any() else math.nan,
        "final_psnr": float(psnr_t[-1]),
        "perceptual_metrics_error": optional_error,
        "nonfinite_frame_metric_rate": float((~finite).mean()),
    }
    if optional is not None:
        ssim_t = np.nanmean(optional["ssim"], axis=0)
        lpips_t = np.nanmean(optional["lpips"], axis=0)
        summary.update(
            {
                "mean_ssim_prediction": float(np.nanmean(ssim_t[pred_mask])) if pred_mask.any() else math.nan,
                "final_ssim": float(ssim_t[-1]),
                "mean_lpips_prediction": float(np.nanmean(lpips_t[pred_mask])) if pred_mask.any() else math.nan,
                "final_lpips": float(lpips_t[-1]),
            }
        )
    return per_timestep, summary
