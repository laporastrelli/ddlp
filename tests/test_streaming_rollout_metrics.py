import numpy as np
import torch

from eval.metrics.frame_space import (
    StreamingFrameMetricsAccumulator,
    compute_frame_metrics,
)
from eval.metrics.supervised_state import (
    compute_supervised_state_episode_metrics,
    compute_supervised_state_metrics,
)


def test_streaming_frame_metrics_match_full_array_metrics_without_perceptual():
    rng = np.random.default_rng(7)
    pred = rng.random((5, 12, 3, 8, 8), dtype=np.float32)
    gt = rng.random((5, 12, 3, 8, 8), dtype=np.float32)
    expected_rows, expected_summary = compute_frame_metrics(
        pred,
        gt,
        cond_steps=3,
        compute_perceptual=False,
    )

    accumulator = StreamingFrameMetricsAccumulator(
        horizon=12,
        cond_steps=3,
        compute_perceptual=False,
    )
    accumulator.update(
        torch.from_numpy(pred[:2]),
        torch.from_numpy(gt[:2]),
        episode_indices=np.asarray([10, 11]),
    )
    accumulator.update(
        torch.from_numpy(pred[2:]),
        torch.from_numpy(gt[2:]),
        episode_indices=np.asarray([12, 13, 14]),
    )
    rows, summary, episode = accumulator.finalize()

    np.testing.assert_array_equal(episode["episode_indices"], [10, 11, 12, 13, 14])
    np.testing.assert_allclose(
        episode["mse"], ((pred - gt) ** 2).mean(axis=(2, 3, 4)), rtol=1e-6
    )
    for actual, expected in zip(rows, expected_rows):
        np.testing.assert_allclose(actual["mse"], expected["mse"], rtol=1e-6)
        np.testing.assert_allclose(actual["psnr"], expected["psnr"], rtol=1e-6)
    np.testing.assert_allclose(
        summary["mean_mse_prediction"],
        expected_summary["mean_mse_prediction"],
        rtol=1e-6,
    )


def test_episode_state_metrics_aggregate_to_existing_position_metrics():
    rng = np.random.default_rng(13)
    gt = rng.uniform(8.0, 56.0, size=(6, 15, 3, 2)).astype(np.float32)
    pred = gt + rng.normal(0.0, 1.0, size=gt.shape).astype(np.float32)
    rows, summary = compute_supervised_state_metrics(pred, gt, cond_steps=5)
    episode = compute_supervised_state_episode_metrics(pred, gt, cond_steps=5)

    np.testing.assert_allclose(
        episode["position_de"].mean(axis=0),
        [row["position_de"] for row in rows],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        episode["position_mse"].mean(),
        summary["position_mse_mean"],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.nanmean(episode["velocity_mse"]),
        summary["velocity_mse_mean"],
        rtol=1e-6,
    )


def test_streaming_metrics_record_nonfinite_generated_frames_without_crashing():
    pred = np.zeros((2, 4, 3, 4, 4), dtype=np.float32)
    gt = np.zeros_like(pred)
    pred[1, 2] = np.nan
    accumulator = StreamingFrameMetricsAccumulator(
        horizon=4,
        cond_steps=1,
        compute_perceptual=False,
    )
    accumulator.update(pred, gt, episode_indices=np.asarray([0, 1]))
    rows, summary, episode = accumulator.finalize()

    assert np.isnan(episode["mse"][1, 2])
    assert rows[2]["finite_rate"] == 0.5
    assert summary["nonfinite_frame_metric_rate"] == 1.0 / 8.0


def test_streaming_perceptual_metrics_skip_invalid_generated_frames():
    class RangeCheckingMetric:
        def __call__(self, pred, gt):
            assert torch.isfinite(pred).all()
            assert torch.isfinite(gt).all()
            assert ((0.0 <= pred) & (pred <= 1.0)).all()
            assert ((0.0 <= gt) & (gt <= 1.0)).all()
            return torch.zeros(pred.shape[0], dtype=pred.dtype, device=pred.device)

    pred = np.zeros((1, 4, 3, 4, 4), dtype=np.float32)
    gt = np.zeros_like(pred)
    pred[0, 1] = np.nan
    pred[0, 2] = 2.0
    accumulator = StreamingFrameMetricsAccumulator(
        horizon=4,
        cond_steps=1,
        compute_perceptual=False,
    )
    accumulator._ssim_metric = RangeCheckingMetric()
    accumulator._lpips_metric = RangeCheckingMetric()
    accumulator.update(pred, gt, episode_indices=np.asarray([0]))
    _, _, episode = accumulator.finalize()

    np.testing.assert_array_equal(
        np.isnan(episode["ssim"]), [[False, True, True, False]]
    )
    np.testing.assert_array_equal(
        np.isnan(episode["lpips"]), [[False, True, True, False]]
    )
