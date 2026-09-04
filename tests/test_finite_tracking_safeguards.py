import pytest
import torch

from eval.eval_gen_metrics import _sample_valid_auxiliary_trajectories
from utils.finite_tracking import (
    NonFiniteTrackingError,
    check_tracking_tensor,
)


def test_tracking_check_reports_video_timestep_and_slot():
    values = torch.zeros(2, 3, 2)
    values[1, 2, 0] = float("nan")

    with pytest.raises(NonFiniteTrackingError) as raised:
        check_tracking_tensor(
            values,
            tensor_name="position means",
            timestep=4,
            video_indices=[10, 11],
        )

    error = raised.value
    assert error.invalid_batch_indices == (1,)
    assert "video_index=11" in str(error)
    assert "batch_index=1" in str(error)
    assert "timestep=4" in str(error)
    assert "slot=2" in str(error)


def test_tracking_check_accepts_finite_values():
    check_tracking_tensor(
        torch.zeros(2, 3, 2),
        tensor_name="scale means",
        timestep=0,
        video_indices=[20, 21],
    )


class _OneInvalidTrajectoryModel:
    def __init__(self, invalid_video_index):
        self.invalid_video_index = invalid_video_index
        self.calls = []

    def eval(self):
        return self

    def sample(self, x, *, sequence_indices, **kwargs):
        indices = list(sequence_indices)
        self.calls.append(indices)
        if self.invalid_video_index in indices:
            local_index = indices.index(self.invalid_video_index)
            raise NonFiniteTrackingError(
                tensor_name="raw Beta logits",
                timestep=2,
                locations=[{
                    "video_index": self.invalid_video_index,
                    "batch_index": local_index,
                    "timestep": 2,
                    "slot": 6,
                }],
            )
        return x.clone()


def test_auxiliary_metrics_isolate_and_skip_invalid_trajectory(capsys):
    model = _OneInvalidTrajectoryModel(invalid_video_index=21)
    inputs = torch.rand(2, 3, 3, 4, 4)

    valid_inputs, generated, skipped = (
        _sample_valid_auxiliary_trajectories(
            model,
            inputs,
            cond_steps=1,
            num_steps=2,
            sequence_indices=[20, 21],
        )
    )

    assert valid_inputs.shape[0] == 1
    assert generated.shape[0] == 1
    assert [item["video_index"] for item in skipped] == [21]
    assert model.calls == [[20, 21], [20], [21]]
    report = capsys.readouterr().out
    assert "video_index=21" in report
    assert "timestep=2" in report
    assert "slot=6" in report


class _TwoVideoDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (torch.full((3, 3, 4, 4), float(index)),)


class _ConstantImageMetrics:
    def __init__(self, metrics):
        self.metrics = metrics

    def to(self, device):
        return self

    def __call__(self, x, y):
        return {
            metric: torch.ones(x.shape[0], device=x.device)
            for metric in self.metrics
        }


def test_image_metric_evaluation_reports_skipped_trajectories(
    monkeypatch,
    tmp_path,
):
    import eval.eval_gen_metrics as metrics_module

    monkeypatch.setattr(
        metrics_module,
        "get_video_dataset",
        lambda *args, **kwargs: _TwoVideoDataset(),
    )
    monkeypatch.setattr(
        metrics_module,
        "ImageMetrics",
        _ConstantImageMetrics,
    )
    model = _OneInvalidTrajectoryModel(invalid_video_index=1)
    model.timestep_horizon = 1

    results = metrics_module.eval_ddlp_im_metric(
        model,
        torch.device("cpu"),
        {
            "ds": "test",
            "ch": 3,
            "image_size": 4,
            "root": ".",
            "image_metric_batch_size": 4,
        },
        timestep_horizon=3,
        cond_steps=1,
        metrics=("ssim",),
        batch_size=2,
        eval_dir=str(tmp_path),
    )

    assert results["ssim"] == pytest.approx(1.0)
    assert results["num_valid_trajectories"] == 1
    assert results["num_skipped_trajectories"] == 1
    assert results["skipped_trajectories"][0]["video_index"] == 1
    assert (tmp_path / "last_val_image_metrics.json").is_file()
