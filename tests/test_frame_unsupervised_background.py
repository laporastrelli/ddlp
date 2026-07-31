import numpy as np

from eval.metrics.frame_unsupervised import (
    UnsupervisedFrameMetricsAccumulator,
    _compute_frame_metric_arrays,
)


def _dark_border_arena():
    frames = np.full((1, 5, 3, 12, 12), 0.9, dtype=np.float32)
    frames[..., 0, :] = 0.1
    frames[..., -1, :] = 0.1
    frames[..., :, 0] = 0.1
    frames[..., :, -1] = 0.1
    for timestep, x_start in enumerate((2, 5, 8, 4, 7)):
        frames[0, timestep, :, 4:6, x_start : x_start + 2] = np.asarray(
            [0.9, 0.1, 0.1],
            dtype=np.float32,
        )[:, None, None]
    return frames


def test_conditioning_background_avoids_dark_border_false_foreground():
    frames = _dark_border_arena()
    border = _compute_frame_metric_arrays(
        frames,
        n_expected_objects=1,
        background_threshold=0.1,
        min_component_area=2,
    )
    conditioning = _compute_frame_metric_arrays(
        frames,
        n_expected_objects=1,
        background_threshold=0.1,
        min_component_area=2,
        background_mode="conditioning_median",
        cond_steps=3,
    )

    assert border["foreground_fraction"][0, 3] > 0.5
    assert conditioning["foreground_fraction"][0, 3] < 0.1
    assert conditioning["visible_component_count"][0, 3] == 1


def test_accumulator_records_conditioning_background_mode():
    accumulator = UnsupervisedFrameMetricsAccumulator(
        horizon=5,
        cond_steps=3,
        n_expected_objects=1,
        background_threshold=0.1,
        min_component_area=2,
        background_mode="conditioning_median",
    )
    accumulator.update(_dark_border_arena())
    _, summary = accumulator.finalize()

    assert summary["background_mode"] == "conditioning_median"
    assert summary["visible_component_count_mean_prediction"] == 1.0
