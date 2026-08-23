import numpy as np

from eval.summarize_ab_rollout import (
    _oob_episode_ids,
    _paired_keep_indices,
)
from eval.summarize_abg_long_horizon_unsupervised import (
    _frame_rows_from_episode_arrays,
)


def test_oob_filter_removes_the_same_episode_ids_from_a_paired_cohort():
    positions = np.full((4, 3, 2, 2), 20.0, dtype=np.float32)
    positions[1, 2, 0, 0] = 2.0
    positions[3, 1, 1, 1] = 60.0
    episode_indices = np.array([10, 11, 12, 13], dtype=np.int64)

    removed = _oob_episode_ids(
        positions,
        episode_indices,
        radius_px=4.0,
        image_size=64,
        penetration_margin_px=0.5,
    )
    keep = _paired_keep_indices(
        episode_indices,
        removed,
        episode_indices.tolist(),
    )

    assert removed.tolist() == [11, 13]
    assert keep.tolist() == [0, 2]


def test_frame_rows_are_recomputed_from_retained_episode_arrays():
    class Payload:
        files = [
            "episode_indices",
            "visible_component_count",
            "missing_component_rate",
        ]

        def __init__(self):
            self.data = {
                "episode_indices": np.array([10, 11, 12, 13]),
                "visible_component_count": np.arange(
                    20,
                    dtype=np.float32,
                ).reshape(4, 5),
                "missing_component_rate": np.zeros((4, 5), dtype=np.float32),
            }

        def __getitem__(self, key):
            return self.data[key]

    rows = _frame_rows_from_episode_arrays(
        Payload(),
        np.array([0, 2]),
        cond_steps=2,
    )

    assert len(rows) == 5
    assert rows[0]["visible_component_count"] == 5.0
    assert rows[1]["phase"] == "conditioning"
    assert rows[2]["phase"] == "prediction"
