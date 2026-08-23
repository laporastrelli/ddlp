import numpy as np
import pytest

from eval.metrics.paired_error_amplification import (
    align_episode_axis,
    bootstrap_weights,
    paired_episode_ids,
    paired_scalar_contrast,
    state_subset_masks,
    validate_matching_strata,
)


def test_paired_episode_ids_intersects_then_excludes():
    ids = paired_episode_ids(
        [np.asarray([0, 1, 2, 3]), np.asarray([1, 2, 3, 4])],
        excluded={2},
    )

    np.testing.assert_array_equal(ids, [1, 3])


def test_align_episode_axis_uses_dataset_ids_not_row_numbers():
    values = np.asarray([[10.0], [20.0], [30.0]])
    aligned = align_episode_axis(
        values,
        np.asarray([7, 2, 9]),
        np.asarray([9, 7]),
    )

    np.testing.assert_array_equal(aligned[:, 0], [30.0, 10.0])


def test_bootstrap_weights_are_normalized_counts():
    weights = bootstrap_weights(5, samples=20, seed=3)

    assert weights.shape == (20, 5)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    np.testing.assert_allclose(weights * 5, np.round(weights * 5))


def test_paired_scalar_contrast_reports_ratio_of_paired_means():
    result = paired_scalar_contrast(
        np.asarray([1.0, 3.0]),
        np.asarray([2.0, 6.0]),
        samples=50,
        seed=0,
    )

    assert result["difference"] == pytest.approx(2.0)
    assert result["ratio"] == pytest.approx(2.0)
    assert result["log2_ratio"] == pytest.approx(1.0)


def _strata(cell, labels):
    return [
        {
            "cell": cell,
            "episode_index": str(index),
            "anchor": "10",
            "state_stratum": label,
        }
        for index, label in enumerate(labels)
    ]


def test_state_strata_are_shared_and_validated():
    reference = _strata("A", ["free_flight", "collision_conditioned"])
    candidate = _strata("B", ["free_flight", "collision_conditioned"])
    episode_ids = np.asarray([0, 1])

    masks = state_subset_masks(
        reference,
        episode_ids,
        cell="A",
        anchor=10,
    )
    np.testing.assert_array_equal(masks["free_flight"], [True, False])
    validate_matching_strata(
        reference,
        candidate,
        episode_ids,
        reference_cell="A",
        candidate_cell="B",
        anchors=[10],
    )


def test_state_strata_validation_rejects_different_masks():
    with pytest.raises(ValueError, match="stratum mismatch"):
        validate_matching_strata(
            _strata("A", ["free_flight", "collision_conditioned"]),
            _strata("B", ["collision_conditioned", "free_flight"]),
            np.asarray([0, 1]),
            reference_cell="A",
            candidate_cell="B",
            anchors=[10],
        )
