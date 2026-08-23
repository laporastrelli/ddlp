import numpy as np

from eval.metrics.cross_cohort_transfer import (
    local_frame_transfer,
    paired_donor_rows,
)


def test_local_frame_transfer_preserves_signed_local_components_and_norm():
    residual = np.asarray([[2.0, 3.0], [-4.0, 1.0]])
    donor_velocity = np.asarray([[1.0, 0.0], [0.0, 2.0]])
    recipient_velocity = np.asarray([[0.0, 5.0], [-3.0, 0.0]])

    transferred = local_frame_transfer(
        residual,
        donor_velocity,
        recipient_velocity,
    )

    expected = np.asarray([[-3.0, 2.0], [-1.0, -4.0]])
    np.testing.assert_allclose(transferred, expected, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        np.linalg.norm(transferred, axis=-1),
        np.linalg.norm(residual, axis=-1),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_local_frame_transfer_uses_fallback_for_zero_velocity():
    transferred = local_frame_transfer(
        np.asarray([[1.0, 2.0]]),
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        donor_fallback=np.asarray([[1.0, 0.0]]),
        recipient_fallback=np.asarray([[0.0, 1.0]]),
    )
    np.testing.assert_allclose(
        transferred,
        np.asarray([[-2.0, 1.0]]),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_diagonal_pairing_matches_episode_identity():
    donor_ids = np.asarray([9, 2, 7, 4])
    recipient_ids = np.asarray([4, 9, 7])
    rows = paired_donor_rows(
        donor_ids,
        recipient_ids,
        donor_cohort="cohort",
        recipient_cohort="cohort",
        seed=123,
    )
    np.testing.assert_array_equal(rows, np.asarray([3, 0, 2]))


def test_off_diagonal_pairing_is_deterministic_and_without_replacement():
    donor_ids = np.arange(6)
    recipient_ids = np.arange(4)
    first = paired_donor_rows(
        donor_ids,
        recipient_ids,
        donor_cohort="donor",
        recipient_cohort="recipient",
        seed=5,
    )
    second = paired_donor_rows(
        donor_ids,
        recipient_ids,
        donor_cohort="donor",
        recipient_cohort="recipient",
        seed=5,
    )
    np.testing.assert_array_equal(first, second)
    assert len(set(first.tolist())) == recipient_ids.size
