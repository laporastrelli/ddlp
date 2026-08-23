import h5py
import numpy as np

from eval.summarize_g_abs_variable_difficulty_finetune import (
    _bootstrap_independent_difference,
    _bootstrap_mean_ci,
    _load_transition_masks,
    _masked_episode_means,
    _select_epochs,
)


def _write_eval_bundle(output_dir, position_mse, checkpoint_epoch=0):
    cell_dir = output_dir / "G_v4_warmstart_position_only_native_delta_prior"
    cell_dir.mkdir(parents=True)
    episode_ids = np.arange(2, dtype=np.int64)
    position_mse = np.full((2, 4), position_mse, dtype=np.float32)
    np.savez_compressed(
        cell_dir / "supervised_state_episode_metrics.npz",
        episode_indices=episode_ids,
        position_mse=position_mse,
        position_de=np.sqrt(position_mse),
        velocity_mse=position_mse,
    )
    np.savez_compressed(
        cell_dir / "supervised_frame_episode_metrics.npz",
        episode_indices=episode_ids,
        mse=position_mse,
        lpips=position_mse,
    )
    (cell_dir / "rollout_eval_summary.json").write_text(
        '{"physics_unsupervised": {"out_of_bounds_rate": 0.0}}\n'
    )
    (cell_dir / "metadata.json").write_text(
        '{"checkpoint": "/tmp/checkpoint.pth", '
        f'"checkpoint_epoch": {checkpoint_epoch}'
        '}\n'
    )


def test_paired_bootstrap_preserves_effect_sign():
    effect = np.array([-3.0, -2.0, -1.0, -4.0])
    estimate, low, high = _bootstrap_mean_ci(effect, samples=1000, seed=7)

    assert estimate == -2.5
    assert low < 0
    assert high < 0


def test_collision_interaction_bootstraps_independent_datasets():
    collision_delta = np.array([2.0, 3.0, 4.0])
    no_collision_delta = np.array([-1.0, 0.0, 1.0, 0.0])
    estimate, low, high = _bootstrap_independent_difference(
        collision_delta,
        no_collision_delta,
        samples=1000,
        seed=11,
    )

    assert estimate == 3.0
    assert low > 0
    assert high > 0


def test_transition_masks_keep_ball_contacts_separate_from_wall_only(tmp_path):
    dataset_dir = tmp_path / "condition"
    dataset_dir.mkdir()
    with h5py.File(dataset_dir / "val.hdf5", "w") as handle:
        object_events = np.zeros((2, 4, 3), dtype=bool)
        wall_events = np.zeros((2, 4, 3), dtype=bool)
        object_events[0, 1, :2] = True
        wall_events[0, 1, 0] = True
        wall_events[1, 2, 0] = True
        handle.create_dataset(
            "object_collision_by_transition", data=object_events
        )
        handle.create_dataset("wall_bounce_by_transition", data=wall_events)

    masks = _load_transition_masks(
        tmp_path,
        "condition",
        "val",
        np.array([0, 1]),
        horizon=5,
    )

    assert masks["ball_contact"][0, 1]
    assert not masks["wall_contact_only"][0, 1]
    assert masks["wall_contact_only"][1, 2]
    assert masks["free_flight"][1, 0]


def test_masked_episode_means_do_not_mix_episode_contact_counts():
    values = np.array([[1.0, 100.0], [4.0, 6.0]])
    mask = np.array([[True, False], [True, True]])

    result = _masked_episode_means(values, mask)

    np.testing.assert_allclose(result, [1.0, 5.0])


def test_epoch_selection_uses_full_rollout_position_mse_auc(tmp_path):
    base = tmp_path / "validation" / "easy_structured"
    _write_eval_bundle(base / "stage1", 1.0)
    candidate = base / "latent_position" / "run_seed0"
    _write_eval_bundle(candidate / "epoch000", 2.0)
    _write_eval_bundle(candidate / "epoch001", 0.5)

    rows, selected = _select_epochs(
        tmp_path,
        ["easy_structured"],
        ["latent_position"],
        [0],
        [0, 1],
        cond_steps=1,
        horizon=4,
    )

    assert len(rows) == 2
    assert selected[0]["epoch"] == 1
    assert selected[0]["position_mse_auc_delta"] == -0.5


def test_best_selection_uses_horizon_specific_best_checkpoint(tmp_path):
    base = tmp_path / "validation" / "easy_structured"
    _write_eval_bundle(base / "stage1", 1.0, checkpoint_epoch=65)
    best = base / "native_delta_norm" / "run_seed0" / "best"
    _write_eval_bundle(best, 0.75, checkpoint_epoch=3)

    rows, selected = _select_epochs(
        tmp_path,
        ["easy_structured"],
        ["native_delta_norm"],
        [0],
        [0, 1, 2, 3, 4],
        cond_steps=1,
        horizon=4,
        selection_kind="best",
    )

    assert len(rows) == 1
    assert selected[0]["checkpoint_kind"] == "best"
    assert selected[0]["epoch"] == 3
    assert selected[0]["position_mse_auc_delta"] == -0.25
