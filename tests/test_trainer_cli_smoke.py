import copy
import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset

import train_ddlp
import train_ddlp_accelerate


REPO_ROOT = Path(__file__).resolve().parents[1]
FRAMEWISE_CONFIG = REPO_ROOT / (
    "configs/experiments/stage2_deterministic_ae_controlled/"
    "stage2_balls_size1p5_vel1p5_dyn3/"
    "ae_k5_framewise_attributes/seed_0.json"
)


class TinyVideoDataset(Dataset):
    def __init__(self):
        generator = torch.Generator().manual_seed(41)
        self.video = torch.rand(4, 3, 32, 32, generator=generator)

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return (self.video.clone(),)


def tiny_loader(*args, **kwargs):
    kwargs["num_workers"] = 0
    kwargs["pin_memory"] = False
    return TorchDataLoader(*args, **kwargs)


def write_smoke_config(tmp_path, trainer_name):
    with FRAMEWISE_CONFIG.open() as handle:
        config = json.load(handle)
    config = copy.deepcopy(config)
    output_dir = tmp_path / trainer_name
    config.update(
        {
            "root": str(tmp_path / "unused_dataset_root"),
            "output_dir": str(output_dir),
            "run_prefix": "_parity_smoke",
            "device": "cpu",
            "num_epochs": 1,
            "batch_size": 1,
            "eval_epoch_freq": 1,
            "eval_im_metrics": False,
            "enc_channels": [8, 8, 16],
            "prior_channels": [8, 8, 16],
            "image_size": 32,
            "patch_size": 8,
            "n_kp_enc": 2,
            "n_kp_prior": 2,
            "topk": 2,
            "learned_feature_dim": 3,
            "timestep_horizon": 3,
            "animation_horizon": 3,
            "train_animation_horizon": 3,
            "validation_horizon": 3,
            "cond_steps": 2,
            "validation_cond_steps": 2,
            "num_static_frames": 2,
            "pint_layers": 1,
            "pint_heads": 1,
            "pint_dim": 16,
            "dynamics_relation_dim": 16,
            "proposal_slot_attention_dim": 16,
            "n_proposal_candidates": 4,
            "proposal_freeze_epoch": None,
            "proposal_context_mode": "none",
            "load_model": False,
            "pretrained_path": None,
            "recon_loss_type": "mse",
        }
    )
    config_path = tmp_path / f"{trainer_name}.json"
    config_path.write_text(json.dumps(config))
    return config_path, output_dir


def patch_heavy_io(monkeypatch, module):
    saved_checkpoints = {}

    def save_checkpoint(checkpoint, checkpoint_path, *args, **kwargs):
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_bytes(b"parity-smoke-checkpoint")
        saved_checkpoints[checkpoint_path.name] = checkpoint

    monkeypatch.setattr(module.torch, "save", save_checkpoint)
    if hasattr(module, "Accelerator"):
        monkeypatch.setattr(
            module.Accelerator,
            "save",
            lambda self, checkpoint, checkpoint_path, **kwargs: save_checkpoint(
                checkpoint, checkpoint_path
            ),
        )
    monkeypatch.setattr(module, "get_video_dataset", lambda *args, **kwargs: TinyVideoDataset())
    monkeypatch.setattr(module, "DataLoader", tiny_loader)
    monkeypatch.setattr(module, "animate_trajectory_ddlp", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        module,
        "evaluate_validation_elbo_dyn",
        lambda *args, **kwargs: 0.0,
    )
    monkeypatch.setattr(module.vutils, "save_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        module,
        "plot_keypoints_on_image_batch",
        lambda keypoints, images, **kwargs: images,
    )
    monkeypatch.setattr(
        module,
        "plot_bb_on_image_batch_from_z_scale_nms",
        lambda keypoints, scales, images, **kwargs: (images, None),
    )
    monkeypatch.setattr(
        module,
        "plot_bb_on_image_batch_from_masks_nms",
        lambda masks, images, **kwargs: (images, None),
    )
    return saved_checkpoints


@pytest.mark.parametrize(
    "trainer_name,module",
    (
        ("native", train_ddlp),
        ("accelerate", train_ddlp_accelerate),
    ),
)
def test_single_process_one_epoch_trainer_smoke(
    tmp_path, monkeypatch, trainer_name, module
):
    config_path, output_dir = write_smoke_config(tmp_path, trainer_name)
    saved_checkpoints = patch_heavy_io(monkeypatch, module)
    monkeypatch.setenv("DDLP_DEVICE", "cpu")

    model = module.train_ddlp(str(config_path))
    checkpoint_path = output_dir / "saves" / "stage1_native_last.pth"
    assert checkpoint_path.is_file()
    checkpoint = saved_checkpoints[checkpoint_path.name]
    assert checkpoint["training_stage"] == "native_ddlp"
    assert checkpoint["epoch"] == 0
    assert checkpoint["model_state_dict"].keys() == model.state_dict().keys()

    first_scheduler_epoch = checkpoint["scheduler_state_dict"]["last_epoch"]
    resumed_config = json.loads(config_path.read_text())
    resumed_config.update(
        {
            "load_model": True,
            "pretrained_path": str(checkpoint_path),
            "checkpoint_load_mode": "resume",
            "num_epochs": 2,
        }
    )
    config_path.write_text(json.dumps(resumed_config))
    monkeypatch.setattr(
        module.torch,
        "load",
        lambda *args, **kwargs: checkpoint,
    )

    resumed_model = module.train_ddlp(str(config_path))
    resumed_checkpoint = saved_checkpoints[checkpoint_path.name]
    assert resumed_checkpoint["training_stage"] == "native_ddlp"
    assert resumed_checkpoint["epoch"] == 1
    assert (
        resumed_checkpoint["scheduler_state_dict"]["last_epoch"]
        == first_scheduler_epoch + 1
    )
    assert resumed_checkpoint["optimizer_state_dict"]["state"]
    assert resumed_checkpoint["model_state_dict"].keys() == (
        resumed_model.state_dict().keys()
    )
