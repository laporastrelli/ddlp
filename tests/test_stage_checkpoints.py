from pathlib import Path

import torch

from train_prior_rollout import _checkpoint_state


def test_stage2_checkpoint_contains_stage_and_source():
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    source = Path("/tmp/stage1_native_best.pth")
    state = _checkpoint_state(
        model,
        optimizer,
        scheduler,
        epoch=3,
        source=source,
        metrics={"validation_rollout_mse": 1.0},
    )
    assert state["training_stage"] == "prior_rollout"
    assert state["stage1_checkpoint"] == str(source)
    assert "model_state_dict" in state
    assert "optimizer_state_dict" in state
