import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import utils.stage1_training_objective as objective_module
from experiments.generate_randomized_ms_b_v2_independent_2x2 import (
    CONFIG_ROOT,
    SPECS,
    generate,
)
from experiments.prepare_bluejay_randomized_ms_v2_run import prepare_config
from utils.distributed_batch import resolve_distributed_batch
from utils.interleaved_shooting import validate_interleaved_config
from utils.stage1_training_objective import Stage1TrainingObjective


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, value):
        return value * self.weight


def _fake_interleaved(model, video, *, resolved_config, **kwargs):
    assert resolved_config["probabilistic_regime"] == "interleaved"
    assert kwargs["schedule_seed"] == 123
    prediction = model(video)
    loss = prediction.square().mean()
    return {"rec": prediction}, {"loss": loss, "diagnostic": prediction.mean()}


def _ddp_worker(rank, world_size, init_method):
    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, init_method=init_method
    )
    try:
        objective_module.interleaved_forward_and_loss = _fake_interleaved
        wrapped = Stage1TrainingObjective(
            _TinyModel(), {"probabilistic_regime": "interleaved"}
        )
        ddp = DistributedDataParallel(wrapped)
        video = torch.tensor([float(rank + 1)])
        output, losses = ddp(
            objective_mode="interleaved", video=video, schedule_seed=123
        )
        assert not output["rec"].requires_grad
        assert not losses["diagnostic"].requires_grad
        assert losses["loss"].requires_grad
        losses["loss"].backward()
        gradient = wrapped.model.weight.grad.detach().clone()
        gathered = [torch.zeros_like(gradient) for _ in range(world_size)]
        dist.all_gather(gathered, gradient)
        assert all(torch.equal(gathered[0], value) for value in gathered[1:])
    finally:
        dist.destroy_process_group()


def _local_config(run):
    return CONFIG_ROOT / "balls" / run["cell"] / "seed_0.json"


def test_outer_objective_keeps_only_the_scalar_loss_differentiable(monkeypatch):
    monkeypatch.setattr(
        objective_module, "interleaved_forward_and_loss", _fake_interleaved
    )
    wrapped = Stage1TrainingObjective(
        _TinyModel(), {"probabilistic_regime": "interleaved"}
    )
    output, losses = wrapped(
        objective_mode="interleaved",
        video=torch.tensor([2.0]),
        schedule_seed=123,
    )
    assert not output["rec"].requires_grad
    assert not losses["diagnostic"].requires_grad
    losses["loss"].backward()
    assert wrapped.model.weight.grad is not None


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_two_rank_outer_objective_reduces_gradients(tmp_path):
    init_method = f"file://{tmp_path / 'ddp-init'}"
    mp.spawn(_ddp_worker, args=(2, init_method), nprocs=2, join=True)


def test_independent_matrix_has_exactly_four_portable_from_scratch_runs():
    registry_path = generate(check=True)
    registry = json.loads(registry_path.read_text())
    assert registry["execution"] == {
        "jobs": 4,
        "gpus_per_job": 2,
        "parallel_jobs": 2,
        "waves": 2,
    }
    assert len(registry["runs"]) == 4
    assert {run["cell"] for run in registry["runs"]} == {
        spec[0] for spec in SPECS
    }
    for run in registry["runs"]:
        config = json.loads(_local_config(run).read_text())
        resolved = validate_interleaved_config(config)
        distributed = resolve_distributed_batch(config, 2)
        assert config["seed"] == 0
        assert config["load_model"] is False
        assert config["pretrained_path"] is None
        assert config["root"] == (
            "/vol/bitbucket/lr4617/ddlp_minimal_equivariant/"
            "data/BALLS_INTERACTION"
        )
        assert "/data2/" not in json.dumps(config)
        assert config["accelerate_num_processes"] == 2
        assert config["accelerate_preserve_global_batch_size"] is True
        assert distributed.per_process == 16
        assert distributed.effective_global == 32
        assert resolved["shooting_objective_version"] == 2
        assert resolved["shooting_activation_start_epoch"] == 15
        assert run["stage1_checkpoint"].endswith(
            "saves/stage1_sparse_ms_best.pth"
        )


def test_bluejay_preparer_materializes_resume_and_smoke_configs(tmp_path):
    registry = json.loads(generate(check=True).read_text())
    base = json.loads(_local_config(registry["runs"][0]).read_text())
    output_dir = tmp_path / "run"
    base["output_dir"] = str(output_dir)
    source = tmp_path / "base.json"
    source.write_text(json.dumps(base))

    checkpoint = output_dir / "saves/stage1_sparse_ms_last.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    resume_path = prepare_config(
        source,
        mode="resume",
        destination=tmp_path / "resume.json",
    )
    resume = json.loads(resume_path.read_text())
    assert resume["load_model"] is True
    assert resume["pretrained_path"] == str(checkpoint)
    assert resume["require_rng_state_on_resume"] is True

    smoke_output = tmp_path / "smoke-output"
    smoke_path = prepare_config(
        source,
        mode="smoke",
        destination=tmp_path / "smoke.json",
        smoke_output_dir=smoke_output,
    )
    smoke = json.loads(smoke_path.read_text())
    assert smoke["load_model"] is False
    assert smoke["max_train_steps"] == 2
    assert smoke["start_dyn_epoch"] == 0
    assert smoke["shooting_activation_mode"] == "abrupt"
    assert smoke["shooting_activation_start_epoch"] == 0
    assert smoke["eval_im_metrics"] is False
    assert smoke["output_dir"] == str(smoke_output)
    validate_interleaved_config(smoke)
