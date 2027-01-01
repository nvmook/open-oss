import os
from unittest.mock import patch

import pytest

from qorgpt.actions import require_actions
from qorgpt.training import main
from qorgpt.utils import ROOT


def test_local_training_is_rejected():
    with patch.dict(os.environ, {}, clear=True), pytest.raises(RuntimeError, match="Train CPU"):
        main()


def test_manual_hosted_job_only():
    env = dict(GITHUB_ACTIONS="true", GITHUB_EVENT_NAME="workflow_dispatch",
               GITHUB_JOB="train_cpu", RUNNER_ENVIRONMENT="github-hosted")
    with patch.dict(os.environ, env, clear=True):
        require_actions()
        for key in env:
            with patch.dict(os.environ, {key: "other"}), pytest.raises(RuntimeError):
                require_actions()


def test_single_training_workflow():
    workflows = ROOT / ".github/workflows"
    paths = [p for p in workflows.glob("*.y*ml") if "qorgpt.training" in p.read_text()]
    assert paths == [workflows / "train.yml"]
    workflow = paths[0].read_text()
    assert "runs-on: ubuntu-latest" in workflow
    assert "whl/cpu" in workflow
    assert "workflow_dispatch:" in workflow and "push:" not in workflow


def test_resume_inside_second_epoch(tmp_path, monkeypatch):
    import torch
    from qorgpt import training as tr

    monkeypatch.setenv("QORGPT_WORK", str(tmp_path))
    monkeypatch.setattr(tr, "require_actions", lambda: None)
    cfg = {"seed": 17, "sft": {"train": {"batch": 2, "micro_batch": 1, "epochs": 3,
           "lr": 0.01, "min_lr": 0.001, "weight_decay": 0.01, "grad_checkpointing": False,
           "grad_clip": 1., "warmup": 1, "eval_batches": 2}}}
    rows = [(torch.tensor([i]), torch.tensor([(i + 1) % 5])) for i in range(5)]
    def model():
        torch.manual_seed(19)
        return torch.nn.Embedding(5, 5)
    reference = model()
    args = (rows, rows, cfg, "sft", {"config": cfg})
    monkeypatch.setattr(tr, "pause_due", lambda: False)
    assert tr.fit(reference, *args)
    monkeypatch.setenv("QORGPT_WORK", str(tmp_path / "chain"))
    with patch.object(tr, "pause_due", side_effect=[False] * 4 + [True]):
        assert not tr.fit(model(), *args)
    state = tr.checkpoint.load(tmp_path / "chain/resume.pt", weights_only=True)
    assert (state["epoch"], state["offset"], state["step"]) == (1, 2, 4)
    resumed = model()
    assert tr.fit(resumed, *args, state)
    assert torch.equal(reference.weight, resumed.weight)


def test_release_inputs_and_continuation():
    import yaml
    workflow = yaml.safe_load((ROOT / ".github/workflows/train.yml").read_text())
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"version", "release_type", "sessions", "resume_run"}
    assert inputs["version"]["default"] == "0.1"
    assert inputs["release_type"]["options"] == ["prerelease", "release"]
    jobs = workflow["jobs"]
    dispatch = jobs["continue_training"]["steps"][-1]["run"]
    assert '-f version="$QORGPT_MODEL_VERSION"' in dispatch
    assert '-f release_type="$QORGPT_RELEASE_TYPE"' in dispatch
    assert jobs["publish"]["if"] == "needs.train_cpu.outputs.paused == 'false'"
    assert jobs["train_cpu"]["env"]["QORGPT_SMOKE"] == "0"
