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
