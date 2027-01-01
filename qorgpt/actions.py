"""Restrict the supported training entry points to the manual Actions job."""
import os


def require_actions():
    if not (os.getenv("GITHUB_ACTIONS") == "true"
            and os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and os.getenv("GITHUB_JOB") == "train_cpu"
            and os.getenv("RUNNER_ENVIRONMENT") == "github-hosted"):
        raise RuntimeError("Запустите Train CPU вручную в GitHub Actions")
