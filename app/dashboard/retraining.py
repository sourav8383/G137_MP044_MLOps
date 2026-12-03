"""Run the existing retraining workflow against a temporary project copy."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from app.dashboard.config import ROOT


def run_isolated_retraining(timeout_seconds: int = 900) -> dict[str, Any]:
    """Evaluate the repository's monitor job without changing its files or registry."""
    with tempfile.TemporaryDirectory(prefix="mp044-retraining-") as directory:
        worktree = Path(directory)
        (worktree / "src").mkdir()
        shutil.copytree(ROOT / "src" / "mp044", worktree / "src" / "mp044")
        for relative in (
            "params.yaml",
            "mlflow.db",
            "reports/findings.yaml",
            "models/model.joblib",
            "data/raw/train.csv",
            "data/raw/later.csv",
            "data/raw/holdout_features.csv",
        ):
            destination = worktree / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
        (worktree / "models").mkdir(exist_ok=True)
        (worktree / "predictions").mkdir(exist_ok=True)
        (worktree / "reports").mkdir(exist_ok=True)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(worktree / "src")
        result = subprocess.run(
            [sys.executable, "-m", "mp044.monitor"],
            cwd=worktree,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()
            detail = detail.replace(str(worktree), "<temporary-workspace>")
            detail = detail.replace(str(ROOT), "<project>")
            raise RuntimeError(f"Isolated retraining failed (exit {result.returncode}): {detail[-3000:]}")
        report_path = worktree / "reports" / "stage4_monitoring.json"
        return json.loads(report_path.read_text(encoding="utf-8"))
