"""Read-only access to the project's reports, CSV artifacts, and MLflow store."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from app.dashboard.config import (
    CHAMPION_ALIAS,
    EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    ROOT,
)


class ResourceUnavailable(RuntimeError):
    """A local project resource is absent or cannot be read."""


def _read_file(path: Path, reader):
    if not path.is_file():
        raise ResourceUnavailable(f"Required project file is not available: {path.name}")
    try:
        return reader(path)
    except (OSError, UnicodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ResourceUnavailable(f"Could not read {path.name}: {exc}") from exc


def load_json(path: Path) -> dict[str, Any]:
    return _read_file(path, lambda source: json.loads(source.read_text(encoding="utf-8")))


def load_yaml(path: Path) -> dict[str, Any]:
    return _read_file(path, lambda source: yaml.safe_load(source.read_text(encoding="utf-8")) or {})


def load_csv(path: Path) -> pd.DataFrame:
    return _read_file(path, lambda source: pd.read_csv(source))


def load_findings() -> dict[str, Any]:
    return load_yaml(ROOT / "reports" / "findings.yaml")


def load_training_summary() -> dict[str, Any]:
    return load_json(ROOT / "reports" / "v1_training_summary.json")


def load_monitoring_report() -> dict[str, Any]:
    return load_json(ROOT / "reports" / "stage4_monitoring.json")


def load_holdout_predictions() -> pd.DataFrame:
    data = load_csv(ROOT / "predictions" / "holdout_predictions.csv")
    required = {"record_id", "prediction"}
    if not required.issubset(data.columns):
        raise ResourceUnavailable("holdout_predictions.csv is missing its expected columns.")
    return data


def load_holdout_features() -> pd.DataFrame:
    return load_csv(ROOT / "data" / "raw" / "holdout_features.csv")


def mlflow_snapshot() -> dict[str, Any]:
    """Return real run and registry metadata from the local MLflow tracking store."""
    if not (ROOT / "mlflow.db").is_file():
        raise ResourceUnavailable("The local MLflow database (mlflow.db) is not available.")
    try:
        from mlflow import MlflowClient
        from mlflow.exceptions import MlflowException
        from sqlalchemy.exc import SQLAlchemyError
    except ImportError as exc:
        raise ResourceUnavailable(
            "MLflow is not installed. Install the project requirements to read the registry."
        ) from exc

    try:
        client = MlflowClient(
            tracking_uri=MLFLOW_TRACKING_URI,
            registry_uri=MLFLOW_TRACKING_URI,
        )
        experiments = client.search_experiments()
        experiment = next((item for item in experiments if item.name == EXPERIMENT_NAME), None)
        runs = []
        if experiment is not None:
            for run in client.search_runs(
                [experiment.experiment_id],
                order_by=["attributes.start_time DESC"],
                max_results=1000,
            ):
                runs.append(
                    {
                        "run_id": run.info.run_id,
                        "run_name": run.data.tags.get("mlflow.runName", "Unnamed run"),
                        "status": run.info.status,
                        "start_time": run.info.start_time,
                        "metrics": dict(run.data.metrics),
                        "params": dict(run.data.params),
                    }
                )

        model = client.get_registered_model(REGISTERED_MODEL_NAME)
        versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    except (MlflowException, SQLAlchemyError, sqlite3.Error, OSError) as exc:
        raise ResourceUnavailable(
            "Could not query the MLflow tracking store; check mlflow.db and its schema."
        ) from exc

    aliases = dict(model.aliases or {})
    return {
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": experiment.experiment_id if experiment else None,
        "runs": runs,
        "registered_model_name": model.name,
        "aliases": aliases,
        "champion_version": aliases.get(CHAMPION_ALIAS),
        "versions": [
            {
                "version": version.version,
                "run_id": version.run_id,
                "creation_timestamp": version.creation_timestamp,
                "status": version.status,
                "aliases": [
                    alias
                    for alias, target_version in aliases.items()
                    if str(target_version) == str(version.version)
                ],
                "description": version.description,
                "tags": dict(version.tags or {}),
            }
            for version in sorted(versions, key=lambda item: int(item.version), reverse=True)
        ],
    }


def available_for_retraining() -> tuple[bool, list[str]]:
    required = (
        ROOT / "data" / "raw" / "train.csv",
        ROOT / "data" / "raw" / "later.csv",
        ROOT / "data" / "raw" / "holdout_features.csv",
        ROOT / "models" / "model.joblib",
        ROOT / "mlflow.db",
    )
    missing = [path.relative_to(ROOT).as_posix() for path in required if not path.is_file()]
    return not missing, missing
