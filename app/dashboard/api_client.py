"""Typed HTTP client for the existing MP044 FastAPI service."""

from typing import Any

import pandas as pd
import requests
from pydantic import ValidationError

from app.dashboard.config import API_BASE_URL, FEATURES
from mp044.schemas import MilkRecord


class ApiRequestError(RuntimeError):
    """A prediction API request failed or returned an unexpected response."""


def get_api_json(endpoint: str) -> dict[str, Any]:
    try:
        response = requests.get(f"{API_BASE_URL}{endpoint}", timeout=5)
        response.raise_for_status()
        body = response.json()
    except requests.RequestException as exc:
        raise ApiRequestError(f"Could not reach the API at {API_BASE_URL}: {exc}") from exc
    except ValueError as exc:
        raise ApiRequestError(f"The API returned invalid JSON for {endpoint}.") from exc
    if not isinstance(body, dict):
        raise ApiRequestError(f"The API returned an unexpected response for {endpoint}.")
    return body


def _post_json(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.post(
            f"{API_BASE_URL}{endpoint}",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        body = response.json()
    except requests.HTTPError as exc:
        detail = exc.response.text[:1000] if exc.response is not None else str(exc)
        status = exc.response.status_code if exc.response is not None else "unknown status"
        raise ApiRequestError(f"API request failed ({status}): {detail}") from exc
    except requests.RequestException as exc:
        raise ApiRequestError(f"Could not reach the API at {API_BASE_URL}: {exc}") from exc
    except ValueError as exc:
        raise ApiRequestError(f"The API returned invalid JSON for {endpoint}.") from exc
    if not isinstance(body, dict):
        raise ApiRequestError(f"The API returned an unexpected response for {endpoint}.")
    return body


def validate_record(values: dict[str, Any]) -> dict[str, Any]:
    try:
        return MilkRecord.model_validate(values).model_dump(mode="json")
    except ValidationError as exc:
        raise ApiRequestError(f"Input does not match the prediction schema: {exc}") from exc


def records_from_dataframe(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate a batch CSV against the API schema, allowing only ID/date metadata."""
    required = set(FEATURES)
    missing = sorted(required - set(frame.columns))
    allowed_metadata = {"record_id", "date"}
    unexpected = sorted(set(frame.columns) - required - allowed_metadata)
    if missing or unexpected:
        problems = []
        if missing:
            problems.append(f"missing columns: {', '.join(missing)}")
        if unexpected:
            problems.append(f"unsupported columns: {', '.join(unexpected)}")
        raise ApiRequestError("Batch CSV schema mismatch; " + "; ".join(problems))
    if frame.empty:
        raise ApiRequestError("The batch CSV contains no prediction records.")
    if len(frame) > 1000:
        raise ApiRequestError("The batch endpoint accepts at most 1,000 records.")

    selected = frame.loc[:, list(FEATURES)]
    values = selected.astype(object).where(pd.notna(selected), None)
    records = []
    for row_number, row in enumerate(values.to_dict(orient="records"), start=1):
        try:
            records.append(MilkRecord.model_validate(row).model_dump(mode="json"))
        except ValidationError as exc:
            raise ApiRequestError(f"Invalid record on CSV row {row_number + 1}: {exc}") from exc
    return records


def predict_one(values: dict[str, Any]) -> dict[str, Any]:
    return _post_json("/predict", validate_record(values))


def predict_batch(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not 1 <= len(records) <= 1000:
        raise ApiRequestError("Batch size must be between 1 and 1,000 records.")
    validated = [validate_record(record) for record in records]
    return _post_json("/predict/batch", {"records": validated})
