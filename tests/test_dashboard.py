import pandas as pd
import pytest

from app.dashboard.api_client import ApiRequestError, records_from_dataframe


def valid_batch_frame():
    return pd.DataFrame(
        [
            {
                "record_id": "R1",
                "date": "2026-09-01",
                "cows": 55,
                "buffaloes": 146,
                "fodder_price_rs": None,
                "temp_c": 28.9,
                "vet_visits": 2,
                "feed_kg": 2076,
                "breed_mix": "mixed",
                "village_cluster": "Cluster A",
            }
        ]
    )


def test_batch_csv_ignores_only_non_model_metadata_and_preserves_missing_price():
    records = records_from_dataframe(valid_batch_frame())

    assert len(records) == 1
    assert records[0]["fodder_price_rs"] is None
    assert "record_id" not in records[0]
    assert "date" not in records[0]


def test_batch_csv_rejects_leaking_or_unknown_columns():
    frame = valid_batch_frame()
    frame["litres_paid_in_passbook"] = 900

    with pytest.raises(ApiRequestError, match="unsupported columns"):
        records_from_dataframe(frame)


def test_batch_csv_enforces_the_existing_api_field_constraints():
    frame = valid_batch_frame()
    frame.loc[0, "buffaloes"] = 301

    with pytest.raises(ApiRequestError, match="CSV row 2"):
        records_from_dataframe(frame)
