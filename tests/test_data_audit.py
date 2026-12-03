"""Tests for the seven Stage 1 detectors. Data is built inside the tests (CSVs are not in git)."""
import numpy as np
import pandas as pd
import pytest

from mp044 import data_audit as da


def make_train(n=300, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "record_id": [f"T{i:04d}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
        "cows": rng.integers(10, 200, n),
        "buffaloes": rng.integers(5, 150, n),
        "fodder_price_rs": rng.uniform(10, 40, n).round(1),
        "temp_c": rng.uniform(5, 45, n).round(1),
        "vet_visits": rng.integers(0, 11, n),
        "feed_kg": rng.integers(100, 3000, n),
        "breed_mix": rng.choice(["desi", "crossbred", "mixed"], n),
        "village_cluster": rng.choice(["Cluster A", "Cluster B", "Cluster C"], n),
    })
    df["litres_per_day"] = (2.0 * df.cows + 1.5 * df.buffaloes + rng.normal(0, 20, n) + 200).round(1)
    df["litres_paid_in_passbook"] = (df.litres_per_day + rng.normal(0, 3, n)).round(1)
    return df


@pytest.fixture()
def clean_train():
    return make_train()


@pytest.fixture()
def holdout(clean_train):
    return clean_train.drop(columns=["litres_per_day", "litres_paid_in_passbook"]).head(20)


def test_leaking_column_found_when_missing_from_holdout(clean_train, holdout):
    res = da.detect_leaking_column(clean_train, holdout)
    assert res == {"present": True, "column": "litres_paid_in_passbook"}


def test_leaking_column_absent_when_holdout_has_it(clean_train):
    assert da.detect_leaking_column(clean_train, clean_train)["present"] is False


def test_sentinel_count(clean_train):
    clean_train.loc[[1, 2, 3], "fodder_price_rs"] = -999
    res = da.detect_sentinel_value(clean_train)
    assert (res["present"], res["column"], res["value"], res["count"]) == (
        True, "fodder_price_rs", -999, 3)


def test_sentinel_absent(clean_train):
    assert da.detect_sentinel_value(clean_train)["present"] is False


def test_duplicate_rows_counts_extra_copies(clean_train):
    dup = pd.concat([clean_train, clean_train.iloc[[0, 0, 5]]], ignore_index=True)
    assert da.detect_duplicate_rows(dup) == {"present": True, "count": 3}
    assert da.detect_duplicate_rows(clean_train)["present"] is False


def test_stuck_sensor_dates(clean_train):
    clean_train["village_cluster"] = "Cluster A"  # the detector looks per cluster
    clean_train.loc[100:129, "cows"] = 162
    res = da.detect_stuck_sensor(clean_train)
    assert res["present"] is True
    assert res["column"] == "cows"
    assert res["start_date"] == clean_train.loc[100, "date"]
    assert res["end_date"] == clean_train.loc[129, "date"]


def test_stuck_sensor_absent(clean_train):
    assert da.detect_stuck_sensor(clean_train)["present"] is False


def test_target_typos_detected(clean_train):
    clean_train.loc[[10, 20, 30], "litres_per_day"] *= 10
    res = da.detect_target_typos(clean_train)
    assert res["present"] is True and res["count"] == 3


def test_target_typos_absent(clean_train):
    assert da.detect_target_typos(clean_train)["present"] is False


def test_unit_mixup_absent_on_clean_data(clean_train):
    assert da.detect_unit_mixup(clean_train)["present"] is False


def test_spelling_variants_found(clean_train):
    later = clean_train.copy()
    clean_train.loc[clean_train.index[::7], "breed_mix"] = "Desi "
    clean_train.loc[clean_train.index[3::7], "breed_mix"] = "DESI"
    res = da.detect_spelling_variants(clean_train, later)
    assert res["present"] is True and res["column"] == "breed_mix" and res["true_levels"] == 3


def test_spelling_variants_absent(clean_train):
    assert da.detect_spelling_variants(clean_train, clean_train.copy())["present"] is False


def test_audit_returns_all_seven_kinds(clean_train, holdout):
    out = da.audit_data_issues(clean_train, clean_train.copy(), holdout)
    assert set(out) == {"leaking_column", "unit_mixup", "sentinel_value", "duplicate_rows",
                        "stuck_sensor", "target_typos", "spelling_variants"}
