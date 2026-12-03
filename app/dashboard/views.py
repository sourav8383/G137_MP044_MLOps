"""MILKINTEL pages backed by repository artifacts and the live FastAPI service."""

import json
import subprocess
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

from app.dashboard.api_client import (
    ApiRequestError,
    get_api_json,
    predict_batch,
    predict_one,
    records_from_dataframe,
)
from app.dashboard.config import API_BASE_URL, ROOT, TEAM
from app.dashboard.data_access import (
    ResourceUnavailable,
    available_for_retraining,
    load_findings,
    load_holdout_features,
    load_holdout_predictions,
    load_monitoring_report,
    load_training_summary,
    mlflow_snapshot,
)
from app.dashboard.retraining import run_isolated_retraining


ISSUE_DETAILS = {
    "leaking_column": {
        "name": "Data leakage",
        "description": "A passbook amount is only known after collection and must not be a prediction input.",
        "detection": "Compared training and holdout columns and checked correlation with the target.",
        "severity": "Critical",
        "treatment": "Exclude from training features and reject extra fields at the API boundary.",
        "addressed": "Yes — the feature selector excludes it and the API schema forbids extra fields.",
    },
    "unit_mixup": {
        "name": "Unit mix-up",
        "description": "An inconsistent unit could make values incomparable across village clusters.",
        "detection": "Compared cluster-level numeric summaries against common unit-conversion factors.",
        "severity": "High",
        "treatment": "No correction is indicated by the audit; preserve source values.",
        "addressed": "Not applicable — no unit mix-up was reported.",
    },
    "sentinel_value": {
        "name": "Sentinel values",
        "description": "A special value was entered instead of leaving fodder price blank.",
        "detection": "Counted the configured sentinel in the audited column.",
        "severity": "Medium",
        "treatment": "Convert the sentinel to missing and let the existing imputer handle it.",
        "addressed": "Yes — the shared cleaning path replaces -999 with missing.",
    },
    "duplicate_rows": {
        "name": "Duplicate records",
        "description": "Repeated rows can overweight observations during model fitting.",
        "detection": "Counted exact duplicate training rows.",
        "severity": "Medium",
        "treatment": "Keep one copy of each identical training row.",
        "addressed": "Yes — training preprocessing drops duplicates.",
    },
    "stuck_sensor": {
        "name": "Stuck sensor",
        "description": "A sensor reading remained unchanged over a sustained date range.",
        "detection": "Looked for long consecutive runs of the same feature value within a cluster.",
        "severity": "High",
        "treatment": "Blank readings in the affected period; use the fitted imputer.",
        "addressed": "Yes — the training cleaning path blanks cows in the reported date window.",
    },
    "target_typos": {
        "name": "Target typos",
        "description": "An order-of-magnitude target entry could distort regression training.",
        "detection": "Searched for an isolated high-value target group separated from normal values.",
        "severity": "High",
        "treatment": "No target correction is indicated by the audit.",
        "addressed": "Not applicable — no target typos were reported.",
    },
    "spelling_variants": {
        "name": "Spelling variants",
        "description": "Inconsistent category spelling can split otherwise identical groups.",
        "detection": "Compared normalized text values between training and later-period data.",
        "severity": "Low",
        "treatment": "Trim whitespace and normalize breed labels before inference.",
        "addressed": "Yes — shared feature cleaning strips text and normalizes breed labels.",
    },
}


def _resource(loader: Callable[[], Any], label: str):
    try:
        return loader()
    except ResourceUnavailable as exc:
        st.warning(f"{label} unavailable: {exc}")
        return None


def _metric_row(items: list[tuple[str, Any, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, delta) in zip(columns, items):
        column.metric(label, value, delta=delta)


def _chart_title(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def render_overview() -> None:
    st.title("Overview dashboard")
    st.caption("A live view of available project artifacts and the configured prediction service.")

    predictions = _resource(load_holdout_predictions, "Holdout predictions")
    features = _resource(load_holdout_features, "Holdout features")
    summary = _resource(load_training_summary, "Training summary")
    findings = _resource(load_findings, "Data audit")
    monitoring = _resource(load_monitoring_report, "Monitoring report")
    registry = None
    try:
        registry = mlflow_snapshot()
    except ResourceUnavailable as exc:
        st.info(f"Live MLflow registry is unavailable: {exc}")

    api_health = None
    try:
        api_health = get_api_json("/health")
    except ApiRequestError:
        pass

    total = "Unavailable"
    if predictions is not None:
        total = f"{len(predictions):,}"
    clusters = "Unavailable"
    if features is not None and "village_cluster" in features:
        clusters = f"{features['village_cluster'].nunique(dropna=True):,}"
    best_run = None
    if registry:
        eligible = [
            run for run in registry["runs"]
            if "mae_valid" in run["metrics"]
        ]
        if eligible:
            best_run = min(eligible, key=lambda run: run["metrics"]["mae_valid"])
    best_name = best_run["run_name"] if best_run else "Unavailable"
    valid_mae = f"{best_run['metrics']['mae_valid']:.3f}" if best_run else "Unavailable"
    champion = (
        f"v{registry['champion_version']}"
        if registry and registry["champion_version"]
        else "Unconfirmed"
    )
    quality_count = "Unavailable"
    if findings:
        issues = findings.get("data_issues", {})
        quality_count = f"{sum(bool(item.get('present')) for item in issues.values())} / 7 flagged"
    drift_status = "Unavailable"
    if monitoring and isinstance(monitoring.get("psi"), dict) and monitoring["psi"]:
        max_psi = max(monitoring["psi"].values())
        level = "Major" if max_psi > 0.25 else "Moderate" if max_psi >= 0.1 else "Stable"
        drift_status = f"{level} · {monitoring.get('most_drifted_feature', 'feature')}"

    _metric_row(
        [
            ("Available holdout predictions", total, None),
            ("Holdout village clusters", clusters, None),
            ("Best tracked model", best_name, None),
            ("Validation MAE (litres)", valid_mae, None),
        ]
    )
    _metric_row(
        [
            ("Live champion alias", champion, None),
            ("Audit findings", quality_count, None),
            ("Latest reported drift", drift_status, None),
            (
                "Prediction API",
                "Healthy" if api_health and api_health.get("status") == "ok" else "Unavailable",
                None,
            ),
        ]
    )
    st.caption(
        "Full train/later datasets are DVC-managed and are not present in this checkout; "
        "the holdout count is not presented as the full dataset size."
    )

    if predictions is not None and features is not None and {
        "record_id", "date"
    }.issubset(features.columns):
        trend = features[["record_id", "date"]].merge(
            predictions[["record_id", "prediction"]], on="record_id", how="inner"
        )
        if not trend.empty:
            trend["date"] = pd.to_datetime(trend["date"], errors="coerce")
            trend = trend.dropna(subset=["date"]).groupby("date", as_index=False)["prediction"].mean()
            _chart_title("Holdout predicted milk collection")
            st.plotly_chart(
                px.line(
                    trend,
                    x="date",
                    y="prediction",
                    markers=True,
                    labels={"date": "Date", "prediction": "Mean predicted litres/day"},
                ),
                use_container_width=True,
            )
    left, right = st.columns(2)
    if features is not None and {"cows", "buffaloes"}.issubset(features.columns):
        animals = features[["cows", "buffaloes"]].melt(
            var_name="Animal type", value_name="Count per holdout record"
        )
        with left:
            _chart_title("Holdout animal-count distributions")
            st.plotly_chart(
                px.box(animals, x="Animal type", y="Count per holdout record", color="Animal type"),
                use_container_width=True,
            )
    if summary is not None:
        with right:
            _chart_title("Tracked validation performance")
            runs = pd.DataFrame(summary.get("runs", []))
            if not runs.empty and {"name", "mae_valid"}.issubset(runs.columns):
                st.plotly_chart(
                    px.bar(
                        runs.sort_values("mae_valid"),
                        x="name",
                        y="mae_valid",
                        labels={"name": "Model run", "mae_valid": "Validation MAE (litres)"},
                    ),
                    use_container_width=True,
                )
    if monitoring and monitoring.get("mae_by_group"):
        _chart_title("Reported later-period error by village cluster")
        group_data = pd.DataFrame(
            list(monitoring["mae_by_group"].items()),
            columns=["Village cluster", "MAE (litres)"],
        )
        st.plotly_chart(px.bar(group_data, x="Village cluster", y="MAE (litres)"), use_container_width=True)


def render_data_audit() -> None:
    st.title("Data quality & audit")
    findings = _resource(load_findings, "Audit findings")
    if findings is None:
        return
    issues = findings.get("data_issues", {})
    rows = []
    for key, details in ISSUE_DETAILS.items():
        finding = issues.get(key, {})
        present = finding.get("present")
        column = finding.get("column")
        count = finding.get("count")
        if key == "sentinel_value":
            count = finding.get("count")
        elif key == "stuck_sensor":
            count = None
        rows.append(
            {
                "Issue": details["name"],
                "Reported": "Present" if present else "Not reported",
                "Affected column": column or "—",
                "Affected records": str(count) if count is not None else "Not reported",
                "Severity": details["severity"],
                "Preprocessing status": details["addressed"],
                "Description": details["description"],
                "Detection method": details["detection"],
                "Recommended treatment": details["treatment"],
            }
        )
    flagged = sum(1 for issue in issues.values() if issue.get("present"))
    _metric_row(
        [
            ("Audited issue types", "7", None),
            ("Findings reported", str(flagged), None),
            ("Unreported issue types", str(7 - flagged), None),
            ("Group", findings.get("group_id", "Unavailable"), None),
        ]
    )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    status_counts = pd.DataFrame(
        {
            "Audit status": ["Present", "Not reported"],
            "Issue types": [flagged, 7 - flagged],
        }
    )
    _chart_title("Audit finding status by issue type (not affected-row counts)")
    st.plotly_chart(px.bar(status_counts, x="Audit status", y="Issue types", color="Audit status"), use_container_width=True)
    with st.expander("Finding-specific evidence"):
        for key, details in ISSUE_DETAILS.items():
            finding = issues.get(key, {})
            value = "Present" if finding.get("present") else "Not reported"
            extra = []
            if finding.get("count") is not None:
                extra.append(f"{finding['count']} affected records")
            if key == "stuck_sensor" and finding.get("start_date"):
                extra.append(
                    f"{finding.get('column')} from {finding.get('start_date')} to {finding.get('end_date')}"
                )
            st.markdown(f"**{details['name']} — {value}.** " + "; ".join(extra or ["No count/date supplied."]))


def render_prediction() -> None:
    st.title("Milk collection prediction")
    st.caption(f"Predictions are served only by the existing FastAPI model at `{API_BASE_URL}`.")
    st.info("The form follows the existing Pydantic schema; the dashboard does not load or recreate a model.")

    with st.form("single_prediction"):
        first, second, third = st.columns(3)
        with first:
            cows = st.number_input("Cows", min_value=0, step=1, value=55)
            buffaloes = st.number_input("Buffaloes (max 300)", min_value=0, max_value=300, step=1, value=146)
            price_unknown = st.checkbox("Fodder price is unknown")
            fodder_price = st.number_input(
                "Fodder price (Rs)", min_value=0.0, step=0.1, value=18.0, disabled=price_unknown
            )
        with second:
            temp = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=28.9, step=0.1)
            vet_visits = st.number_input("Veterinary visits", min_value=0, step=1, value=2)
            feed = st.number_input("Feed (kg, minimum 50)", min_value=50.0, step=1.0, value=2076.0)
        with third:
            breed = st.selectbox("Breed mix", ("desi", "crossbred", "mixed"))
            cluster = st.selectbox("Village cluster", ("Cluster A", "Cluster B", "Cluster C"))
        submit = st.form_submit_button("Predict milk collection", type="primary")

    if submit:
        record = {
            "cows": cows,
            "buffaloes": buffaloes,
            "fodder_price_rs": None if price_unknown else fodder_price,
            "temp_c": temp,
            "vet_visits": vet_visits,
            "feed_kg": feed,
            "breed_mix": breed,
            "village_cluster": cluster,
        }
        with st.spinner("Requesting a prediction from FastAPI…"):
            try:
                result = predict_one(record)
            except ApiRequestError as exc:
                st.error(str(exc))
            else:
                st.success("Prediction completed by the API.")
                try:
                    model_info = get_api_json("/model-info")
                except ApiRequestError:
                    model_file = "Unavailable"
                else:
                    model_file = model_info.get("model_file", "Unavailable")
                _metric_row(
                    [
                        ("Predicted milk (litres/day)", f"{result['prediction']:,.2f}", None),
                        ("API response", "200 OK", None),
                        ("Serving model file", model_file, None),
                    ]
                )
                st.caption("The existing API does not expose a model version; the registry alias is not used to infer one.")

    st.divider()
    _chart_title("Batch prediction")
    st.write("Upload a CSV with the eight API fields. Optional `record_id` and `date` columns are ignored.")
    upload = st.file_uploader("Batch CSV (1–1,000 records)", type=["csv"], key="batch_csv")
    if upload is not None and st.button("Run batch prediction", type="primary"):
        try:
            frame = pd.read_csv(upload)
            records = records_from_dataframe(frame)
            with st.spinner(f"Sending {len(records):,} records to FastAPI…"):
                result = predict_batch(records)
        except (ApiRequestError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(str(exc))
        else:
            output = pd.DataFrame(
                {"record_id": frame["record_id"] if "record_id" in frame else range(1, len(records) + 1),
                 "prediction": [item["prediction"] for item in result["predictions"]]}
            )
            st.success(f"Received {len(output):,} predictions from FastAPI.")
            st.dataframe(output, use_container_width=True, hide_index=True)
            st.download_button(
                "Download batch results",
                output.to_csv(index=False).encode("utf-8"),
                file_name="milk_predictions.csv",
                mime="text/csv",
            )


def render_experiments() -> None:
    st.title("MLflow experiment tracking")
    try:
        snapshot = mlflow_snapshot()
    except ResourceUnavailable as exc:
        st.warning(f"Live MLflow data unavailable: {exc}")
        summary = _resource(load_training_summary, "Version 1 training summary")
        if summary:
            st.caption("Showing the repository's recorded training summary; this is not a live MLflow query.")
            st.dataframe(pd.DataFrame(summary.get("runs", [])), use_container_width=True, hide_index=True)
        return

    runs = snapshot["runs"]
    _metric_row(
        [
            ("Experiment", snapshot["experiment_name"], None),
            ("Experiment ID", snapshot["experiment_id"] or "Not present", None),
            ("Runs in MLflow", f"{len(runs):,}", None),
            ("Live champion", f"v{snapshot['champion_version']}" if snapshot["champion_version"] else "Unassigned", None),
        ]
    )
    if not runs:
        st.info("No runs are recorded in the configured MLflow experiment.")
        return
    run_rows = []
    for run in runs:
        run_rows.append(
            {
                "Run": run["run_name"],
                "Run ID": run["run_id"],
                "Status": run["status"],
                "Started (UTC)": (
                    pd.to_datetime(run["start_time"], unit="ms", utc=True).strftime("%Y-%m-%d %H:%M:%S")
                    if run["start_time"] is not None
                    else "—"
                ),
                "Model type": run["params"].get("model_type", "—"),
                "Validation MAE": run["metrics"].get("mae_valid"),
                "Training MAE": run["metrics"].get("mae_train"),
                "Dataset SHA-256": run["params"].get("data_sha256", "—"),
                "Parameters": json.dumps(run["params"], sort_keys=True),
            }
        )
    table = pd.DataFrame(run_rows)
    st.dataframe(table, use_container_width=True, hide_index=True)
    comparison = table.dropna(subset=["Validation MAE"]).sort_values("Validation MAE")
    if not comparison.empty:
        _chart_title("Validation MAE comparison (lower is better)")
        st.plotly_chart(
            px.bar(
                comparison,
                x="Run",
                y="Validation MAE",
                color="Run",
                hover_data=["Run ID", "Training MAE"],
            ),
            use_container_width=True,
        )
        st.success(
            f"Lowest recorded validation MAE: {comparison.iloc[0]['Run']} "
            f"({comparison.iloc[0]['Validation MAE']:.3f} litres)."
        )


def render_model_registry() -> None:
    st.title("Model registry")
    try:
        snapshot = mlflow_snapshot()
    except ResourceUnavailable as exc:
        st.warning(f"Live registry unavailable: {exc}")
        st.info("Registry state is not inferred from README or report snapshots.")
        return
    versions = snapshot["versions"]
    _metric_row(
        [
            ("Registered model", snapshot["registered_model_name"], None),
            ("Available versions", str(len(versions)), None),
            ("Champion alias", f"v{snapshot['champion_version']}" if snapshot["champion_version"] else "Unassigned", None),
            ("Deployment state", "Reported separately by the API", None),
        ]
    )
    if not versions:
        st.info("The model exists in MLflow but has no recorded versions.")
        return
    rows = []
    for version in versions:
        rows.append(
            {
                "Version": version["version"],
                "Aliases": ", ".join(version["aliases"]) or "—",
                "Run ID": version["run_id"],
                "Created (UTC)": (
                    pd.to_datetime(version["creation_timestamp"], unit="ms", utc=True).strftime("%Y-%m-%d %H:%M:%S")
                    if version["creation_timestamp"] is not None
                    else "—"
                ),
                "Status": version["status"],
                "Description": version["description"] or "—",
                "Metadata": json.dumps(version["tags"], sort_keys=True),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("A registry alias is not proof that the same version is currently loaded by the serving API.")
    try:
        model_info = get_api_json("/model-info")
    except ApiRequestError as exc:
        st.warning(f"Serving model information unavailable: {exc}")
    else:
        st.markdown("**Serving API model information**")
        st.json(model_info)


def render_drift() -> None:
    st.title("Data drift monitoring")
    report = _resource(load_monitoring_report, "Drift monitoring report")
    if report is None:
        return
    psi = report.get("psi", {})
    if not psi:
        st.info("No PSI results are present in the monitoring report.")
        return
    drift = pd.DataFrame(list(psi.items()), columns=["Feature", "PSI"])
    drift["Severity"] = drift["PSI"].map(
        lambda value: "Major" if value > 0.25 else "Moderate" if value >= 0.1 else "Stable"
    )
    worst = report.get("most_drifted_feature")
    _metric_row(
        [
            ("Features monitored", str(len(drift)), None),
            ("Most drifted feature", worst or "Unavailable", None),
            ("Maximum PSI", f"{drift['PSI'].max():.4f}", None),
            ("Worst-served cluster", report.get("worst_served_group", "Unavailable"), None),
        ]
    )
    _chart_title("Population Stability Index")
    st.plotly_chart(
        px.bar(
            drift.sort_values("PSI", ascending=False),
            x="Feature",
            y="PSI",
            color="Severity",
            color_discrete_map={"Stable": "#4b9b73", "Moderate": "#d9a441", "Major": "#c65353"},
        ),
        use_container_width=True,
    )
    st.dataframe(drift, use_container_width=True, hide_index=True)
    st.caption("Project thresholds: PSI < 0.10 stable, 0.10–0.25 moderate, > 0.25 major.")
    if worst in psi:
        st.warning(f"`{worst}` has the highest reported PSI ({psi[worst]:.4f}).")

    by_group = report.get("mae_by_group", {})
    if by_group:
        _chart_title("Model error by village cluster")
        group_data = pd.DataFrame(list(by_group.items()), columns=["Village cluster", "MAE (litres)"])
        st.plotly_chart(px.bar(group_data, x="Village cluster", y="MAE (litres)"), use_container_width=True)
        st.dataframe(group_data, use_container_width=True, hide_index=True)

    st.markdown("**Feature distribution context**")
    features = _resource(load_holdout_features, "Holdout features")
    if features is not None:
        numeric = [column for column in psi if column in features.columns]
        if numeric:
            selected = st.selectbox("Inspect holdout distribution", numeric)
            st.plotly_chart(
                px.histogram(features, x=selected, nbins=30, title=f"{selected} — holdout only"),
                use_container_width=True,
            )
    st.info(
        "Train/later DVC datasets are not present in this checkout, so reference-vs-current "
        "distribution plots cannot be reconstructed. PSI values above are the saved project results."
    )


def render_retraining() -> None:
    st.title("Model retraining")
    report = _resource(load_monitoring_report, "Retraining evaluation report")
    if report is not None:
        v1 = report.get("mae_v1_on_check")
        v2 = report.get("mae_v2_on_check")
        improvement = ((v1 - v2) / v1 * 100) if isinstance(v1, (int, float)) and v1 else None
        _metric_row(
            [
                ("v1 evaluation MAE", f"{v1:.4f}" if v1 is not None else "Unavailable", None),
                ("v2 evaluation MAE", f"{v2:.4f}" if v2 is not None else "Unavailable", None),
                ("Improvement", f"{improvement:.2f}%" if improvement is not None else "Unavailable", None),
                ("Recorded decision", str(report.get("decision", "Unavailable")).upper(), None),
            ]
        )
        values = []
        if v1 is not None:
            values.append({"Model": "Original v1", "Evaluation MAE": v1})
        if v2 is not None:
            values.append({"Model": "Retrained v2", "Evaluation MAE": v2})
        if values:
            _chart_title("Evaluation-set comparison (lower is better)")
            st.plotly_chart(px.bar(pd.DataFrame(values), x="Model", y="Evaluation MAE", color="Model"), use_container_width=True)
        st.caption("These are check-set evaluation MAEs, distinct from the original v1 validation MAE.")
    else:
        st.info("No saved retraining evaluation report is available.")

    ready, missing = available_for_retraining()
    if not ready:
        st.warning(
            "The existing retraining job cannot run until DVC data/resources are present: "
            + ", ".join(missing)
        )
        st.button("Evaluate retraining in isolated workspace", disabled=True)
        return

    st.warning(
        "This runs the repository's existing monitor pipeline in a temporary copy. "
        "Its candidate, MLflow registry updates, and reports are discarded when evaluation ends; "
        "the working model and live registry are not modified."
    )
    confirmed = st.checkbox("I understand this starts a retraining evaluation.")
    if st.button("Evaluate retraining in isolated workspace", type="primary", disabled=not confirmed):
        with st.spinner("Running the existing retraining pipeline in isolation…"):
            try:
                result = run_isolated_retraining()
            except (RuntimeError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                st.error(f"Isolated retraining failed: {exc}")
            else:
                st.success("Evaluation completed. No model or live registry was promoted.")
                st.json(result)


def render_holdout() -> None:
    st.title("Holdout predictions")
    predictions = _resource(load_holdout_predictions, "Holdout predictions")
    if predictions is None:
        return
    st.caption("Only record IDs and model outputs are shown; no training rows or labels are included.")
    low, high = float(predictions["prediction"].min()), float(predictions["prediction"].max())
    _metric_row(
        [
            ("Prediction records", f"{len(predictions):,}", None),
            ("Mean prediction (litres/day)", f"{predictions['prediction'].mean():,.2f}", None),
            ("Minimum", f"{low:,.2f}", None),
            ("Maximum", f"{high:,.2f}", None),
        ]
    )
    search = st.text_input("Search record ID")
    bounds = st.slider(
        "Prediction range (litres/day)",
        min_value=low,
        max_value=high,
        value=(low, high),
    )
    filtered = predictions[
        predictions["prediction"].between(bounds[0], bounds[1])
        & predictions["record_id"].astype(str).str.contains(search, case=False, regex=False, na=False)
    ].sort_values("prediction", ascending=False)
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered predictions",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="holdout_predictions.csv",
        mime="text/csv",
    )
    _chart_title("Prediction distribution")
    st.plotly_chart(px.histogram(predictions, x="prediction", nbins=30, labels={"prediction": "Litres/day"}), use_container_width=True)


def _read_yaml(path: Path) -> dict[str, Any] | None:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return None


def render_system_health() -> None:
    st.title("API & deployment health")
    health_data = None
    model_data = None
    try:
        health_data = get_api_json("/health")
    except ApiRequestError as exc:
        st.error(f"FastAPI unavailable: {exc}")
    try:
        model_data = get_api_json("/model-info")
    except ApiRequestError as exc:
        st.warning(f"Model metadata unavailable: {exc}")

    _metric_row(
        [
            ("FastAPI", "Healthy" if health_data and health_data.get("status") == "ok" else "Unavailable", None),
            ("Configured endpoint", API_BASE_URL, None),
            ("Model metadata", "Available" if model_data else "Unavailable", None),
        ]
    )
    if health_data:
        st.markdown("**/health response**")
        st.json(health_data)
    if model_data:
        st.markdown("**/model-info response**")
        st.json(model_data)

    dockerfile = ROOT / "Dockerfile"
    docker_text = None
    try:
        docker_text = dockerfile.read_text(encoding="utf-8")
    except OSError as exc:
        st.warning(f"Docker configuration unavailable: {exc}")
    image = "Not specified"
    if docker_text:
        image = next((line.split(maxsplit=1)[1] for line in docker_text.splitlines() if line.startswith("FROM ")), image)
    deployment = _read_yaml(ROOT / "k8s" / "deployment.yaml")
    service = _read_yaml(ROOT / "k8s" / "service.yaml")
    st.subheader("Deployment configuration")
    _metric_row(
        [
            ("Docker base image", image, None),
            ("Kubernetes deployment", deployment.get("metadata", {}).get("name", "Unavailable") if deployment else "Unavailable", None),
            ("Configured replicas", str(deployment.get("spec", {}).get("replicas", "Unavailable")) if deployment else "Unavailable", None),
            ("Kubernetes state", "Configured; cluster not queried", None),
        ]
    )
    if deployment:
        container = deployment.get("spec", {}).get("template", {}).get("spec", {}).get("containers", [{}])[0]
        _metric_row(
            [
                ("Configured image", container.get("image", "Unavailable"), None),
                ("Readiness probe", str(container.get("readinessProbe", {}).get("httpGet", {}).get("path", "Unavailable")), None),
                ("Liveness probe", str(container.get("livenessProbe", {}).get("httpGet", {}).get("path", "Unavailable")), None),
            ]
        )
    if service:
        st.markdown("**Kubernetes Service**")
        st.json(service)
    st.info("Kubernetes is shown as configured only. No cluster connection was made to verify runtime state.")
    st.markdown("**Structured logs**")
    st.write("The API writes one JSON log line per prediction to stdout; the repository has no log aggregation endpoint.")


def render_about() -> None:
    st.title("About MILKINTEL")
    st.subheader("Village Milk Intelligence Platform")
    st.write(
        "**Village Milk Collection — Indore** supports collection-centre planning by estimating "
        "daily milk quantity from livestock, feed, weather, veterinary visits, breed mix, and cluster."
    )
    _metric_row(
        [
            ("Group", "G137", None),
            ("Problem ID", "MP044", None),
            ("Course", "SCSE3040 MLOps", None),
            ("Target", "`litres_per_day`", None),
        ]
    )
    st.markdown("**Team**")
    st.dataframe(
        pd.DataFrame(TEAM, columns=["Member", "Enrollment number"]),
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("Objectives and MLOps workflow", expanded=True):
        st.markdown(
            """
            - Audit and clean collection data without using post-event leakage.
            - Compare regression experiments and track them with MLflow.
            - Serve predictions through the existing FastAPI endpoint.
            - Monitor feature drift and village-cluster error.
            - Evaluate retraining against the existing promotion rule.
            """
        )
    st.markdown("**Technology stack**")
    st.write("Python · Pandas · NumPy · scikit-learn · MLflow · FastAPI · Streamlit · Plotly · Docker · Kubernetes")

    stages = [
        ("Data collection", "DVC-managed train/later data and checked-in holdout features."),
        ("Data validation", "Stage 1 audits leakage, sentinel values, duplicates, and sensor patterns."),
        ("Data cleaning", "Shared preprocessing removes duplicates, normalizes text, and handles sentinels."),
        ("Feature engineering", "Six numeric and two categorical API features; leakage column excluded."),
        ("Model training", "Chronological validation compares regression configurations."),
        ("MLflow tracking", "Run parameters, MAE metrics, dataset hashes, and model artifacts."),
        ("Model registry", "Registered versions and the champion alias are queried from MLflow."),
        ("FastAPI service", "Validated single and batch prediction endpoints load the saved pipeline."),
        ("Docker", "Container image packages the API and its serving model."),
        ("Kubernetes", "Deployment and Service manifests configure replicas and health probes."),
        ("Monitoring", "Saved PSI and per-cluster MAE report tracks later-period behavior."),
        ("Drift & retraining", "A later-period check evaluates v2 against the existing promotion threshold."),
    ]
    st.subheader("MLOps architecture")
    x = [0.5] * len(stages)
    y = [0.96 - index * 0.085 for index in range(len(stages))]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers+text",
            text=[f"{index + 1}. {stage[0]}" for index, stage in enumerate(stages)],
            textposition="middle right",
            marker={"size": 20, "color": ["#1d6b50"] * 4 + ["#295d83"] * 4 + ["#718545"] * 4},
            hovertext=[stage[1] for stage in stages],
            hovertemplate="%{text}<br>%{hovertext}<extra></extra>",
        )
    )
    for index in range(len(stages) - 1):
        figure.add_annotation(
            x=0.5,
            y=y[index + 1] + 0.025,
            ax=0.5,
            ay=y[index] - 0.025,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1.5,
            arrowcolor="#aab8b2",
        )
    figure.update_layout(
        height=850,
        margin={"l": 10, "r": 30, "t": 15, "b": 10},
        xaxis={"visible": False, "range": [0.02, 0.98]},
        yaxis={"visible": False, "range": [0, 1.02]},
        showlegend=False,
        plot_bgcolor="white",
    )
    st.plotly_chart(figure, use_container_width=True)
    st.dataframe(pd.DataFrame(stages, columns=["Stage", "Purpose"]), use_container_width=True, hide_index=True)
