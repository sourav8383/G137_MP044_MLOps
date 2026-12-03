# MILKINTEL dashboard

MILKINTEL is a Streamlit demonstration dashboard for the G137 MP044 Village Milk
Collection MLOps project. It is an additional interface; the existing FastAPI,
training pipeline, models, and Kubernetes manifests remain in place.

## Pages

1. Overview dashboard
2. Data quality and audit
3. Milk collection prediction (single and batch via FastAPI)
4. MLflow experiment tracking
5. Model registry
6. Data drift monitoring
7. Model retraining evaluation
8. Holdout predictions
9. API and deployment health
10. About the project and MLOps architecture

Values are read from project artifacts or live services. A dashboard status of
"unavailable" means the resource could not be read; it is not treated as a
successful status. The API does not expose a serving model version, so the
dashboard reports its `/model-info` response and does not infer a deployed
version from the MLflow alias.

## Local setup

Use Python 3.12, then install the dashboard and existing API dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-app.txt
```

In a first terminal, start the existing FastAPI app from the repository root:

```bash
PYTHONPATH=src uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
streamlit run app/dashboard/main.py
```

Open the Streamlit URL printed by the command (normally
`http://localhost:8501`). By default the dashboard calls
`http://127.0.0.1:8000`. Configure another backend URL with
`MP044_API_URL`, for example:

```bash
MP044_API_URL=http://127.0.0.1:8000 streamlit run app/dashboard/main.py
```

The prediction inputs follow `src/mp044/schemas.py`. Batch CSVs must contain
exactly the eight model input fields; optional `record_id` and `date` columns
are accepted as metadata and are not sent to the model. The API limits batches
to 1,000 records.

## Project resources and limitations

- MLflow is queried from the repository's `mlflow.db`, using the experiment
  and registered-model names in `params.yaml`.
- Audit, monitoring, training summary, model registry, and prediction history
  are read from their existing project artifacts.
- `train.csv` and `later.csv` are DVC-managed and are not included in the
  repository checkout. Run `dvc pull` with the project's configured remote
  before using any feature that requires those files. Dashboard pages make
  missing resources explicit instead of inventing records or distributions.
- The checked-in holdout prediction file contains 250 records. The dashboard
  presents that count as holdout predictions, not as the size of the full
  training dataset.
- Kubernetes YAML is presented as configuration. The dashboard does not claim
  a cluster is running because it does not query a Kubernetes context.
- The retraining action is enabled only when the required CSVs, model, and
  MLflow database are present. It requires explicit confirmation, runs the
  existing `mp044.monitor` workflow in a temporary project copy, and discards
  its model, reports, and registry changes. It never replaces the checked-in
  serving model or updates the live registry.

## Dashboard Docker image

Build from the repository root:

```bash
docker build -f Dockerfile.dashboard -t milkintel-dashboard:1.0 .
```

Run the API on the host first, then connect the dashboard container to it:

```bash
docker run --rm -p 8501:8501 \
  -e MP044_API_URL=http://host.docker.internal:8000 \
  milkintel-dashboard:1.0
```

On Linux, use the host's reachable address or add a host-gateway mapping as
appropriate for the Docker installation. For a containerized API, use its
service name and port instead. Dashboard settings are supplied through
environment variables; no credentials are embedded in the image.

## Troubleshooting

- **API unavailable:** start FastAPI and check `MP044_API_URL`; verify
  `GET /health` and `GET /model-info`.
- **MLflow unavailable:** install `requirements-app.txt` and confirm
  `mlflow.db` is present and readable.
- **Missing train/later data:** configure the DVC remote and run `dvc pull`.
- **Batch request rejected:** use all eight schema fields, correct invalid
  values, remove unsupported columns, and keep the batch at or below 1,000 rows.
- **Docker cannot reach the API:** `127.0.0.1` inside a container refers to
  that container; set `MP044_API_URL` to a host-reachable or service address.

## Tests

Run the project suite, including focused dashboard batch-schema tests:

```bash
python -m pytest -v
```

Run a dashboard syntax check without starting services:

```bash
python -m compileall -q app/dashboard
```
