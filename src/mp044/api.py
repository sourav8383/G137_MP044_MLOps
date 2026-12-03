"""Stage 3: FastAPI prediction service.

Run from the repository root:
    uvicorn app.main:app --app-dir . --port 8000      (or: uvicorn mp044.api:app --app-dir src)
Interactive docs: http://127.0.0.1:8000/docs
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from mp044.logging_config import setup_logging
from mp044.schemas import BatchRequest, BatchResponse, MilkRecord, Prediction
from mp044.serving import ModelService

setup_logging()
log = logging.getLogger("mp044.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.service = ModelService()
        log.info("model loaded", extra={"event": "model_loaded",
                                        "model_sha256": app.state.service.model_sha256})
    except Exception:  # keep the app up so /health can report the problem
        log.exception("Model could not be loaded", extra={"event": "model_load_failed"})
        app.state.service = None
    yield


app = FastAPI(title="MP044 Village Milk Collection API", version="1.0.0", lifespan=lifespan)


def get_service(request: Request) -> ModelService:
    service = request.app.state.service
    if service is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return service


def run_predictions(service, records, endpoint):
    """Predict, then write one JSON log line per prediction."""
    started = time.perf_counter()
    rows = [r.model_dump() for r in records]
    values = service.predict(rows)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    for row, value in zip(rows, values):
        log.info("prediction", extra={"event": "prediction", "endpoint": endpoint,
                                      "input": row, "prediction": value,
                                      "latency_ms": latency_ms})
    return values


@app.get("/health")
def health(request: Request):
    get_service(request)
    return {"status": "ok"}


@app.get("/model-info")
def model_info(request: Request):
    service = get_service(request)
    return {
        "model_file": service.model_path.name,
        "model_sha256": service.model_sha256,
        "features": service.features,
    }


@app.post("/predict", response_model=Prediction)
def predict(record: MilkRecord, request: Request):
    value = run_predictions(get_service(request), [record], "/predict")[0]
    return Prediction(prediction=value)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    values = run_predictions(get_service(request), batch.records, "/predict/batch")
    return BatchResponse(predictions=[Prediction(prediction=v) for v in values])
