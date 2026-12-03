"""Dashboard paths and shared project metadata."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API_BASE_URL = os.getenv("MP044_API_URL", "http://127.0.0.1:8000").rstrip("/")
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT_NAME = "mp044-milk-collection"
REGISTERED_MODEL_NAME = "mp044-milk-model"
CHAMPION_ALIAS = "champion"

FEATURES = (
    "cows",
    "buffaloes",
    "fodder_price_rs",
    "temp_c",
    "vet_visits",
    "feed_kg",
    "breed_mix",
    "village_cluster",
)

TEAM = (
    ("Sukhbeer Kaur", "S24CSEU0569"),
    ("Hanu Singhal", "S24CSEU0754"),
    ("Sourav Dash", "S24CSEU0557"),
    ("Hardik Garg", "S24CSEU0749"),
)
