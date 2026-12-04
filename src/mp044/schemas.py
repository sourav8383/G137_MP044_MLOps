"""Stage 3: input validation for the prediction API.

The body of POST /predict has exactly the 8 client fields (PROBLEM.md section 5).
Client rules, enforced here so a bad request gets 422 and never reaches the model:
  1. buffaloes above 300 is impossible
  2. feed_kg below 50 is always a typing mistake
"""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SENTINEL = -999  # Stage 1 finding: typed in instead of a blank in fodder_price_rs


class MilkRecord(BaseModel):
    """One village centre on one day. Unknown fields (e.g. the leaking column) are rejected."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "cows": 55,
                "buffaloes": 275.5,
                "fodder_price_rs": 18.0,
                "temp_c": 28.9,
                "vet_visits": 2,
                "feed_kg": 2076,
                "breed_mix": "mixed",
                "village_cluster": "Cluster A",
            }
        },
    )

    cows: int = Field(ge=0)
    buffaloes: int = Field(ge=0, le=300)  # client rule 1
    # null (or -999) means "not known"; the model pipeline fills it with the median
    fodder_price_rs: Optional[float] = Field(ge=0)
    temp_c: float = Field(ge=-10, le=60)
    vet_visits: int = Field(ge=0)
    feed_kg: float = Field(ge=50)  # client rule 2
    breed_mix: Literal["desi", "crossbred", "mixed"]
    village_cluster: Literal["Cluster A", "Cluster B", "Cluster C"]

    @field_validator("fodder_price_rs", mode="before")
    @classmethod
    def sentinel_is_missing(cls, value):
        return None if value == SENTINEL else value

    @field_validator("breed_mix", mode="before")
    @classmethod
    def tidy_breed(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("village_cluster", mode="before")
    @classmethod
    def tidy_cluster(cls, value):
        return value.strip() if isinstance(value, str) else value


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[MilkRecord] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    prediction: float


class BatchResponse(BaseModel):
    predictions: list[Prediction]
