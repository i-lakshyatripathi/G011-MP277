"""
FastAPI Prediction Service for Warehouse Picking Time (Surat Fulfilment Centre)
Problem: MP277, Group: G011

Endpoints:
- GET /health: Health check probe returning {"status": "ok"}
- POST /predict: Predicts order pick_seconds from warehouse features
"""

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Ensure project root is in sys.path so model unpickling can find src.mp277.pipeline
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log_obj: Dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_obj.update(record.extra_data)
        return json.dumps(log_obj)


# Configure structured JSON logger on stdout per handbook section 9 & 11
logger = logging.getLogger("mp277_api")
logger.setLevel(logging.INFO)
logger.handlers.clear()
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(JsonFormatter())
logger.addHandler(_handler)
logger.propagate = False


class PickingOrderRequest(BaseModel):
    """
    Request schema for warehouse order picking prediction.
    Must have exactly these 8 fields per PROBLEM.md section 5.

    Client validation rules:
    1. items_in_order > 70 is rejected (le=70)
    2. picker_exp_months < 0 is rejected (ge=0)
    """

    items_in_order: int = Field(
        ...,
        le=70,
        description="Number of items in the order. Max 70 per client rule.",
        examples=[15],
    )
    aisle_distance_m: float = Field(
        ...,
        description="Aisle walking distance in metres.",
        examples=[45.0],
    )
    picker_exp_months: float = Field(
        ...,
        ge=0.0,
        description="Picker experience in months. Must be >= 0 per client rule.",
        examples=[12.0],
    )
    shelf_height_m: float = Field(
        ...,
        description="Average shelf height in metres.",
        examples=[1.8],
    )
    shift_hour: int = Field(
        ...,
        description="Hour of picking (e.g. 8-22).",
        examples=[10],
    )
    order_weight_kg: float = Field(
        ...,
        description="Total order weight in kilograms.",
        examples=[8.5],
    )
    zone_type: str = Field(
        ...,
        description="Storage zone type ('ambient', 'chilled', 'bulky').",
        examples=["ambient"],
    )
    shift: str = Field(
        ...,
        description="Shift name ('Morning', 'Evening', 'Night').",
        examples=["Morning"],
    )


class PredictionResponse(BaseModel):
    """Response schema for picking time prediction."""

    prediction: float = Field(
        ...,
        description="Predicted pick time in seconds.",
    )


MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "model.joblib"))
model_pipeline: Any = None


def load_model(path: Path = MODEL_PATH):
    """Load model pipeline artifact from disk."""
    global model_pipeline
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found at: {path}")
    model_pipeline = joblib.load(path)
    return model_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager for model initialization on startup."""
    global model_pipeline
    try:
        load_model(MODEL_PATH)
        logger.info(
            "Champion model loaded successfully",
            extra={"extra_data": {"model_path": str(MODEL_PATH), "event": "model_loaded"}},
        )
    except Exception as exc:
        logger.error(
            f"Failed to load champion model: {exc}",
            extra={"extra_data": {"model_path": str(MODEL_PATH), "event": "model_load_failed"}},
        )
    yield
    model_pipeline = None


app = FastAPI(
    title="MP277 Warehouse Picking Time Prediction Service",
    description="Surat Fulfilment Centre Order Picking Time API (Group G011)",
    version="1.0",
    lifespan=lifespan,
)


@app.get("/health", status_code=status.HTTP_200_OK)
def health() -> Dict[str, Any]:
    """Health check endpoint required by Kubernetes readiness and liveness probes."""
    return {
        "status": "ok",
        "model_loaded": model_pipeline is not None,
    }


@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict(request: PickingOrderRequest) -> PredictionResponse:
    """Predict order pick seconds based on warehouse order features."""
    global model_pipeline
    if model_pipeline is None:
        try:
            load_model(MODEL_PATH)
        except Exception as exc:
            logger.error(f"Prediction requested but model unavailable: {exc}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction model is currently unavailable.",
            )

    input_df = pd.DataFrame(
        {
            "items_in_order": [request.items_in_order],
            "aisle_distance_m": [request.aisle_distance_m],
            "picker_exp_months": [request.picker_exp_months],
            "shelf_height_m": [request.shelf_height_m],
            "shift_hour": [request.shift_hour],
            "order_weight_kg": [request.order_weight_kg],
            "zone_type": [request.zone_type],
            "shift": [request.shift],
        }
    )

    try:
        preds = model_pipeline.predict(input_df)
        pred_val = float(preds[0])
    except Exception as exc:
        logger.error(f"Inference error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        )

    # Structured JSON log line per prediction per handbook section 9 & 11
    logger.info(
        "Prediction made",
        extra={
            "extra_data": {
                "event": "prediction",
                "items_in_order": request.items_in_order,
                "aisle_distance_m": request.aisle_distance_m,
                "picker_exp_months": request.picker_exp_months,
                "shelf_height_m": request.shelf_height_m,
                "shift_hour": request.shift_hour,
                "order_weight_kg": request.order_weight_kg,
                "zone_type": request.zone_type,
                "shift": request.shift,
                "prediction": round(pred_val, 2),
            }
        },
    )

    return PredictionResponse(prediction=round(pred_val, 2))
