"""Part E FastAPI Serving Application for the Zomato Order Intelligence Platform.

Run locally from the repository root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /                     Welcome banner
    GET  /health               Liveness probe -> {"status": "ok"}
    GET  /info                 Model metadata, versions, feature lists, monitoring snapshot
    POST /predict/eta          Delivery-time regression estimate via saved eta_pipeline.joblib
    POST /predict/cancel-risk  Cancellation probability & cost-tuned flag via cancel_pipeline.joblib
    POST /support/ask          Guarded Part D RAG support assistant (input guard -> RAG -> output guard)
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.assistant import ask_support
from mlops.monitoring import monitor
from src.features import SERVING_RAW_FEATURES

_REPO_ROOT = Path(__file__).resolve().parent.parent

ETA_MODEL_VERSION = "eta-lasso-v1.0"
CANCEL_MODEL_VERSION = "cancel-xgb-v1.0"
ASSISTANT_VERSION = "support-rag-qwen2.5-0.5b-v1.0"

# Runtime state populated strictly inside lifespan startup
STATE: Dict[str, Any] = {
    "eta_pipeline": None,
    "cancel_pipeline": None,
    "cancel_threshold": 0.5,
    "cancel_model_name": "unknown",
    "eta_model_name": "unknown",
    "assistant_config": {},
    "loaded": False,
}


class OrderRequest(BaseModel):
    """Strict Pydantic contract shared by /predict/eta and /predict/cancel-risk."""

    restaurant_id: int = Field(..., ge=1, le=240, description="Restaurant identifier (1..240)")
    order_ts: str = Field(..., description="Order timestamp string, e.g. '2026-03-15 20:15'")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, description="Number of items in basket (>= 1)")
    order_value_inr: float = Field(..., gt=0, description="Basket value in INR (> 0)")
    distance_km: float = Field(..., gt=0, description="Restaurant-to-customer distance in km (> 0)")
    prep_time_min: float = Field(..., gt=0, description="Quoted kitchen prep time in minutes (> 0)")
    rider_load: float = Field(..., ge=0, description="Active concurrent orders on rider (>= 0)")
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def _validate_order_ts(cls, v: str) -> str:
        try:
            pd.to_datetime(v)
        except Exception as exc:
            raise ValueError(f"Invalid order_ts timestamp: {v}") from exc
        return v


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: List[str]
    guardrails: Dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load saved Part B pipelines, cost threshold, and Part D config once at startup."""
    eta_path = _REPO_ROOT / "models" / "eta_pipeline.joblib"
    cancel_path = _REPO_ROOT / "models" / "cancel_pipeline.joblib"
    thr_path = _REPO_ROOT / "models" / "cancel_threshold.json"
    asst_cfg_path = _REPO_ROOT / "models" / "assistant_config.json"

    eta_pipe = joblib.load(eta_path)
    cancel_pipe = joblib.load(cancel_path)
    thr_data = json.loads(thr_path.read_text(encoding="utf-8"))
    asst_cfg = (
        json.loads(asst_cfg_path.read_text(encoding="utf-8"))
        if asst_cfg_path.exists()
        else {}
    )

    STATE["eta_pipeline"] = eta_pipe
    STATE["cancel_pipeline"] = cancel_pipe
    STATE["cancel_threshold"] = float(thr_data["threshold"])
    STATE["cancel_model_name"] = type(cancel_pipe.named_steps["model"]).__name__
    STATE["eta_model_name"] = type(eta_pipe.named_steps["model"]).__name__
    STATE["assistant_config"] = asst_cfg
    STATE["loaded"] = True
    yield
    STATE["loaded"] = False


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    description="Unified serving API for ETA prediction, cancellation risk, and guarded policy support.",
    lifespan=lifespan,
)


def _request_to_df(req: OrderRequest) -> pd.DataFrame:
    """Convert validated Pydantic payload to a 1-row DataFrame for pipeline inference."""
    return pd.DataFrame([req.model_dump()])[SERVING_RAW_FEATURES]


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "message": "Welcome to the Zomato Order Intelligence Platform API.",
        "docs_note": "Use /health, /info, /predict/eta, /predict/cancel-risk, and /support/ask.",
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> Dict[str, Any]:
    return {
        "loaded": STATE["loaded"],
        "models": {
            "eta": {
                "name": STATE["eta_model_name"],
                "version": ETA_MODEL_VERSION,
                "features": SERVING_RAW_FEATURES,
            },
            "cancel_risk": {
                "name": STATE["cancel_model_name"],
                "version": CANCEL_MODEL_VERSION,
                "threshold": STATE["cancel_threshold"],
                "features": SERVING_RAW_FEATURES,
            },
            "support_assistant": {
                "version": ASSISTANT_VERSION,
                "config": STATE["assistant_config"],
            },
        },
        "monitoring": monitor.snapshot(),
    }


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(req: OrderRequest) -> EtaResponse:
    t0 = time.perf_counter()
    try:
        pipe = STATE["eta_pipeline"]
        if pipe is None:
            raise RuntimeError("ETA pipeline is not loaded.")
        df = _request_to_df(req)
        pred_eta = float(pipe.predict(df)[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Proxy certainty score in (0, 1] inversely related to relative residual spread (~4.9 min)
        conf = max(0.0, min(1.0, 1.0 / (1.0 + 4.9142 / max(pred_eta, 1.0))))
        monitor.record_prediction(
            endpoint="/predict/eta",
            model_version=ETA_MODEL_VERSION,
            prediction=round(pred_eta, 4),
            confidence=conf,
            latency_ms=latency_ms,
        )
        return EtaResponse(eta_minutes=pred_eta, model_version=ETA_MODEL_VERSION)
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(req: OrderRequest) -> CancelRiskResponse:
    t0 = time.perf_counter()
    try:
        pipe = STATE["cancel_pipeline"]
        if pipe is None:
            raise RuntimeError("Cancellation pipeline is not loaded.")
        df = _request_to_df(req)
        prob = float(pipe.predict_proba(df)[0, 1])
        thr = float(STATE["cancel_threshold"])
        flag = int(prob >= thr)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        monitor.record_prediction(
            endpoint="/predict/cancel-risk",
            model_version=CANCEL_MODEL_VERSION,
            prediction={"probability": round(prob, 6), "flag": flag},
            confidence=max(prob, 1.0 - prob),
            latency_ms=latency_ms,
            cancel_flag=flag,
        )
        return CancelRiskResponse(
            cancel_probability=prob,
            flag=flag,
            threshold=thr,
            model_version=CANCEL_MODEL_VERSION,
        )
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(req: SupportRequest) -> SupportResponse:
    t0 = time.perf_counter()
    try:
        res = ask_support(req.question)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        conf = float(res["guardrails"].get("top_dense_similarity", 0.0))
        monitor.record_prediction(
            endpoint="/support/ask",
            model_version=ASSISTANT_VERSION,
            prediction={"refused": res["refused"], "sources": res["sources"]},
            confidence=conf,
            latency_ms=latency_ms,
        )
        return SupportResponse(**res)
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
