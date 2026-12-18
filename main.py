"""FastAPI serving application for Zomato Order Intelligence Platform (Part E)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from app.assistant import (
    ALLOWED_TICKET_LABELS,
    BM25Retriever,
    CHROMA_DIR,
    CROSS_ENCODER_NAME,
    EMBED_MODEL_NAME,
    RAG_CONFIG_PATH,
    REFUSAL_TEXT,
    answer as assistant_answer,
    get_similarity_threshold,
)
from app.ui import render_home_page
from guardrails.input_guard import run_input_guard
from mlops.monitoring import MonitoringTracker
from src.features import ALL_MODEL_FEATURES

ETA_MODEL_PATH = Path("models/eta_pipeline.joblib")
CANCEL_MODEL_PATH = Path("models/cancel_pipeline.joblib")
CANCEL_THRESHOLD_PATH = Path("models/cancel_threshold.json")

ETA_MODEL_VERSION = "eta-lasso-v1.0.0"
CANCEL_MODEL_VERSION = "cancel-xgb-v1.0.0"
ASSISTANT_VERSION = "support-rag-v1.0.0"


class OrderPredictionRequest(BaseModel):
    """Order-time input payload validated before model inference."""

    restaurant_id: int = Field(..., ge=1, description="Restaurant identifier")
    order_ts: str = Field(..., min_length=10, description="Order timestamp (YYYY-MM-DD HH:MM)")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, description="Number of items in basket (>= 1)")
    order_value_inr: float = Field(..., gt=0.0, description="Order value in INR (> 0)")
    distance_km: float = Field(..., gt=0.0, description="Restaurant-to-customer distance in km (> 0)")
    rider_load: float = Field(..., ge=0.0, description="Active orders on rider pool (>= 0)")
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1, description="Promo indicator (0 or 1)")


class SupportAskRequest(BaseModel):
    """Customer support policy question payload."""

    question: str = Field(..., min_length=1, max_length=1000)
    allow_general: bool = Field(
        default=False,
        description="When true, enables conversational AI synthesis across policies, triage, and general queries.",
    )


def _request_to_df(payload: OrderPredictionRequest) -> pd.DataFrame:
    """Convert validated Pydantic request into a single-row DataFrame for build_features."""
    return pd.DataFrame([payload.model_dump()])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load frozen pipelines, threshold, and assistant resources once at start-up."""
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    with open(CANCEL_THRESHOLD_PATH, "r", encoding="utf-8") as f:
        cancel_meta = json.load(f)
    app.state.cancel_threshold = float(cancel_meta["threshold"])
    app.state.cancel_model_name = str(cancel_meta.get("model", "XGBoost"))
    app.state.eta_model_name = type(app.state.eta_pipeline.named_steps["model"]).__name__
    app.state.tracker = MonitoringTracker()
    try:
        app.state.bm25_retriever = BM25Retriever()
    except Exception:
        app.state.bm25_retriever = None
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    description="Delivery ETA, Cancellation Risk, and Guardrailed Policy Support Assistant.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    tracker: MonitoringTracker | None = getattr(request.app.state, "tracker", None)
    if tracker is not None:
        tracker.record_error()
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    return HTMLResponse(content=render_home_page(), status_code=200)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info(request: Request) -> dict[str, Any]:
    rag_cfg = {}
    if RAG_CONFIG_PATH.exists():
        with open(RAG_CONFIG_PATH, "r", encoding="utf-8") as f:
            rag_cfg = json.load(f)
    return {
        "models": {
            "eta": {
                "estimator": getattr(request.app.state, "eta_model_name", "Lasso"),
                "version": ETA_MODEL_VERSION,
                "artifact": str(ETA_MODEL_PATH),
                "features": ALL_MODEL_FEATURES,
            },
            "cancel_risk": {
                "estimator": getattr(request.app.state, "cancel_model_name", "XGBClassifier"),
                "version": CANCEL_MODEL_VERSION,
                "artifact": str(CANCEL_MODEL_PATH),
                "threshold": getattr(request.app.state, "cancel_threshold", 0.60),
                "features": ALL_MODEL_FEATURES,
            },
            "support_assistant": {
                "version": ASSISTANT_VERSION,
                "embed_model": EMBED_MODEL_NAME,
                "reranker_model": CROSS_ENCODER_NAME,
                "similarity_threshold": get_similarity_threshold(),
                "retrieval_strategy": rag_cfg.get("best_strategy", "rerank"),
                "ticket_labels": list(ALLOWED_TICKET_LABELS),
            },
        }
    }


@app.post("/predict/eta")
def predict_eta(payload: OrderPredictionRequest, request: Request) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = _request_to_df(payload)
    eta_pred = float(request.app.state.eta_pipeline.predict(df)[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    request.app.state.tracker.record_prediction(
        endpoint="/predict/eta",
        model_version=ETA_MODEL_VERSION,
        prediction=round(eta_pred, 4),
        confidence=1.0,
        latency_ms=latency_ms,
    )
    return {
        "eta_minutes": eta_pred,
        "model_version": ETA_MODEL_VERSION,
    }


@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: OrderPredictionRequest, request: Request) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = _request_to_df(payload)
    prob = float(request.app.state.cancel_pipeline.predict_proba(df)[0, 1])
    thr = float(request.app.state.cancel_threshold)
    flag = bool(prob >= thr)
    confidence = float(max(prob, 1.0 - prob))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    request.app.state.tracker.record_prediction(
        endpoint="/predict/cancel-risk",
        model_version=CANCEL_MODEL_VERSION,
        prediction={"probability": round(prob, 6), "flag": flag},
        confidence=confidence,
        latency_ms=latency_ms,
        cancel_flag=flag,
    )
    return {
        "cancel_probability": prob,
        "flag": flag,
        "threshold": thr,
        "model_version": CANCEL_MODEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(payload: SupportAskRequest, request: Request) -> dict[str, Any]:
    t0 = time.perf_counter()
    guard_in = run_input_guard(payload.question)
    if not guard_in["allowed"]:
        result = {
            "answer": guard_in["refusal_message"],
            "refused": True,
            "sources": [],
            "guardrails": {
                "input_guard": f"blocked ({guard_in['reason']})",
                "threshold_guard": "skipped",
                "output_guard": "clean",
            },
        }
        conf = 1.0
    else:
        rag_cfg_strategy = "rerank"
        if RAG_CONFIG_PATH.exists():
            with open(RAG_CONFIG_PATH, "r", encoding="utf-8") as f:
                rag_cfg_strategy = str(json.load(f).get("best_strategy", "rerank"))
        try:
            if not CHROMA_DIR.exists():
                raise FileNotFoundError("Chroma store directory not built.")
            res = assistant_answer(
                payload.question,
                strategy=rag_cfg_strategy,
                bm25_retriever=getattr(request.app.state, "bm25_retriever", None),
                allow_general=payload.allow_general,
            )
            result = {
                "answer": res["answer"],
                "refused": bool(res["refused"]),
                "sources": list(res["sources"]),
                "guardrails": dict(res["guardrails"]),
            }
            conf = float(res.get("top_dense_similarity", 0.0))
        except Exception as exc:
            result = {
                "answer": REFUSAL_TEXT,
                "refused": True,
                "sources": [],
                "guardrails": {
                    "input_guard": "allowed",
                    "threshold_guard": f"refused (index_or_model_unavailable: {type(exc).__name__})",
                    "output_guard": "clean",
                },
            }
            conf = 0.0

    latency_ms = (time.perf_counter() - t0) * 1000.0
    request.app.state.tracker.record_prediction(
        endpoint="/support/ask",
        model_version=ASSISTANT_VERSION,
        prediction={"refused": result["refused"], "sources": result["sources"]},
        confidence=conf,
        latency_ms=latency_ms,
    )
    return result
