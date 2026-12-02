"""FraudSense AI inference and review API.

Run:  uvicorn api.main:app --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, Info, generate_latest
from pydantic import BaseModel, Field

from fraudsense import __version__
from fraudsense.config import CHANNELS

from .service import MAX_BATCH_ROWS, FraudService, InputError
from .store import DECISIONS

# -- structured logging ------------------------------------------------------------------------
log = logging.getLogger("fraudsense")
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("%(message)s"))
log.addHandler(handler)
log.setLevel(logging.INFO)
log.propagate = False


def log_event(event: str, **fields) -> None:
    log.info(json.dumps({"ts": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"), "event": event, **fields}, default=str))


# -- Prometheus metrics ------------------------------------------------------------------------
REQUESTS = Counter("fraudsense_requests_total", "HTTP requests", ["endpoint", "method", "status"])
LATENCY = Histogram("fraudsense_request_latency_seconds", "Request latency", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
SCORED = Counter("fraudsense_scored_transactions_total", "Transactions scored", ["risk_level", "source"])
SCORES = Histogram("fraudsense_risk_probability", "Model fraud probability of scored transactions",
                   buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0))
DECIDED = Counter("fraudsense_review_decisions_total", "Human review decisions", ["decision"])
OPEN_ALERTS = Gauge("fraudsense_open_alerts", "Alerts waiting for review")
PSI = Gauge("fraudsense_feature_psi", "Population stability index vs training data", ["feature"])
MODEL_INFO = Info("fraudsense_model", "Model in service")

# -- rate limiting (per client IP, scoring endpoints only) -------------------------------------
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
_hits: dict[str, deque] = defaultdict(deque)


def check_rate(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    q, now = _hits[ip], time.monotonic()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, f"rate limit: {RATE_LIMIT} scoring requests per minute")
    q.append(now)


service: FraudService | None = None


def svc() -> FraudService:
    if service is None:
        raise HTTPException(503, "service is starting")
    return service


def refresh_gauges() -> None:
    s = svc()
    OPEN_ALERTS.set(s.store.counts()["alerts_by_status"].get("open", 0))


@asynccontextmanager
async def lifespan(_: FastAPI):
    global service
    t0 = time.perf_counter()
    service = FraudService()
    MODEL_INFO.info({"version": service.model.version, "medium_threshold": str(service.model.thresholds["medium"]),
                     "high_threshold": str(service.model.thresholds["high"])})
    refresh_gauges()
    log_event("startup", model_version=service.model.version, history_rows=len(service.history),
              seconds=round(time.perf_counter() - t0, 2))
    yield


app = FastAPI(
    title="FraudSense AI",
    version=__version__,
    description="Risk scoring, explanations and human review for **synthetic** corporate transactions. "
                "Not affiliated with or endorsed by any financial institution.",
    lifespan=lifespan,
)


@app.middleware("http")
async def observe(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log_event("error", request_id=request_id, path=request.url.path)
        raise
    elapsed = time.perf_counter() - t0
    route = request.scope.get("route")
    endpoint = getattr(route, "path", "unmatched")
    if endpoint != "/metrics":
        REQUESTS.labels(endpoint, request.method, str(response.status_code)).inc()
        LATENCY.labels(endpoint).observe(elapsed)
        log_event("request", request_id=request_id, method=request.method, endpoint=endpoint,
                  status=response.status_code, latency_ms=round(elapsed * 1000, 1))
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(InputError)
async def input_error(_: Request, exc: InputError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# -- schemas -----------------------------------------------------------------------------------
class TransactionIn(BaseModel):
    transaction_id: str | None = Field(None, max_length=40, description="Generated when omitted")
    timestamp: datetime = Field(..., examples=["2026-07-01T10:30:00"])
    customer_id: str = Field(..., max_length=20, examples=["CUST-00042"])
    amount_myr: float = Field(..., gt=0, le=50_000_000, examples=[185000])
    channel: Literal[CHANNELS] = Field(..., examples=["mobile_app"])  # type: ignore[valid-type]
    beneficiary_id: str = Field(..., max_length=20, examples=["BEN-NEW-001"])
    beneficiary_bank: str | None = Field(None, max_length=20)
    beneficiary_account_age_days: int | None = Field(None, ge=0, le=36_500,
                                                     description="Required when the beneficiary is not in history")
    customer_account_age_days: int | None = Field(None, ge=0, le=36_500,
                                                  description="Derived from history when omitted")


class Decision(BaseModel):
    decision: Literal[DECISIONS]  # type: ignore[valid-type]
    reviewer: str = Field(..., min_length=2, max_length=60)
    note: str = Field(..., min_length=3, max_length=1000)


# -- endpoints ---------------------------------------------------------------------------------
@app.get("/api/health")
def health():
    s = svc()
    return {"status": "ok", "version": __version__, "model_version": s.model.version, "history_rows": len(s.history)}


@app.get("/api/model")
def model_card():
    s = svc()
    m = s.metrics
    return {
        "meta": s.meta,
        "selected_model": m["selected_model"],
        "thresholds": m["thresholds"],
        "threshold_policy": m["threshold_policy"],
        "split": m["split"],
        "test": {k: m["test"][k] for k in ("pr_auc", "roc_auc", "brier", "at_medium", "at_high", "by_scenario")},
    }


@app.get("/api/model/metrics")
def model_metrics():
    return svc().metrics


@app.get("/api/model/experiments")
def experiments():
    return svc().experiments


@app.get("/api/overview")
def overview():
    return svc().overview()


@app.get("/api/transactions")
def transactions(level: Literal["Low", "Medium", "High", "any"] = "any", limit: int = Query(25, ge=1, le=200)):
    return svc().samples(None if level == "any" else level, limit)


@app.get("/api/transactions/{transaction_id}")
def transaction(transaction_id: str):
    t = svc().transaction(transaction_id)
    if t is None:
        raise HTTPException(404, "transaction not found")
    return t


def _record(result: dict, source: str) -> None:
    for r in result["results"]:
        SCORED.labels(r["risk_level"], source).inc()
        SCORES.observe(r["probability"])
    refresh_gauges()


@app.post("/api/score")
def score(tx: TransactionIn, request: Request):
    check_rate(request)
    record = tx.model_dump()
    record["transaction_id"] = record["transaction_id"] or f"TXN-API-{uuid.uuid4().hex[:10].upper()}"
    result = svc().score(pd.DataFrame([record]), source="api")
    _record(result, "api")
    out = result["results"][0]
    log_event("scored", source="api", transaction_id=out["transaction_id"], risk_level=out["risk_level"],
              risk_score=out["risk_score"], model_version=result["model_version"])
    return out | {"model_version": result["model_version"], "thresholds": svc().model.thresholds}


@app.post("/api/score/batch")
async def score_batch(request: Request, file: UploadFile = File(...)):
    check_rate(request)
    content = await file.read(2_000_001)
    if len(content) > 2_000_000:
        raise HTTPException(413, "CSV larger than 2 MB")
    s = svc()
    df = s.parse_csv(content)
    t0 = time.perf_counter()
    result = s.score(df, source="batch")
    _record(result, "batch")
    for f in s.drift()["features"]:
        PSI.labels(f["feature"]).set(f["psi"])
    log_event("scored", source="batch", rows=len(df), by_level=result["summary"]["by_level"],
              seconds=round(time.perf_counter() - t0, 2), model_version=result["model_version"])
    return result | {"max_rows": MAX_BATCH_ROWS}


@app.get("/api/reviews")
def reviews(status: Literal["open", "escalated", "confirmed_fraud", "false_positive", "all"] = "open",
            limit: int = Query(100, ge=1, le=500)):
    return svc().store.alerts(status, limit)


@app.post("/api/reviews/{alert_id}/decision")
def decide(alert_id: int, body: Decision):
    alert = svc().store.decide(alert_id, body.decision, body.reviewer, body.note)
    if alert is None:
        raise HTTPException(404, "alert not found")
    DECIDED.labels(body.decision).inc()
    refresh_gauges()
    log_event("review", alert_id=alert_id, decision=body.decision)
    return alert


@app.get("/api/monitoring")
def monitoring():
    s = svc()
    counts = s.store.counts()
    drift = s.drift()
    for f in drift["features"]:
        PSI.labels(f["feature"]).set(f["psi"])
    status = counts["alerts_by_status"]
    reviewed = status.get("confirmed_fraud", 0) + status.get("false_positive", 0)
    return {
        "model_version": s.model.version,
        "scored": counts,
        "review_precision": round(status.get("confirmed_fraud", 0) / reviewed, 3) if reviewed else None,
        "reviewed": reviewed,
        "drift": drift,
        "requests": _request_summary(),
    }


def _request_summary() -> list[dict]:
    rows: dict[str, dict] = {}
    for metric in REQUESTS.collect():
        for sample in metric.samples:
            if sample.name.endswith("_total"):
                ep = sample.labels["endpoint"]
                r = rows.setdefault(ep, {"endpoint": ep, "requests": 0, "errors": 0})
                r["requests"] += int(sample.value)
                if sample.labels["status"].startswith(("4", "5")):
                    r["errors"] += int(sample.value)
    for metric in LATENCY.collect():
        sums = {s.labels["endpoint"]: s.value for s in metric.samples if s.name.endswith("_sum")}
        cnts = {s.labels["endpoint"]: s.value for s in metric.samples if s.name.endswith("_count")}
        for ep, r in rows.items():
            if cnts.get(ep):
                r["mean_latency_ms"] = round(1000 * sums[ep] / cnts[ep], 1)
    return sorted(rows.values(), key=lambda r: -r["requests"])


@app.get("/api/audit")
def audit(limit: int = Query(100, ge=1, le=500)):
    return svc().store.audit_entries(limit)


@app.post("/api/reset")
def reset():
    created = svc().reset()
    refresh_gauges()
    return {"status": "reset", "alerts_seeded": created}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
