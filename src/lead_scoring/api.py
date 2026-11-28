"""FastAPI service that scores leads in real time.

    MODEL_PATH=artifacts/model.joblib uvicorn lead_scoring.api:app --reload
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Grade thresholds on calibrated conversion probability
GRADES = [(0.30, "A"), (0.15, "B"), (0.07, "C"), (0.0, "D")]

state: dict = {}


class Lead(BaseModel):
    lead_id: str | None = None
    lead_source: str | None = Field(None, examples=["referral"])
    industry: str | None = Field(None, examples=["saas"])
    country: str | None = Field(None, examples=["IN"])
    job_level: str | None = Field(None, examples=["director"])
    company_employees: float | None = Field(None, ge=1, examples=[250])
    email_verified: bool = True
    website_visits_30d: int = Field(0, ge=0)
    pages_per_visit: float | None = Field(None, ge=0)
    email_opens_30d: int = Field(0, ge=0)
    email_clicks_30d: int = Field(0, ge=0)
    demo_requested: bool = False
    days_since_last_activity: int = Field(30, ge=0)


class Score(BaseModel):
    lead_id: str | None
    probability: float
    grade: str


class ScoreRequest(BaseModel):
    leads: list[Lead] = Field(..., min_length=1, max_length=1000)


def grade(p: float) -> str:
    return next(g for threshold, g in GRADES if p >= threshold)


def load_model(path: str | Path) -> dict:
    bundle = joblib.load(path)
    if not {"model", "features"} <= set(bundle):
        raise ValueError(f"{path} is not a lead scoring model bundle")
    return bundle


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("MODEL_PATH", "artifacts/model.joblib")
    if Path(path).exists():
        state["bundle"] = load_model(path)
    yield
    state.clear()


app = FastAPI(title="Lead Scoring API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    bundle = state.get("bundle")
    return {"status": "ok", "model_loaded": bundle is not None,
            "model_version": bundle.get("version") if bundle else None}


@app.post("/score", response_model=list[Score])
def score(req: ScoreRequest) -> list[Score]:
    bundle = state.get("bundle")
    if bundle is None:
        raise HTTPException(503, "Model not loaded. Train first: python -m lead_scoring.train")
    df = pd.DataFrame([lead.model_dump() for lead in req.leads])
    probs = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    return [
        Score(lead_id=lead.lead_id, probability=round(float(p), 4), grade=grade(p))
        for lead, p in zip(req.leads, probs, strict=True)
    ]
