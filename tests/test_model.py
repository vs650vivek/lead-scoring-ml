import json

import pytest
from fastapi.testclient import TestClient

from lead_scoring import api
from lead_scoring.data import generate_leads
from lead_scoring.evaluate import lift_table, precision_at_k
from lead_scoring.features import FEATURES, build_preprocessor
from lead_scoring.train import train


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    metrics = train(generate_leads(4000, seed=7), out, seed=7, cv_folds=3)
    return out, metrics


def test_generator_is_deterministic_and_realistic():
    a, b = generate_leads(2000, seed=1), generate_leads(2000, seed=1)
    assert a.equals(b)
    assert 0.03 < a["converted"].mean() < 0.2
    assert a["company_employees"].isna().any()  # contains missing values on purpose
    assert set(FEATURES) <= set(a.columns)


def test_preprocessor_handles_unseen_and_messy_categories():
    df = generate_leads(500, seed=3)
    prep = build_preprocessor().fit(df[FEATURES])
    unseen = df[FEATURES].head(3).copy()
    unseen["industry"] = ["space_mining", None, "  SAAS "]
    assert prep.transform(unseen).shape[0] == 3


def test_training_beats_random(artifacts):
    out, metrics = artifacts
    assert metrics["test"]["roc_auc"] > 0.72
    assert metrics["test"]["lift_top_decile"] > 2
    for f in ["model.joblib", "metrics.json", "lift_table.csv", "feature_importance.csv"]:
        assert (out / f).exists()
    assert json.loads((out / "metrics.json").read_text())["best_model"]


def test_lift_table_and_precision():
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    table = lift_table(y, s, bins=5)
    assert table.loc[0, "lift"] == 5.0
    assert table["cumulative_capture"].iloc[-1] == 1.0
    assert precision_at_k(y, s, 0.2) == 1.0


def test_api_scores_leads(artifacts, monkeypatch):
    out, _ = artifacts
    monkeypatch.setenv("MODEL_PATH", str(out / "model.joblib"))
    hot = {"lead_id": "hot", "lead_source": "referral", "industry": "saas",
           "job_level": "vp", "company_employees": 300, "email_clicks_30d": 6,
           "email_opens_30d": 10, "demo_requested": True, "days_since_last_activity": 1,
           "website_visits_30d": 9, "pages_per_visit": 5}
    cold = {"lead_id": "cold", "lead_source": "cold_outbound", "industry": "education",
            "job_level": "individual", "company_employees": 3, "email_verified": False,
            "days_since_last_activity": 110}

    with TestClient(api.app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        res = client.post("/score", json={"leads": [hot, cold]})
        assert res.status_code == 200
        scores = {r["lead_id"]: r for r in res.json()}
        assert scores["hot"]["probability"] > scores["cold"]["probability"]
        assert scores["hot"]["grade"] in {"A", "B"}
        assert scores["cold"]["grade"] == "D"

        assert client.post("/score", json={"leads": []}).status_code == 422


def test_api_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(api.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/score", json={"leads": [{}]}).status_code == 503
