"""FastAPI endpoint tests verifying out-of-the-box boot strictly from artifacts/."""
from time import perf_counter
from fastapi.testclient import TestClient

from backend.main import app


def test_backend_boots_fast_and_serves_endpoints():
    t0 = perf_counter()
    with TestClient(app) as client:
        assert perf_counter() - t0 < 5.0
        health = client.get("/api/health")
        assert health.status_code == 200
        h = health.json()
        assert h["calibrated"] is True and h["ml_model_count"] == 9

        presets = client.get("/api/presets")
        assert presets.status_code == 200 and len(presets.json()) == 4

        cost = client.get("/api/cost")
        assert cost.status_code == 200 and "policies_test" in cost.json()

        sig = client.get("/api/significance")
        assert sig.status_code == 200 and "model_cis" in sig.json()

        models = client.get("/api/models")
        assert models.status_code == 200
        m = models.json()
        assert m["catboost"]["metrics"]["tuned"]["brier_score"] < m["dummy_baseline"]["metrics"]["tuned"]["brier_score"]

        pred = client.post(
            "/api/predict",
            json={
                "model_name": "catboost",
                "cost_ratio": 10.0,
                "features": {"loan_amnt": 12000, "term": 36, "int_rate": 13.33, "emp_length": None},
            },
        )
        assert pred.status_code == 200
        out = pred.json()["catboost"]
        assert 0.0 < out["default_probability"] < 1.0
        assert out["decision"] in {"APPROVE", "DECLINE"}

        bad_field = client.post("/api/predict", json={"model_name": "catboost", "features": {"recoveries": 500}})
        assert bad_field.status_code == 422

        bad_val = client.post("/api/predict", json={"model_name": "catboost", "features": {"loan_amnt": "not_a_number"}})
        assert bad_val.status_code == 422
