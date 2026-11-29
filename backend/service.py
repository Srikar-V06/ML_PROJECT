"""Load static artifacts cleanly and serve calibrated credit risk scores with zero runtime data/ dependency."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException

from src.models.common import ALL_KEYS, BASELINE, METRICS, MODELS, ROOT

ART = ROOT / "artifacts"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_raw_and_calibrated(model, X) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "predict_proba_raw"):
        raw = np.asarray(model.predict_proba_raw(X), dtype=float)
        cal = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
        return raw, cal
    if hasattr(model, "booster_"):
        p = np.asarray(model.booster_.predict(X, num_threads=4), dtype=float)
        return p, p
    p = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return p, p


def _load_artifact_model(key: str):
    cal_path = MODELS / f"{key}_calibrated.joblib"
    if cal_path.is_file():
        return joblib.load(cal_path)
    raw_path = MODELS / f"{key}.joblib"
    if raw_path.is_file():
        return joblib.load(raw_path)
    raise FileNotFoundError(f"Missing model artifact for {key} in {MODELS}")


class Observatory:
    def __init__(self):
        self.pre = joblib.load(MODELS / "preprocessor.joblib")
        self.models = {k: _load_artifact_model(k) for k in ALL_KEYS}
        self.audit = read(METRICS / "preprocessing_summary.json")
        self.tuning = read(METRICS / "tuning_summary.json")
        visuals = read(ART / "analysis/prediction_visuals.json")
        efficiency = read(ART / "analysis/efficiency_analysis.json")
        # Refresh scalar metrics from latest model JSONs so calibrated metrics stay current even before analysis re-runs
        self.metrics = {}
        for k, v in visuals["models"].items():
            model_json = METRICS / f"{k}.json"
            latest_metrics = read(model_json)["metrics"] if model_json.is_file() else v["metrics"]
            self.metrics[k] = {**v, "metrics": latest_metrics, "efficiency": efficiency["models"][k]}
        ref = read(METRICS / f"{BASELINE}.json")
        self.tuning = {k: {**v, "is_baseline": False} for k, v in self.tuning.items()}
        self.tuning[BASELINE] = {"is_baseline": True, "tuning_status": ref["tuning_status"]}
        studies = read(ART / "analysis/ablation_studies.json")
        report = (ROOT / "docs/ANALYSIS_REPORT.md").read_text(encoding="utf-8")
        insights = [
            line.replace("**", "")
            for line in report.splitlines()
            if line.startswith(("Removing explicit missingness", "The 95% budget", "**Production candidate"))
        ]
        self.analysis = {**studies, "efficiency": efficiency, "insights": insights}
        self.overview = {
            "audit": self.audit,
            "test_default_rate": visuals["default_rate"],
            "excluded_fields": ["id", "member_id", "issue_d", "target"],
            "eda": read(ART / "eda/eda_summary.json"),
        }

        schema_payload = read(ART / "schema.json")
        self.fields = schema_payload["fields"]
        self.defaults = schema_payload["defaults"]
        self.schema = {
            "primary_features": schema_payload["primary_features"],
            "advanced_features": schema_payload["advanced_features"],
        }
        self.presets = read(ART / "presets.json")

        cost_path = METRICS / "cost_analysis.json"
        sig_path = METRICS / "significance_tests.json"
        self.cost = read(cost_path) if cost_path.is_file() else {}
        self.significance = read(sig_path) if sig_path.is_file() else {}

    def predict(self, model_name: str, features: dict, cost_ratio: float | None = None) -> dict:
        if model_name != "all" and model_name not in self.models:
            raise HTTPException(422, "Unknown model")
        if features.keys() - self.fields.keys():
            raise HTTPException(422, "Unknown input fields: " + ", ".join(sorted(features.keys() - self.fields.keys())))
        values = self.defaults.copy()
        for k, v in features.items():
            if v is None or (isinstance(v, str) and not v.strip()):
                values[k] = None
            elif self.fields[k]["dtype"] == "number":
                try:
                    number = float(v)
                    if not np.isfinite(number) or isinstance(v, bool):
                        raise ValueError
                except (ValueError, TypeError, OverflowError):
                    raise HTTPException(422, f"{k} must be a finite number")
                values[k] = number
            elif isinstance(v, str):
                values[k] = v.strip()
            else:
                raise HTTPException(422, f"{k} must be text or null")

        changed = [k for k, v in values.items() if v != self.defaults[k]]
        rows = [values] + [{**values, k: self.defaults[k]} for k in changed]
        frame = pd.DataFrame(rows, columns=self.pre.columns_)
        for k in self.pre.numeric_:
            frame[k] = pd.to_numeric(frame[k])
        X = self.pre.transform(frame)
        flags = [k + "_is_missing" for k in self.pre.missing_ if values[k] is None]

        result = {}
        for k in self.models if model_name == "all" else (model_name,):
            model = self.models[k]
            start = perf_counter()
            raw_probs, cal_probs = score_raw_and_calibrated(model, X)
            latency = (perf_counter() - start) * 1000.0
            prob = float(cal_probs[0])
            raw_prob = float(raw_probs[0])
            effects = prob - cal_probs[1:] if changed and k != BASELINE else []
            drivers = sorted(
                (
                    {"feature": c, "delta_probability": float(d)}
                    for c, d in zip(changed, effects)
                    if abs(d) > 1e-8
                ),
                key=lambda v: abs(v["delta_probability"]),
                reverse=True,
            )[:5]
            threshold = float(self.metrics[k]["metrics"]["tuned"]["threshold"])
            if cost_ratio is not None:
                threshold = 1.0 / (1.0 + float(cost_ratio))
            result[k] = dict(
                is_baseline=(k == BASELINE),
                default_probability=prob,
                raw_probability=raw_prob,
                prediction=int(prob >= threshold),
                decision="DECLINE" if prob >= threshold else "APPROVE",
                threshold=threshold,
                risk_tier="High" if prob >= threshold else "Low" if prob < threshold / 2 else "Medium",
                inference_ms=latency,
                missing_flags_triggered=[] if k == BASELINE else flags,
                top_drivers=drivers,
            )
        return result
