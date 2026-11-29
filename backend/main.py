from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.applications import Starlette
from starlette.routing import Mount

from backend.service import ART, Observatory


@asynccontextmanager
async def lifespan(app):
    app.state.service = Observatory()
    yield


app = FastAPI(title="Credit Atlas", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.mount(
    "/artifacts",
    Starlette(routes=[Mount("/" + folder, StaticFiles(directory=ART / folder)) for folder in ("eda", "analysis")]),
)


class LoanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_name: str = "all"
    cost_ratio: float | None = Field(default=None, ge=1.0, le=50.0)
    features: dict[str, float | str | None] = Field(default_factory=dict)


@app.get("/api/health")
def health():
    s = app.state.service
    return {
        "preprocessor_loaded": True,
        "calibrated": True,
        "raw_schema_count": len(s.fields),
        "raw_feature_count": s.audit["raw_feature_count"],
        "processed_feature_count": len(s.pre.names_),
        "models": list(s.models),
        "ml_model_count": len(s.models) - 1,
        "reference_model": "dummy_baseline",
    }


@app.get("/api/overview")
def overview():
    return app.state.service.overview


@app.get("/api/models")
def models():
    return app.state.service.metrics


@app.get("/api/tuning")
def tuning():
    return app.state.service.tuning


@app.get("/api/analysis")
def analysis():
    return app.state.service.analysis


@app.get("/api/cost")
def cost():
    return app.state.service.cost


@app.get("/api/significance")
def significance():
    return app.state.service.significance


@app.get("/api/schema")
def schema():
    return app.state.service.schema


@app.get("/api/presets")
def presets():
    return app.state.service.presets


@app.post("/api/predict")
def predict(request: LoanRequest):
    return app.state.service.predict(request.model_name, request.features, cost_ratio=request.cost_ratio)
