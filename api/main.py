"""
api/main.py
-----------
User Story: Backend-Database Integration (PostgreSQL + FastAPI)
Purpose   : FastAPI backend exposing REST endpoints for the
            Rain Drop Volume Prediction system.

Endpoints
---------
GET    /                           – Health check / project info
GET    /health                     – Liveness probe
GET    /health/database            – PostgreSQL connectivity & latency probe
POST   /predict                    – Predict Volume_mm3 (formula + XGBoost) with DB audit log
POST   /predict/volume             – Predict Volume_mm3 comparing formula, XGBoost & PyTorch NN
POST   /predict/batch              – Batch prediction (list of samples)
GET    /predictions/history        – Paginated, date-filtered prediction audit history
POST   /observations               – Create a raindrop observation record
GET    /observations               – Paginated & filtered raindrop observation listing
GET    /observations/{id}          – Retrieve single raindrop observation by ID
PATCH  /observations/{id}          – Partially update mutable observation fields
DELETE /observations/{id}          – Delete a raindrop observation record
GET    /models/info                – Loaded model metadata
POST   /validate                   – Validate a dataset row (data quality check)
GET    /dataset/stats              – Summary statistics of the loaded dataset sample

Run locally:
    uvicorn api.main:app --reload --port 8000

Or from the project root:
    python -m uvicorn api.main:app --reload --port 8000

Interactive docs: http://localhost:8000/docs
"""

from __future__ import annotations

import datetime
import logging
import math
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generator, Optional

from fastapi import Depends, FastAPI, HTTPException, Path as ApiPath, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

try:
    from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
    from sqlalchemy.orm import Session
    _HAS_SQLALCHEMY = True
except ImportError:
    IntegrityError = Exception  # type: ignore[assignment,misc]
    OperationalError = Exception  # type: ignore[assignment,misc]
    SQLAlchemyError = Exception  # type: ignore[assignment,misc]
    Session = Any  # type: ignore[assignment,misc]
    _HAS_SQLALCHEMY = False

logger = logging.getLogger("api.main")

# ── Optional data / ML dependencies (lazy so server starts without them) ──
try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    pd = None  # type: ignore[assignment]
    _HAS_PANDAS = False

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    xgb = None  # type: ignore[assignment]
    _HAS_XGB = False

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False

if TYPE_CHECKING:
    import numpy as np  # noqa: F811
    import pandas as pd  # noqa: F811
    import torch  # noqa: F811
    import torch.nn as nn  # noqa: F811
    import xgboost as xgb  # noqa: F811

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------

API_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = API_DIR.parent

MODEL_DIR = PROJECT_ROOT / "models"
XGB_MODEL_PATH = MODEL_DIR / "xgboost_volume_predictor.json"
NN_MODEL_PATH = MODEL_DIR / "pytorch_raindrop_net.pt"

DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "raindrop_volume_deduplicated.csv",
    PROJECT_ROOT / "data" / "raindrop_volume_working.csv",
    PROJECT_ROOT / "data" / "raindrop_volume_dataset.csv",
    PROJECT_ROOT
    / "raindrop_volume_processed"
    / "raindrop_volume_clean.csv",
    PROJECT_ROOT
    / "raindrop_volume_processed"
    / "raindrop_volume_deduplicated.csv",
]

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = ["Diameter_mm", "Velocity_m_s"]
HIDDEN_DIMS = [64, 64, 32]
STARTUP_TIME = time.time()


# ---------------------------------------------------------------------------
# PYTORCH MODEL DEFINITION
# ---------------------------------------------------------------------------

_NetBase: Any = nn.Module if _HAS_TORCH else object

class RaindropNet(_NetBase):  # type: ignore[misc,valid-type]
    """Fully-connected regression network (must match train_models.py)."""

    def __init__(self, input_dim: int, hidden_dims: list[int]) -> None:
        super().__init__()
        layers: list = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# MODEL / SCALER CACHE
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_xgb():
    if not _HAS_XGB:
        logger.warning("XGBoost package is not installed.")
        return None
    if not XGB_MODEL_PATH.exists():
        logger.warning("XGBoost model file not found at: %s", XGB_MODEL_PATH)
        return None
    try:
        model = xgb.XGBRegressor()
        model.load_model(str(XGB_MODEL_PATH))
        return model
    except Exception as exc:
        logger.error("Failed to load XGBoost model from %s: %s", XGB_MODEL_PATH, exc)
        return None


@lru_cache(maxsize=1)
def _load_nn():
    if not _HAS_TORCH:
        return None
    if not NN_MODEL_PATH.exists():
        return None
    net = RaindropNet(input_dim=2, hidden_dims=HIDDEN_DIMS)
    net.load_state_dict(
        torch.load(str(NN_MODEL_PATH), map_location="cpu", weights_only=True)
    )
    net.eval()
    return net


@lru_cache(maxsize=1)
def _load_scaler():
    """Fit a StandardScaler on a small sample — only used for the NN."""
    if not _HAS_NUMPY or not _HAS_PANDAS:
        return None
    try:
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return None

    data_path = next(
        (p for p in DATA_CANDIDATES if p.exists()), None
    )
    if data_path is None:
        return None

    df = pd.read_csv(data_path, usecols=FEATURE_COLUMNS, nrows=30_000)
    df = df.dropna()
    df = df[(df > 0).all(axis=1)]
    scaler = StandardScaler()
    scaler.fit(df[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
    return scaler


@lru_cache(maxsize=1)
def _dataset_stats() -> dict:
    if not _HAS_PANDAS:
        return {}
    data_path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if data_path is None:
        return {}

    df = pd.read_csv(
        data_path,
        usecols=["Diameter_mm", "Velocity_m_s", "Volume_mm3"],
        nrows=30_000,
    )
    df = df.dropna()
    df = df[(df > 0).all(axis=1)]

    stats: dict = {}
    for col in ["Diameter_mm", "Velocity_m_s", "Volume_mm3"]:
        stats[col] = {
            "count": int(df[col].count()),
            "mean": round(float(df[col].mean()), 6),
            "std": round(float(df[col].std()), 6),
            "min": round(float(df[col].min()), 6),
            "max": round(float(df[col].max()), 6),
            "q25": round(float(df[col].quantile(0.25)), 6),
            "median": round(float(df[col].median()), 6),
            "q75": round(float(df[col].quantile(0.75)), 6),
        }
    return stats


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _spherical_volume(diameter_mm: float) -> float:
    return (math.pi / 6.0) * diameter_mm ** 3


def _predict_xgb(diameter: float, velocity: float) -> Optional[float]:
    if not _HAS_NUMPY:
        return None
    model = _load_xgb()
    if model is None:
        return None
    try:
        X = np.array([[diameter, velocity]], dtype=np.float64)
        return float(model.predict(X)[0])
    except Exception as exc:
        logger.error("XGBoost prediction inference failed: %s", exc)
        return None


def _predict_nn(diameter: float, velocity: float) -> Optional[float]:
    if not _HAS_NUMPY or not _HAS_TORCH:
        return None
    net = _load_nn()
    scaler = _load_scaler()
    if net is None or scaler is None:
        return None
    X = np.array([[diameter, velocity]], dtype=np.float64)
    X_scaled = scaler.transform(X).astype(np.float32)
    X_t = torch.tensor(X_scaled)
    with torch.no_grad():
        return float(net(X_t).item())


# ---------------------------------------------------------------------------
# PYDANTIC SCHEMAS
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """Input payload for POST /predict."""

    diameter_mm: float = Field(
        ...,
        gt=0.0,
        le=15.0,
        description="Raindrop diameter in millimetres (must be > 0 and <= 15 mm)",
        json_schema_extra={"example": 1.25},
    )
    velocity_m_s: float = Field(
        ...,
        gt=0.0,
        le=25.0,
        description="Raindrop terminal velocity in metres per second (must be > 0 and <= 25 m/s)",
        json_schema_extra={"example": 4.10},
    )


class PredictResponse(BaseModel):
    """Output response for POST /predict."""

    request_id: Optional[int] = Field(
        default=None,
        description="Database audit log ID if persisted; None if database is offline or unpersisted",
    )
    diameter_mm: float = Field(description="Raindrop diameter in millimetres")
    velocity_m_s: float = Field(description="Raindrop velocity in metres per second")
    inputs: dict[str, float] = Field(
        description="Input feature values dictionary",
    )
    formula_volume_mm3: float = Field(
        description="Theoretical volume calculated using the spherical formula V = (π/6) × d³",
    )
    predicted_volume_mm3: Optional[float] = Field(
        default=None,
        description="Volume predicted by the trained XGBoost model",
    )
    xgb_volume_mm3: Optional[float] = Field(
        default=None,
        description="Alias for predicted_volume_mm3",
    )
    latency_ms: float = Field(
        description="Total inference and processing latency in milliseconds",
    )
    status: str = Field(
        description="Prediction status ('success' or 'model_unavailable')",
    )
    database_audit: str = Field(
        description="Audit persistence status ('persisted' or 'skipped (database unavailable)')",
    )


class RaindropSample(BaseModel):
    diameter_mm: float = Field(
        ..., gt=0, description="Raindrop diameter in millimetres (must be > 0)"
    )
    velocity_m_s: float = Field(
        ..., gt=0, description="Raindrop velocity in metres per second (must be > 0)"
    )

    @model_validator(mode="after")
    def check_physical_bounds(self) -> "RaindropSample":
        if self.diameter_mm > 10.0:
            raise ValueError(
                "diameter_mm exceeds typical raindrop range (> 10 mm)."
            )
        if self.velocity_m_s > 20.0:
            raise ValueError(
                "velocity_m_s exceeds typical raindrop range (> 20 m/s)."
            )
        return self


class PredictionResponse(BaseModel):
    diameter_mm: float
    velocity_m_s: float
    volume_formula_mm3: float = Field(
        description="Volume computed from the spherical-drop formula V=(π/6)×d³"
    )
    volume_xgboost_mm3: Optional[float] = Field(
        default=None, description="Volume predicted by the XGBoost model"
    )
    volume_pytorch_mm3: Optional[float] = Field(
        default=None, description="Volume predicted by the PyTorch neural network"
    )
    models_available: list[str]


class BatchRequest(BaseModel):
    samples: list[RaindropSample] = Field(
        ..., min_length=1, max_length=1000,
        description="List of raindrop samples (max 1000)"
    )


class BatchPredictionItem(BaseModel):
    diameter_mm: float
    velocity_m_s: float
    volume_formula_mm3: float
    volume_xgboost_mm3: Optional[float]
    volume_pytorch_mm3: Optional[float]


class BatchResponse(BaseModel):
    count: int
    predictions: list[BatchPredictionItem]


class ValidationRequest(BaseModel):
    diameter_mm: Optional[float] = None
    velocity_m_s: Optional[float] = None
    volume_mm3: Optional[float] = None
    condition: Optional[str] = None
    source_file: Optional[str] = None


class ValidationResponse(BaseModel):
    is_valid: bool
    issues: list[str]
    formula_volume_mm3: Optional[float]
    volume_error_mm3: Optional[float]


def _normalize_naive_utc(dt: datetime.datetime) -> datetime.datetime:
    """Convert aware timestamps to naive UTC to match TIMESTAMP WITHOUT TIME ZONE."""
    if dt.tzinfo is not None:
        return dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt


def _normalize_stripped_text(val: str, field_name: str) -> str:
    """Strip surrounding whitespace and reject blank strings."""
    cleaned = val.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace only.")
    return cleaned


def _validate_finite_float(val: float, field_name: str) -> float:
    """Reject NaN and Infinity floating-point inputs."""
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be a finite number.")
    return val


class ObservationCreate(BaseModel):
    """Request payload for POST /observations."""

    observed_at: datetime.datetime = Field(
        ...,
        description="Observation timestamp (ISO 8601; timezone-aware timestamps are normalized to UTC)",
        json_schema_extra={"example": "2026-12-05T10:15:30"},
    )
    station_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Existing monitoring station ID (foreign key to stations.station_id)",
        json_schema_extra={"example": "RD1_Foliated_Cedar"},
    )
    diameter_mm: float = Field(
        ...,
        gt=0.0,
        le=15.0,
        description="Raindrop diameter in millimetres (0 < d <= 15.0)",
        json_schema_extra={"example": 1.35},
    )
    velocity_m_s: float = Field(
        ...,
        gt=0.0,
        le=25.0,
        description="Raindrop fall velocity in m/s (0 < v <= 25.0)",
        json_schema_extra={"example": 4.25},
    )
    volume_mm3: float = Field(
        ...,
        gt=0.0,
        description="Raindrop volume in mm³ (must be > 0)",
        json_schema_extra={"example": 1.28825},
    )
    condition: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Canopy/experimental weather condition label",
        json_schema_extra={"example": "Foliated_Cedar1a_015"},
    )
    source_file: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Origin disdrometer CSV filename",
        json_schema_extra={"example": "RD1_EachDrop.csv"},
    )

    @field_validator("station_id", "condition", "source_file")
    @classmethod
    def check_non_empty_text(cls, v: str, info) -> str:
        return _normalize_stripped_text(v, info.field_name)

    @field_validator("diameter_mm", "velocity_m_s", "volume_mm3")
    @classmethod
    def check_finite_measurements(cls, v: float, info) -> float:
        return _validate_finite_float(v, info.field_name)


class ObservationUpdate(BaseModel):
    """
    Request payload for PATCH /observations/{observation_id}.
    Note: observation_id and observed_at are kept immutable because
    (observed_at, observation_id) defines the composite primary key in schema.sql.
    """

    station_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    diameter_mm: Optional[float] = Field(default=None, gt=0.0, le=15.0)
    velocity_m_s: Optional[float] = Field(default=None, gt=0.0, le=25.0)
    volume_mm3: Optional[float] = Field(default=None, gt=0.0)
    condition: Optional[str] = Field(default=None, min_length=1, max_length=64)
    source_file: Optional[str] = Field(default=None, min_length=1, max_length=128)

    @field_validator("station_id", "condition", "source_file")
    @classmethod
    def check_optional_non_empty_text(cls, v: Optional[str], info) -> Optional[str]:
        if v is None:
            return None
        return _normalize_stripped_text(v, info.field_name)

    @field_validator("diameter_mm", "velocity_m_s", "volume_mm3")
    @classmethod
    def check_optional_finite_measurements(cls, v: Optional[float], info) -> Optional[float]:
        if v is None:
            return None
        return _validate_finite_float(v, info.field_name)

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> "ObservationUpdate":
        if all(
            getattr(self, field) is None
            for field in (
                "station_id",
                "diameter_mm",
                "velocity_m_s",
                "volume_mm3",
                "condition",
                "source_file",
            )
        ):
            raise ValueError("At least one updatable field must be provided.")
        return self


class ObservationResponse(BaseModel):
    """Serialized raindrop observation record."""

    model_config = ConfigDict(from_attributes=True)

    observation_id: int
    observed_at: datetime.datetime
    station_id: str
    diameter_mm: float
    velocity_m_s: float
    volume_mm3: float
    condition: str
    source_file: str


class ObservationListResponse(BaseModel):
    """Paginated raindrop observation query result."""

    total: int
    limit: int
    offset: int
    items: list[ObservationResponse]


class ObservationDeleteResponse(BaseModel):
    """Confirmation payload after deleting an observation."""

    status: str
    observation_id: int
    message: str


class PredictionHistoryItem(BaseModel):
    """Public audit log entry (omits internal client IP metadata)."""

    model_config = ConfigDict(from_attributes=True)

    request_id: int
    requested_at: Optional[datetime.datetime] = None
    input_diameter_mm: float
    input_velocity_m_s: float
    formula_volume_mm3: float
    xgb_volume_mm3: Optional[float] = None
    nn_volume_mm3: Optional[float] = None
    cluster_assigned: Optional[int] = None
    latency_ms: Optional[float] = None


class PredictionHistoryResponse(BaseModel):
    """Paginated prediction audit history response."""

    total: int
    limit: int
    offset: int
    items: list[PredictionHistoryItem]


# ---------------------------------------------------------------------------
# APP
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Rain Drop Volume Prediction API",
    description=(
        "REST API for the Rain Drop Volume Prediction Using AI project "
        "(SKIT-DS-2023-2027-020). Provides volume prediction endpoints "
        "backed by XGBoost and a PyTorch neural network."
    ),
    version="1.0.0",
    contact={
        "name": "SKIT DS Team",
        "url": "https://github.com/Yashwasi/SKIT-DS-2023-2027-020",
    },
    license_info={"name": "MIT"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(_request: Request, exc: SQLAlchemyError):
    """Prevent SQLAlchemy / database internals or credentials from leaking in HTTP errors."""
    logger.warning("Database error handled safely (%s)", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Database service error. Please try again later."},
    )


def get_db_session() -> Generator[Session, None, None]:
    """
    FastAPI dependency providing a safe, request-scoped SQLAlchemy session.
    Raises HTTP 503 without leaking credentials when PostgreSQL is unavailable.
    """
    try:
        from database.config import db_config
        from database.connection import get_session_factory, probe_tcp_port
    except ImportError as exc:
        logger.warning("Database module import failure: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database module is unavailable.",
        )

    tcp_ok, _ = probe_tcp_port(db_config.host, db_config.port, timeout_sec=0.5)
    if not tcp_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is currently unavailable.",
        )

    factory = get_session_factory()
    if factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is currently unavailable.",
        )

    session = factory()
    try:
        yield session
    finally:
        session.close()


def _raise_for_db_error(db: Session, exc: Exception, context: str) -> None:
    """Roll back a failed database transaction and raise a safe HTTP error."""
    try:
        db.rollback()
    except Exception:
        pass

    if isinstance(exc, IntegrityError):
        logger.warning("Database integrity error during %s (%s)", context, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Database constraint violation: verify referenced station and measurement bounds.",
        )

    logger.warning("Database operation failed during %s (%s)", context, type(exc).__name__)
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Database service is currently unavailable.",
    )


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------

@app.get("/", tags=["Info"])
async def root():
    """Project overview and API status."""
    return {
        "project": "Rain Drop Volume Prediction Using AI",
        "team": "SKIT-DS-2023-2027-020",
        "version": "1.0.0",
        "status": "running",
        "uptime_seconds": round(time.time() - STARTUP_TIME, 1),
        "docs_url": "/docs",
    }


@app.get("/health", tags=["Info"])
async def health():
    """Liveness probe for deployment / Docker health checks."""
    return {"status": "ok", "timestamp": time.time()}


@app.get("/health/database", tags=["Database"])
async def database_health():
    """
    Check connectivity, query latency, and TimescaleDB extension status.
    Returns HTTP 200 when connected and operational, or HTTP 503 if unreachable.
    """
    try:
        from database.connection import check_database_health
        health_status = check_database_health()
        if health_status.get("is_connected"):
            return health_status
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=health_status,
        )
    except Exception as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "error",
                "is_connected": False,
                "error": f"Failed to execute health check: {type(exc).__name__}: {exc}",
            },
        )


@app.on_event("shutdown")
def on_shutdown():
    """Dispose connection pools and cleanup resources on shutdown."""
    try:
        from database.connection import close_database_pool
        close_database_pool()
    except Exception:
        pass


@app.get("/models/info", tags=["Models"])
async def models_info():
    """Return metadata about loaded models."""
    xgb_available = _load_xgb() is not None
    nn_available = _load_nn() is not None
    scaler_available = _load_scaler() is not None

    data_path = next((p for p in DATA_CANDIDATES if p.exists()), None)

    return {
        "xgboost": {
            "available": xgb_available,
            "path": str(XGB_MODEL_PATH) if XGB_MODEL_PATH.exists() else None,
        },
        "pytorch_nn": {
            "available": nn_available,
            "architecture": f"input→{'→'.join(str(h) for h in HIDDEN_DIMS)}→1 (ReLU)",
            "path": str(NN_MODEL_PATH) if NN_MODEL_PATH.exists() else None,
        },
        "scaler_fitted": scaler_available,
        "dataset_source": str(data_path) if data_path else None,
        "features": FEATURE_COLUMNS,
        "target": "Volume_mm3",
    }


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    summary="Predict raindrop volume from diameter and velocity",
)
async def predict(request: Request, sample: PredictRequest):
    """
    Predict raindrop Volume_mm3 from Diameter_mm and Velocity_m_s.

    Calculates:
    1. Theoretical spherical volume: V = (π/6) × d³
    2. XGBoost ML predicted volume from trained model weights
    3. Total inference latency in milliseconds
    4. Safe audit log persistence to PostgreSQL/TimescaleDB (optional persistence mode)

    Validation rules:
    - diameter_mm: strictly positive, <= 15.0 mm
    - velocity_m_s: strictly positive, <= 25.0 m/s
    """
    t_start = time.perf_counter()

    formula_vol = _spherical_volume(sample.diameter_mm)
    xgb_vol = _predict_xgb(sample.diameter_mm, sample.velocity_m_s)
    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

    status_str = "success" if xgb_vol is not None else "model_unavailable"

    client_ip = request.client.host if request.client else None
    request_id = None
    audit_status = "skipped (database unavailable)"

    try:
        from database.connection import log_prediction_audit
        request_id, audit_status = log_prediction_audit(
            input_diameter=sample.diameter_mm,
            input_velocity=sample.velocity_m_s,
            formula_vol=round(formula_vol, 8),
            xgb_vol=round(xgb_vol, 8) if xgb_vol is not None else None,
            latency_ms=latency_ms,
            client_ip=client_ip,
        )
    except Exception as exc:
        logger.debug("Database audit logging error: %s", exc)

    return PredictResponse(
        request_id=request_id,
        diameter_mm=sample.diameter_mm,
        velocity_m_s=sample.velocity_m_s,
        inputs={
            "diameter_mm": sample.diameter_mm,
            "velocity_m_s": sample.velocity_m_s,
        },
        formula_volume_mm3=round(formula_vol, 8),
        predicted_volume_mm3=round(xgb_vol, 8) if xgb_vol is not None else None,
        xgb_volume_mm3=round(xgb_vol, 8) if xgb_vol is not None else None,
        latency_ms=latency_ms,
        status=status_str,
        database_audit=audit_status,
    )


@app.post(
    "/predict/volume",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
async def predict_volume(sample: RaindropSample):
    """
    Predict raindrop Volume_mm3 from Diameter_mm and Velocity_m_s.

    Returns the theoretical formula value alongside XGBoost and
    PyTorch model predictions (when models are available).
    """
    formula_vol = _spherical_volume(sample.diameter_mm)
    xgb_vol = _predict_xgb(sample.diameter_mm, sample.velocity_m_s)
    nn_vol = _predict_nn(sample.diameter_mm, sample.velocity_m_s)

    available = ["formula"]
    if xgb_vol is not None:
        available.append("xgboost")
    if nn_vol is not None:
        available.append("pytorch_nn")

    return PredictionResponse(
        diameter_mm=sample.diameter_mm,
        velocity_m_s=sample.velocity_m_s,
        volume_formula_mm3=round(formula_vol, 8),
        volume_xgboost_mm3=round(xgb_vol, 8) if xgb_vol is not None else None,
        volume_pytorch_mm3=round(nn_vol, 8) if nn_vol is not None else None,
        models_available=available,
    )


@app.post(
    "/predict/batch",
    response_model=BatchResponse,
    tags=["Prediction"],
)
async def predict_batch(request: BatchRequest):
    """
    Predict Volume_mm3 for a list of raindrop samples (max 1,000).
    """
    predictions: list[BatchPredictionItem] = []

    for s in request.samples:
        fv = _spherical_volume(s.diameter_mm)
        xv = _predict_xgb(s.diameter_mm, s.velocity_m_s)
        nv = _predict_nn(s.diameter_mm, s.velocity_m_s)

        predictions.append(
            BatchPredictionItem(
                diameter_mm=s.diameter_mm,
                velocity_m_s=s.velocity_m_s,
                volume_formula_mm3=round(fv, 8),
                volume_xgboost_mm3=round(xv, 8) if xv is not None else None,
                volume_pytorch_mm3=round(nv, 8) if nv is not None else None,
            )
        )

    return BatchResponse(count=len(predictions), predictions=predictions)


@app.post(
    "/validate",
    response_model=ValidationResponse,
    tags=["Data Quality"],
)
async def validate_row(row: ValidationRequest):
    """
    Validate a single data row for data-quality issues:
    - Checks for NULL / non-positive physical measurements.
    - Verifies Volume_mm3 against the spherical formula.
    """
    issues: list[str] = []
    formula_volume: Optional[float] = None
    volume_error: Optional[float] = None

    # Check physical measurements
    for field, value in [
        ("diameter_mm", row.diameter_mm),
        ("velocity_m_s", row.velocity_m_s),
        ("volume_mm3", row.volume_mm3),
    ]:
        if value is None:
            issues.append(f"'{field}' is missing (NULL).")
        elif not math.isfinite(value):
            issues.append(f"'{field}' must be a finite number; got {value}.")
        elif value <= 0:
            issues.append(f"'{field}' must be positive; got {value}.")

    # Volume formula check
    if row.diameter_mm is not None and math.isfinite(row.diameter_mm) and row.diameter_mm > 0:
        formula_volume = round(_spherical_volume(row.diameter_mm), 8)

        if row.volume_mm3 is not None and math.isfinite(row.volume_mm3) and row.volume_mm3 > 0:
            volume_error = round(abs(row.volume_mm3 - formula_volume), 8)
            if volume_error > 0.001:
                issues.append(
                    f"volume_mm3 ({row.volume_mm3}) deviates from formula "
                    f"({formula_volume}) by {volume_error:.6f} mm³."
                )

    return ValidationResponse(
        is_valid=len(issues) == 0,
        issues=issues,
        formula_volume_mm3=formula_volume,
        volume_error_mm3=volume_error,
    )


def _validate_date_range(
    start_time: Optional[datetime.datetime],
    end_time: Optional[datetime.datetime],
    *,
    aware_utc: bool,
) -> tuple[Optional[datetime.datetime], Optional[datetime.datetime]]:
    """Normalize optional date-range query bounds and validate start_time <= end_time."""
    def _norm(dt: Optional[datetime.datetime]) -> Optional[datetime.datetime]:
        if dt is None:
            return None
        if aware_utc:
            if dt.tzinfo is None:
                return dt.replace(tzinfo=datetime.timezone.utc)
            return dt.astimezone(datetime.timezone.utc)
        return _normalize_naive_utc(dt)

    norm_start = _norm(start_time)
    norm_end = _norm(end_time)
    if norm_start is not None and norm_end is not None and norm_start > norm_end:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid date range: start_time must be earlier than or equal to end_time.",
        )
    return norm_start, norm_end


@app.get(
    "/predictions/history",
    response_model=PredictionHistoryResponse,
    tags=["Prediction"],
    summary="Retrieve paginated prediction audit history",
)
async def get_prediction_history(
    limit: int = Query(default=50, ge=1, le=500, description="Maximum records to return (1–500)"),
    offset: int = Query(default=0, ge=0, description="Pagination row offset (>= 0)"),
    start_time: Optional[datetime.datetime] = Query(
        default=None, description="Filter predictions requested at or after this ISO timestamp"
    ),
    end_time: Optional[datetime.datetime] = Query(
        default=None, description="Filter predictions requested at or before this ISO timestamp"
    ),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve recent prediction records persisted in `prediction_audit_logs`.
    Supports pagination and optional ISO date-range filtering while omitting internal client IPs.
    """
    norm_start, norm_end = _validate_date_range(start_time, end_time, aware_utc=True)

    try:
        from database.models import PredictionAuditLog

        query = db.query(PredictionAuditLog)
        if norm_start is not None:
            query = query.filter(PredictionAuditLog.requested_at >= norm_start)
        if norm_end is not None:
            query = query.filter(PredictionAuditLog.requested_at <= norm_end)

        total = query.count()
        rows = (
            query.order_by(
                PredictionAuditLog.requested_at.desc(),
                PredictionAuditLog.request_id.desc(),
            )
            .offset(offset)
            .limit(limit)
            .all()
        )
        return PredictionHistoryResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[PredictionHistoryItem.model_validate(r) for r in rows],
        )
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        _raise_for_db_error(db, exc, "prediction history retrieval")


@app.post(
    "/observations",
    response_model=ObservationResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Observations"],
    summary="Create a raindrop observation record",
)
async def create_observation(
    payload: ObservationCreate,
    db: Session = Depends(get_db_session),
):
    """
    Insert a validated raindrop observation linked to an existing monitoring station.
    """
    try:
        from database.models import RaindropObservation, Station

        station = db.query(Station).filter(Station.station_id == payload.station_id).first()
        if station is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid station_id reference: station '{payload.station_id}' does not exist.",
            )

        obs = RaindropObservation(
            observed_at=_normalize_naive_utc(payload.observed_at),
            station_id=payload.station_id,
            diameter_mm=payload.diameter_mm,
            velocity_m_s=payload.velocity_m_s,
            volume_mm3=payload.volume_mm3,
            condition=payload.condition,
            source_file=payload.source_file,
        )
        db.add(obs)
        db.commit()
        db.refresh(obs)
        return ObservationResponse.model_validate(obs)
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        _raise_for_db_error(db, exc, "observation creation")


@app.get(
    "/observations",
    response_model=ObservationListResponse,
    tags=["Observations"],
    summary="List raindrop observations with pagination and filters",
)
async def list_observations(
    limit: int = Query(default=50, ge=1, le=500, description="Maximum records to return (1–500)"),
    offset: int = Query(default=0, ge=0, description="Pagination row offset (>= 0)"),
    station_id: Optional[str] = Query(default=None, min_length=1, max_length=64, description="Filter by station ID"),
    condition: Optional[str] = Query(default=None, min_length=1, max_length=64, description="Filter by weather condition"),
    start_time: Optional[datetime.datetime] = Query(
        default=None, description="Filter observations at or after this timestamp"
    ),
    end_time: Optional[datetime.datetime] = Query(
        default=None, description="Filter observations at or before this timestamp"
    ),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve raindrop observations with pagination and optional filters for
    `station_id`, `condition`, and `observed_at` date/time bounds.
    """
    norm_start, norm_end = _validate_date_range(start_time, end_time, aware_utc=False)

    try:
        from database.models import RaindropObservation

        query = db.query(RaindropObservation)
        if station_id is not None and station_id.strip():
            query = query.filter(RaindropObservation.station_id == station_id.strip())
        if condition is not None and condition.strip():
            query = query.filter(RaindropObservation.condition == condition.strip())
        if norm_start is not None:
            query = query.filter(RaindropObservation.observed_at >= norm_start)
        if norm_end is not None:
            query = query.filter(RaindropObservation.observed_at <= norm_end)

        total = query.count()
        rows = (
            query.order_by(
                RaindropObservation.observed_at.desc(),
                RaindropObservation.observation_id.desc(),
            )
            .offset(offset)
            .limit(limit)
            .all()
        )
        return ObservationListResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[ObservationResponse.model_validate(r) for r in rows],
        )
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        _raise_for_db_error(db, exc, "observation listing")


@app.get(
    "/observations/{observation_id}",
    response_model=ObservationResponse,
    tags=["Observations"],
    summary="Get a raindrop observation by ID",
)
async def get_observation_by_id(
    observation_id: int = ApiPath(..., ge=1, description="Positive integer observation_id"),
    db: Session = Depends(get_db_session),
):
    """Retrieve a single raindrop observation by its primary identifier."""
    try:
        from database.models import RaindropObservation

        obs = (
            db.query(RaindropObservation)
            .filter(RaindropObservation.observation_id == observation_id)
            .first()
        )
        if obs is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Observation {observation_id} not found.",
            )
        return ObservationResponse.model_validate(obs)
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        _raise_for_db_error(db, exc, "observation lookup")


@app.patch(
    "/observations/{observation_id}",
    response_model=ObservationResponse,
    tags=["Observations"],
    summary="Update mutable fields of a raindrop observation",
)
async def update_observation(
    payload: ObservationUpdate,
    observation_id: int = ApiPath(..., ge=1, description="Positive integer observation_id"),
    db: Session = Depends(get_db_session),
):
    """
    Partially update an observation's mutable measurements or metadata.
    `observation_id` and `observed_at` remain immutable to preserve the
    schema's composite primary key `(observed_at, observation_id)`.
    """
    try:
        from database.models import RaindropObservation, Station

        obs = (
            db.query(RaindropObservation)
            .filter(RaindropObservation.observation_id == observation_id)
            .first()
        )
        if obs is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Observation {observation_id} not found.",
            )

        updates = payload.model_dump(exclude_unset=True)
        if "station_id" in updates:
            station = (
                db.query(Station)
                .filter(Station.station_id == updates["station_id"])
                .first()
            )
            if station is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid station_id reference: station '{updates['station_id']}' does not exist.",
                )

        for field_name, field_value in updates.items():
            setattr(obs, field_name, field_value)

        db.commit()
        db.refresh(obs)
        return ObservationResponse.model_validate(obs)
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        _raise_for_db_error(db, exc, "observation update")


@app.delete(
    "/observations/{observation_id}",
    response_model=ObservationDeleteResponse,
    tags=["Observations"],
    summary="Delete a raindrop observation by ID",
)
async def delete_observation(
    observation_id: int = ApiPath(..., ge=1, description="Positive integer observation_id"),
    db: Session = Depends(get_db_session),
):
    """
    Delete a single raindrop observation by ID without affecting its parent monitoring station.
    """
    try:
        from database.models import RaindropObservation

        obs = (
            db.query(RaindropObservation)
            .filter(RaindropObservation.observation_id == observation_id)
            .first()
        )
        if obs is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Observation {observation_id} not found.",
            )

        db.delete(obs)
        db.commit()
        return ObservationDeleteResponse(
            status="deleted",
            observation_id=observation_id,
            message=f"Observation {observation_id} deleted successfully.",
        )
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        _raise_for_db_error(db, exc, "observation deletion")


@app.get("/dataset/stats", tags=["Data"])
async def dataset_stats():
    """
    Return descriptive statistics (count, mean, std, min/max, quartiles)
    computed from the first 30,000 rows of the working dataset.
    """
    stats = _dataset_stats()
    if not stats:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Dataset not available. "
                "Ensure raindrop_volume_deduplicated.csv exists."
            ),
        )
    return {"sample_rows": 30_000, "columns": stats}
