"""FastAPI-сервис инференса модели классификации ирисов."""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.model_loader import model_wrapper
from app.schemas import HealthResponse, PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Один раз при старте сервера
    model_wrapper.load()
    print("[startup] model loaded:", model_wrapper.is_loaded)
    yield
    # Опционально: освобождение ресурсов при остановке
    model_wrapper.model = None


app = FastAPI(
    title="Iris ML Service",
    description="REST API для инференса RandomForest на датасете Iris",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["meta"])
def root() -> dict:
    return {"service": "iris-ml", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=model_wrapper.is_loaded)


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest) -> PredictResponse:
    if not model_wrapper.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    t0 = time.perf_counter()
    try:
        result = model_wrapper.predict(req.features)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return PredictResponse(latency_ms=round(latency_ms, 3), **result)