"""Pydantic-схемы для валидации входных и выходных данных."""
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="4 числовых признака ириса: "
        "sepal length, sepal width, petal length, petal width",
        examples=[[5.1, 3.5, 1.4, 0.2]],
    )


class PredictResponse(BaseModel):
    predicted_class: str
    predicted_class_index: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool