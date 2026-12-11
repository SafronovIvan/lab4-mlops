"""Загрузка модели в память при старте приложения."""
import json
from pathlib import Path

import joblib
import numpy as np

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class ModelWrapper:
    """Обёртка, хранящая модель и метаданные в оперативной памяти."""

    def __init__(self) -> None:
        self.model = None
        self.classes: list[str] = []
        self.feature_names: list[str] = []

    def load(self) -> None:
        self.model = joblib.load(ARTIFACTS_DIR / "model.joblib")
        meta = json.loads((ARTIFACTS_DIR / "metadata.json").read_text())
        self.classes = meta["classes"]
        self.feature_names = meta["feature_names"]

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, features: list[float]) -> dict:
        X = np.array([features], dtype=float)
        proba = self.model.predict_proba(X)[0]
        best_idx = int(proba.argmax())
        return {
            "predicted_class": self.classes[best_idx],
            "predicted_class_index": best_idx,
            "confidence": float(proba[best_idx]),
            "probabilities": {
                cls: float(p) for cls, p in zip(self.classes, proba)
            },
        }


# Глобальный экземпляр: загружается один раз в lifespan
model_wrapper = ModelWrapper()