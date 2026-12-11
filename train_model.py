"""Обучение и сохранение артефактов модели (Iris + RandomForest)."""
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

def main() -> None:
    data = load_iris()
    X, y = data.data, data.target

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=5, random_state=42, n_jobs=-1
    )
    clf.fit(X_tr, y_tr)

    acc = accuracy_score(y_te, clf.predict(X_te))
    print(f"Test accuracy: {acc:.4f}")

    joblib.dump(clf, ARTIFACTS / "model.joblib")

    metadata = {
        "model_type": "RandomForestClassifier",
        "task": "multiclass_classification",
        "classes": list(data.target_names),
        "feature_names": list(data.feature_names),
    }
    (ARTIFACTS / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("Artifacts saved to:", ARTIFACTS)

if __name__ == "__main__":
    main()