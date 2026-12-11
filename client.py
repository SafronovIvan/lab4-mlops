"""Клиентский скрипт: серия запросов к сервису и замер latency."""
import time

import requests

BASE_URL = "http://localhost:8000"


def check_health() -> None:
    r = requests.get(f"{BASE_URL}/health", timeout=5)
    print(f"GET /health -> {r.status_code} {r.json()}")


def predict(features: list[float]) -> requests.Response:
    return requests.post(
        f"{BASE_URL}/predict",
        json={"features": features},
        timeout=5,
    )


def main() -> None:
    check_health()

    samples = [
        [5.1, 3.5, 1.4, 0.2],  # setosa
        [6.0, 2.7, 5.1, 1.6],  # virginica
        [5.9, 3.0, 4.2, 1.5],  # versicolor
    ]

    latencies: list[float] = []
    for s in samples:
        t0 = time.perf_counter()
        r = predict(s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        print(f"POST /predict {s} -> {r.status_code} {r.json()}")

    # Проверка срабатывания валидации (422)
    bad = requests.post(f"{BASE_URL}/predict", json={"features": [1, 2]}, timeout=5)
    print(f"POST /predict [invalid] -> {bad.status_code} {bad.json()}")

    print(f"\nAvg client-side latency: {sum(latencies) / len(latencies):.2f} ms")


if __name__ == "__main__":
    main()