# Lab04 — MLOps: FastAPI + Docker

## Запуск локально
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Запуск через Docker
```bash
docker build -t iris-ml:latest .
docker run --rm -p 8000:8000 iris-ml:latest
docker images iris-ml:latest   # размер образа
```

## Эндпоинты
- `GET  /health` — статус сервиса
- `POST /predict` — предсказание (см. `/docs`)

## Пример запроса
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[5.1,3.5,1.4,0.2]}'
```