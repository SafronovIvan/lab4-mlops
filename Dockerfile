# Базовый образ: Python 3.13, т.к. scikit-learn 1.10 требует Python >=3.12
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Сначала только requirements — слой кэшируется
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Потом код и артефакты
COPY app ./app
COPY artifacts ./artifacts

EXPOSE 8000

# python -m uvicorn — гарантированно тем интерпретатором, что в venv/контейнере
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]