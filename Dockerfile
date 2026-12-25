# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./

# Кеш сборки зависит от данных и ML-кода, но не от роутеров и README.
FROM base AS models
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group build-models --no-install-project
COPY src/ml/ src/ml/
COPY scripts/prepare_api_models.py scripts/train_intent_classical.py scripts/train_priority.py scripts/
COPY configs/active_models.json configs/
COPY artifacts/escalation/ artifacts/escalation/
COPY data/processed/intent_*.csv data/processed/triage_*.csv data/processed/
COPY qa/split_manifest.csv qa/group_cv_manifest.csv qa/original_triage_*.csv qa/
COPY experiments/intent_classical/stage3_selection.json experiments/intent_classical/
COPY experiments/priority/selection.json experiments/priority/original_validation_predictions.csv experiments/priority/
RUN --network=none OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/prepare_api_models.py

FROM base AS runtime
RUN groupadd --system --gid 10001 api && \
    useradd --system --uid 10001 --gid api --home-dir /app --no-create-home api
EXPOSE 8000
ENTRYPOINT ["/bin/sh", "/app/docker/entrypoint.sh"]
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Облегчённый вариант только для разработки API.
FROM runtime AS api
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group api --no-install-project
COPY src/ src/
COPY configs/ configs/
COPY alembic/ alembic/
COPY alembic.ini ./
COPY docker/ docker/
COPY scripts/generate_admin_hash.py scripts/
USER api

# Поставляем только нужные для предсказаний пакеты, модели и словарь категорий.
FROM runtime AS full
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group serving --no-install-project
COPY --from=models /app/artifacts/ artifacts/
COPY --from=models /app/data/processed/intent_*.csv data/processed/
COPY src/ src/
COPY configs/ configs/
COPY alembic/ alembic/
COPY alembic.ini ./
COPY docker/ docker/
USER api
# Проверяем реальный инференс в финальном окружении без доступа к сети и БД.
RUN --network=none python -c "from src.api.services.inference import MODEL_CONFIG, load_inference_service; load_inference_service(MODEL_CONFIG)"
