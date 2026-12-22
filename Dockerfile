
# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.10.0 /uv /uvx /usr/local/bin/

# Настраиваем окружение Python и uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./

# Установка зависимостей только для API
FROM base AS api-deps

RUN uv sync --frozen --only-group api --no-install-project


FROM api-deps AS api

# Создаём непривилегированного пользователя
RUN groupadd --system --gid 10001 api && \
    useradd --system --uid 10001 --gid api --home-dir /app --no-create-home api

COPY --chown=api:api . /app

USER api

EXPOSE 8000

ENTRYPOINT ["/bin/sh", "/app/docker/entrypoint.sh"]

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Установка полных зависимостей проекта

FROM base AS full-deps

RUN uv sync --frozen --no-dev --no-install-project

# Полноценный образ API и ML-сервиса

FROM full-deps AS full

RUN groupadd --system --gid 10001 api && \
    useradd --system --uid 10001 --gid api --home-dir /app --no-create-home api

COPY --chown=api:api . /app

USER api

EXPOSE 8000

ENTRYPOINT ["/bin/sh", "/app/docker/entrypoint.sh"]

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]