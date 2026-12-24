"""Общая точка входа. Модули API можно импортировать без моделей и БД."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from src.api.middleware import ForwardStatsMiddleware
from src.api.repositories.history import HistoryUnavailable
from src.api.routers import admin, auth, history, predictions, stats
from src.api.schemas.predictions import ModelUnavailableResponse
from src.api.services.inference import (
    MODEL_CONFIG,
    ModelUnavailable,
    configured_models,
    load_inference_service,
)
from src.api.services.stats import ForwardStats
from src.ml.decision_engine import RoutingDecision

logger = logging.getLogger(__name__)


async def unavailable(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, ModelUnavailable):
        error = ModelUnavailableResponse(
            detail="Модели недоступны",
            routing=RoutingDecision(action="manual_review", reason="model_error"),
        )
        return JSONResponse(status_code=503, content=error.model_dump(mode="json"))
    return JSONResponse(status_code=503, content={"detail": "История недоступна"})


def create_app(model_config: Path = MODEL_CONFIG) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.active_models = None
        try:
            app.state.active_models = configured_models(model_config)
            app.state.inference_service = await run_in_threadpool(
                load_inference_service, model_config
            )
        except Exception:
            logger.exception("Не удалось загрузить активные модели при запуске")
        try:
            yield
        finally:
            app.state.inference_service = None

    app = FastAPI(
        title="AI-консьерж",
        description="Классификация обращений гостей и рекомендации по их обработке.",
        lifespan=lifespan,
    )
    app.state.active_models = None
    app.state.inference_service = None
    app.state.forward_stats = ForwardStats()
    app.add_middleware(ForwardStatsMiddleware, stats=app.state.forward_stats)
    app.add_exception_handler(ModelUnavailable, unavailable)
    app.add_exception_handler(HistoryUnavailable, unavailable)
    for module in (predictions, auth, history, admin, stats):
        app.include_router(module.router)
    return app


app = create_app()
