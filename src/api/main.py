"""Общая точка входа. Модули API можно импортировать без моделей и БД."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.api.middleware import ForwardStatsMiddleware
from src.api.repositories.history import HistoryUnavailable
from src.api.routers import admin, auth, history, predictions, stats
from src.api.services.inference import ModelUnavailable
from src.api.services.stats import ForwardStats


async def unavailable(request: Request, exc: Exception) -> JSONResponse:
    detail = "Модели недоступны" if isinstance(exc, ModelUnavailable) else "История недоступна"
    return JSONResponse(status_code=503, content={"detail": detail})


def create_app() -> FastAPI:
    app = FastAPI(
        title="AI-консьерж",
        description="Классификация обращений гостей и рекомендации по их обработке.",
    )
    app.state.forward_stats = ForwardStats()
    app.add_middleware(ForwardStatsMiddleware, stats=app.state.forward_stats)
    app.add_exception_handler(ModelUnavailable, unavailable)
    app.add_exception_handler(HistoryUnavailable, unavailable)
    for module in (predictions, auth, history, admin, stats):
        app.include_router(module.router)
    return app


app = create_app()
