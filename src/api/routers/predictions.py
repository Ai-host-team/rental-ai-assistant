"""BASE 1 — публичные маршруты и подключение MLService."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.repositories.history import HistoryRepository, get_history_repository
from src.api.schemas.predictions import (
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    ModelUnavailableResponse,
    ServiceInfo,
    UnavailableResponse,
)
from src.api.services.inference import (
    InferenceService,
    Predictor,
    get_inference_service,
    get_predictor,
)

router = APIRouter(tags=["Предсказания"])


@router.get(
    "/info",
    summary="Назначение сервиса и активные модели",
    responses={503: {"model": UnavailableResponse, "description": "Ошибка конфигурации"}},
)
def info(request: Request) -> ServiceInfo:
    models: list[str] | None = request.app.state.active_models
    if models is None:
        raise HTTPException(503, "Конфигурация моделей недоступна")
    return ServiceInfo(
        description="Определяет намерение гостя, приоритет и необходимость эскалации.",
        models=models,
    )


@router.get(
    "/health",
    summary="Готовность моделей и базы данных",
    responses={
        503: {
            "model": ModelUnavailableResponse | UnavailableResponse,
            "description": "Модели или хранилище истории недоступны",
        }
    },
)
def health(
    service: Annotated[InferenceService, Depends(get_inference_service)],
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> HealthResponse:
    repository.check_ready()
    return HealthResponse(status="ready")


@router.post(
    "/forward",
    summary="Классифицировать обращение гостя и сохранить результат",
    description="Маршрут обработки в ответе — рекомендация. Сервис не выполняет действие.",
    responses={
        503: {
            "model": ModelUnavailableResponse | UnavailableResponse,
            "description": "Модели или хранилище истории недоступны",
        }
    },
)
def forward(
    request: ForwardRequest,
    predict: Annotated[Predictor, Depends(get_predictor)],
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> ForwardResponse:
    result = predict(request)
    repository.save_prediction(request, result)
    return result
