"""BASE 1 — публичные маршруты и подключение MLService."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from src.api.repositories.history import HistoryRepository, get_history_repository
from src.api.schemas.predictions import ForwardRequest, ForwardResponse, HealthResponse, ServiceInfo
from src.api.services.inference import Predictor, get_predictor

router = APIRouter(tags=["Предсказания"])


@router.get("/info")
def info() -> ServiceInfo:
    return ServiceInfo(
        description="Определяет намерение гостя, приоритет и необходимость эскалации.",
        models=["intent_classical", "escalation", "priority"],
    )


@router.get("/health", responses={503: {"description": "Сервис ещё не готов"}})
def health() -> HealthResponse:
    raise HTTPException(503, "Проверка готовности моделей и БД ещё не подключена")


@router.post("/forward", responses={503: {"description": "Модели или БД недоступны"}})
def forward(
    request: ForwardRequest,
    predict: Annotated[Predictor, Depends(get_predictor)],
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> ForwardResponse:
    result = predict(request)
    repository.save_prediction(request, result)
    return result
