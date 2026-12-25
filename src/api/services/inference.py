"""Connect the HTTP contract to the ML service loaded at application startup."""

import importlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

from fastapi import Request

from src.api.schemas.predictions import ForwardRequest, ForwardResponse
from src.ml.contracts import GuestRequest

logger = logging.getLogger(__name__)
MODEL_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "active_models.json"
Predictor = Callable[[ForwardRequest], ForwardResponse]


class ModelUnavailable(RuntimeError):
    """The request needs manual review because inference is unavailable."""


class InferenceService(Protocol):
    def predict(self, request: GuestRequest) -> dict[str, object]: ...


def configured_models(config_path: Path) -> list[str]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("Ожидается объект конфигурации моделей")
    names = [config.get(key) for key in ("intent", "escalation", "priority")]
    models = [name for name in names if isinstance(name, str) and name.strip()]
    if len(models) != len(names):
        raise ValueError("Конфигурация должна задавать intent, escalation и priority")
    return models


def load_inference_service(config_path: Path) -> InferenceService:
    # The API-only environment can import the application without the ML stack.
    module = importlib.import_module("src.ml.service")
    service = cast(InferenceService, module.MLService.load(config_path))
    # spaCy loads its Russian pipeline lazily. Probe before reporting readiness,
    # without going through HTTP, changing statistics or saving a history row.
    predict(ForwardRequest(instruction="Не работает Wi-Fi в номере"), service)
    return service


def predict(request: ForwardRequest, service: InferenceService) -> ForwardResponse:
    guest = GuestRequest(**request.model_dump())
    try:
        result = service.predict(guest)
        if "error" in result:
            raise ModelUnavailable("MLService вернул ошибку")
        return ForwardResponse.model_validate(result)
    except ModelUnavailable:
        raise
    except Exception as exc:
        logger.exception("Сбой при обработке предсказания")
        raise ModelUnavailable("Не удалось получить предсказание") from exc


def get_inference_service(request: Request) -> InferenceService:
    service: InferenceService | None = request.app.state.inference_service
    if service is None:
        raise ModelUnavailable("Активные модели не загружены")
    return service


def get_predictor(request: Request) -> Predictor:
    # Check readiness only after FastAPI validates the body.
    def run(body: ForwardRequest) -> ForwardResponse:
        return predict(body, get_inference_service(request))

    return run
