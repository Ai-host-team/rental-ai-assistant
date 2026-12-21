"""BASE 1 подключает MLService и преобразует его результат в ForwardResponse."""

from collections.abc import Callable

from src.api.schemas.predictions import ForwardRequest, ForwardResponse

Predictor = Callable[[ForwardRequest], ForwardResponse]


class ModelUnavailable(RuntimeError):
    pass


def predict(request: ForwardRequest) -> ForwardResponse:
    raise ModelUnavailable("Модели ещё не подключены")


def get_predictor() -> Predictor:
    return predict
