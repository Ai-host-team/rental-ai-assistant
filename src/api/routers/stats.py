"""PRO — статистика вызовов /forward."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from src.api.core.security import require_admin
from src.api.schemas.stats import StatsResponse
from src.api.services.stats import ForwardStats

router = APIRouter(tags=["Статистика"], dependencies=[Depends(require_admin)])


def get_forward_stats(request: Request) -> ForwardStats:
    return request.app.state.forward_stats


@router.get(
    "/stats",
    summary="Получить статистику вызовов POST /forward",
    responses={
        401: {"description": "Токен отсутствует или недействителен"},
        403: {"description": "Требуются права администратора"},
        503: {"description": "Проверка JWT недоступна"},
    },
)
def stats(metrics: Annotated[ForwardStats, Depends(get_forward_stats)]) -> StatsResponse:
    """Доступно только администратору.

    Счётчики учитывают все ответы `POST /forward` с запуска текущего процесса API,
    включая ошибки. Время измеряется от входа запроса до начала отправки ответа
    и включает запись в историю.

    Квантили рассчитываются в миллисекундах по последним 1000 ответам.
    До первого вызова `total` равен 0, `by_status` пуст, а все квантили равны `null`.
    Очистка истории сохраняет статистику. Перезапуск процесса сбрасывает её.
    """
    return metrics.snapshot()
