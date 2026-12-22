"""PRO — удаление истории."""

from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.core.security import require_admin
from src.api.repositories.history import HistoryRepository, get_history_repository
from src.api.schemas.history import DeletedCount

router = APIRouter(tags=["История"], dependencies=[Depends(require_admin)])


@router.delete(
    "/history",
    summary="Очистить историю предсказаний",
    responses={
        200: {"description": "История очищена"},
        401: {"description": "Токен отсутствует, недействителен или просрочен"},
        403: {"description": "Требуются права администратора"},
        503: {"description": "История или проверка JWT недоступна"},
    },
)
def clear_history(
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> DeletedCount:
    """Администратор удаляет все записи истории без возможности восстановления через API.

    Поле `deleted_count` показывает, сколько записей удалено. Если история уже пуста,
    возвращается 0. Статистика вызовов `POST /forward` сохраняется.
    """
    return DeletedCount(deleted_count=repository.clear_history())
