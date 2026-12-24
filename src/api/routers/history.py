"""BASE 2 — чтение истории."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from src.api.core.security import require_admin
from src.api.repositories.history import HistoryRepository, get_history_repository
from src.api.schemas.history import HistoryPage, HistoryQuery

router = APIRouter(tags=["История"], dependencies=[Depends(require_admin)])


@router.get(
    "/history",
    summary="Получить историю предсказаний",
    responses={
        401: {"description": "Токен отсутствует, недействителен или просрочен"},
        403: {"description": "Требуются права администратора"},
        503: {"description": "История или проверка JWT недоступна"},
    },
)
def history(
    query: Annotated[HistoryQuery, Query()],
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> HistoryPage:
    """Вернуть записи от новых к старым. Поле total учитывает фильтры до пагинации."""
    return repository.list_predictions(query)
