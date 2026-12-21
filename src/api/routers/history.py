"""BASE 2 — чтение истории."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from src.api.core.security import require_admin
from src.api.repositories.history import HistoryRepository, get_history_repository
from src.api.schemas.history import HistoryPage, HistoryQuery

router = APIRouter(tags=["История"], dependencies=[Depends(require_admin)])


@router.get("/history")
def history(
    query: Annotated[HistoryQuery, Query()],
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> HistoryPage:
    return repository.list_predictions(query)
