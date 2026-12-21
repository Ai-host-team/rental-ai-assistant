"""PRO — удаление истории."""

from typing import Annotated

from fastapi import APIRouter, Depends

from src.api.core.security import require_admin
from src.api.repositories.history import HistoryRepository, get_history_repository
from src.api.schemas.history import DeletedCount

router = APIRouter(tags=["История"], dependencies=[Depends(require_admin)])


@router.delete("/history")
def clear_history(
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> DeletedCount:
    return DeletedCount(deleted_count=repository.clear_history())
