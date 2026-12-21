"""PRO — статистика вызовов /forward."""

from fastapi import APIRouter, Depends, HTTPException

from src.api.core.security import require_admin
from src.api.schemas.stats import StatsResponse

router = APIRouter(tags=["Статистика"], dependencies=[Depends(require_admin)])


@router.get("/stats")
def stats() -> StatsResponse:
    raise HTTPException(503, "Сбор статистики ещё не подключён")
