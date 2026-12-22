from datetime import datetime

from pydantic import BaseModel, Field

from src.api.schemas.predictions import ForwardResponse
from src.ml.contracts import Priority


class HistoryQuery(BaseModel):
    priority: Priority | None = None
    needs_escalation: int | None = Field(default=None, ge=0, le=1)
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class HistoryItem(BaseModel):
    id: int
    created_at: datetime
    instruction: str
    result: ForwardResponse


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int


class DeletedCount(BaseModel):
    deleted_count: int = Field(ge=0, description="Количество удалённых записей", examples=[2])
