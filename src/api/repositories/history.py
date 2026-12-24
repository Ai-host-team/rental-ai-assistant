"""BASE 2 подключает сессию через Depends(get_db) в get_history_repository."""

from typing import Annotated

from fastapi import Depends
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.db.models import Prediction
from src.api.db.session import get_db
from src.api.schemas.history import HistoryItem, HistoryPage, HistoryQuery
from src.api.schemas.predictions import ForwardRequest, ForwardResponse


class HistoryUnavailable(RuntimeError):
    pass


class HistoryRepository:
    def __init__(self, session: Session):
        self._session = session

    def check_ready(self) -> None:
        """Проверить подключение и доступ к таблице даже при пустой истории."""
        try:
            self._session.scalar(select(Prediction.id).limit(1))
        except SQLAlchemyError as exc:
            raise HistoryUnavailable("История недоступна") from exc

    def save_prediction(self, request: ForwardRequest, result: ForwardResponse) -> None:
        prediction = Prediction(
            instruction=request.instruction,
            intent=result.intent,
            category=result.category,
            needs_escalation=result.needs_escalation,
            priority=result.priority,
            result=result.model_dump(mode="json"),
        )
        try:
            self._session.add(prediction)
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise

    def list_predictions(self, query: HistoryQuery) -> HistoryPage:
        conditions = []
        if query.priority is not None:
            conditions.append(Prediction.priority == query.priority)
        if query.needs_escalation is not None:
            conditions.append(Prediction.needs_escalation == query.needs_escalation)

        total = self._session.scalar(
            select(func.count()).select_from(Prediction).where(*conditions)
        ) or 0

        rows = self._session.scalars(
            select(Prediction)
            .where(*conditions)
            .order_by(Prediction.created_at.desc(), Prediction.id.desc())
            .limit(query.limit)
            .offset(query.offset)
        ).all()

        items = [
            HistoryItem(
                id=row.id,
                created_at=row.created_at,
                instruction=row.instruction,
                result=ForwardResponse.model_validate(row.result),
            )
            for row in rows
        ]
        return HistoryPage(items=items, total=total)

    def clear_history(self) -> int:
        try:
            result = self._session.execute(delete(Prediction))
            self._session.commit()
        except Exception:
            self._session.rollback()
            raise
        return int(result.rowcount or 0)


def get_history_repository(session: Annotated[Session, Depends(get_db)]) -> HistoryRepository:
    return HistoryRepository(session)
