"""Хранение предсказаний и проверка доступности истории."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import Depends
from sqlalchemy import CursorResult, delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.db.models import Prediction
from src.api.db.session import get_db
from src.api.schemas.history import HistoryItem, HistoryPage, HistoryQuery
from src.api.schemas.predictions import ForwardRequest, ForwardResponse


class HistoryUnavailable(RuntimeError):
    pass


class HistoryRepository:
    def __init__(self, session: Session | None):
        self._session = session

    @contextmanager
    def _operation(self) -> Iterator[Session]:
        if self._session is None:
            raise HistoryUnavailable("База данных не настроена")
        try:
            yield self._session
        except SQLAlchemyError as exc:
            self._session.rollback()
            raise HistoryUnavailable("История недоступна") from exc

    def check_ready(self) -> None:
        """Проверить подключение и доступ к таблице даже при пустой истории."""
        with self._operation() as session:
            session.scalar(select(Prediction.id).limit(1))

    def save_prediction(self, request: ForwardRequest, result: ForwardResponse) -> None:
        prediction = Prediction(
            instruction=request.instruction,
            intent=result.intent,
            category=result.category,
            needs_escalation=result.needs_escalation,
            priority=result.priority,
            result=result.model_dump(mode="json"),
        )
        with self._operation() as session:
            session.add(prediction)
            session.commit()

    def list_predictions(self, query: HistoryQuery) -> HistoryPage:
        conditions = []
        if query.priority is not None:
            conditions.append(Prediction.priority == query.priority)
        if query.needs_escalation is not None:
            conditions.append(Prediction.needs_escalation == query.needs_escalation)

        with self._operation() as session:
            total = session.scalar(
                select(func.count()).select_from(Prediction).where(*conditions)
            ) or 0
            rows = session.scalars(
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
        with self._operation() as session:
            result = session.execute(delete(Prediction))
            if not isinstance(result, CursorResult) or result.rowcount < 0:
                session.rollback()
                raise HistoryUnavailable("Не удалось определить число удалённых записей")
            deleted = result.rowcount
            session.commit()
            return deleted


def get_history_repository(session: Annotated[Session | None, Depends(get_db)]) -> HistoryRepository:
    return HistoryRepository(session)
