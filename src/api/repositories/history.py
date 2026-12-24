"""BASE 2 подключает сессию через Depends(get_db) в get_history_repository."""

from src.api.schemas.history import HistoryPage, HistoryQuery
from src.api.schemas.predictions import ForwardRequest, ForwardResponse


class HistoryUnavailable(RuntimeError):
    pass


class HistoryRepository:
    def check_ready(self) -> None:
        """BASE 2 проверяет соединение с БД без записи в историю."""
        raise HistoryUnavailable("Проверка соединения с БД ещё не подключена")

    def save_prediction(self, request: ForwardRequest, result: ForwardResponse) -> None:
        raise HistoryUnavailable("Сохранение истории ещё не подключено")

    def list_predictions(self, query: HistoryQuery) -> HistoryPage:
        raise HistoryUnavailable("Чтение истории ещё не подключено")

    def clear_history(self) -> int:
        raise HistoryUnavailable("Очистка истории ещё не подключена")


def get_history_repository() -> HistoryRepository:
    return HistoryRepository()
