from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session

from src.api.core.config import Settings, get_settings


@lru_cache
def get_engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True)


def get_db(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[Session | None]:
    # FastAPI разрешает зависимости до валидации тела. Сообщаем об отсутствии
    # БД только при обращении к истории, чтобы не перекрывать ошибки 422.
    try:
        engine = get_engine(settings.database_url) if settings.database_url else None
    except (ArgumentError, ValueError, ModuleNotFoundError):
        # Неверный URL или отсутствующий драйвер. Не раскрываем строку подключения.
        engine = None
    if engine is None:
        yield None
        return

    with Session(engine, autoflush=False) as session:
        yield session
