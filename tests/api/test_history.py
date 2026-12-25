from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.db.base import Base
from src.api.repositories.history import HistoryRepository
from src.api.schemas.history import HistoryQuery
from src.api.schemas.predictions import ForwardRequest, ForwardResponse, ModelVersions
from src.ml.contracts import Priority
from src.ml.decision_engine import RoutingDecision


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[HistoryRepository]:
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    try:
        yield HistoryRepository(session)
    finally:
        session.close()
        engine.dispose()


def make_request(text: str = "Не работает Wi-Fi") -> ForwardRequest:
    return ForwardRequest(instruction=text)


def make_result(
    intent: str = "wifi_problem",
    category: str = "MAINTENANCE",
    needs_escalation: Literal[0, 1] = 1,
    priority: Priority = "medium",
) -> ForwardResponse:
    return ForwardResponse(
        intent=intent,
        category=category,
        needs_escalation=needs_escalation,
        priority=priority,
        model_versions=ModelVersions(intent="test", escalation="test", priority="test"),
        routing=RoutingDecision(action="handoff_staff", reason="model_escalation"),
        experimental_only=True,
    )


def test_save_and_read(repo: HistoryRepository) -> None:
    repo.save_prediction(make_request("Не работает Wi-Fi"), make_result())

    page = repo.list_predictions(HistoryQuery())

    assert page.total == 1
    assert len(page.items) == 1
    item = page.items[0]
    assert item.instruction == "Не работает Wi-Fi"
    assert item.result.intent == "wifi_problem"
    assert item.result.needs_escalation == 1


def test_filter_priority(repo: HistoryRepository) -> None:
    repo.save_prediction(make_request("a"), make_result(priority="low"))
    repo.save_prediction(make_request("b"), make_result(priority="high"))
    repo.save_prediction(make_request("c"), make_result(priority="high"))

    page = repo.list_predictions(HistoryQuery(priority="high"))

    assert page.total == 2
    assert {item.result.priority for item in page.items} == {"high"}


def test_filter_needs_escalation(repo: HistoryRepository) -> None:
    repo.save_prediction(make_request("a"), make_result(needs_escalation=0))
    repo.save_prediction(make_request("b"), make_result(needs_escalation=1))

    page = repo.list_predictions(HistoryQuery(needs_escalation=0))

    assert page.total == 1
    assert page.items[0].result.needs_escalation == 0


def test_both_filters(repo: HistoryRepository) -> None:
    repo.save_prediction(make_request("a"), make_result(priority="high", needs_escalation=1))
    repo.save_prediction(make_request("b"), make_result(priority="high", needs_escalation=0))
    repo.save_prediction(make_request("c"), make_result(priority="low", needs_escalation=1))

    page = repo.list_predictions(HistoryQuery(priority="high", needs_escalation=1))

    assert page.total == 1
    assert page.items[0].instruction == "a"


def test_empty_history(repo: HistoryRepository) -> None:
    page = repo.list_predictions(HistoryQuery())

    assert page.items == []
    assert page.total == 0


def test_pagination(repo: HistoryRepository) -> None:
    for i in range(3):
        repo.save_prediction(make_request(f"msg {i}"), make_result())

    first = repo.list_predictions(HistoryQuery(limit=2, offset=0))
    second = repo.list_predictions(HistoryQuery(limit=2, offset=2))

    assert first.total == 3
    assert len(first.items) == 2
    assert len(second.items) == 1


def test_pages_do_not_overlap(repo: HistoryRepository) -> None:
    for i in range(3):
        repo.save_prediction(make_request(f"msg {i}"), make_result())

    first = repo.list_predictions(HistoryQuery(limit=2, offset=0))
    second = repo.list_predictions(HistoryQuery(limit=2, offset=2))

    assert {i.id for i in first.items}.isdisjoint({i.id for i in second.items})


def test_offset_beyond_total(repo: HistoryRepository) -> None:
    repo.save_prediction(make_request("a"), make_result())

    page = repo.list_predictions(HistoryQuery(offset=99))

    assert page.items == []
    assert page.total == 1


def test_order_newest_first(repo: HistoryRepository) -> None:
    for i in range(3):
        repo.save_prediction(make_request(f"msg {i}"), make_result())

    page = repo.list_predictions(HistoryQuery())

    ids = [item.id for item in page.items]
    assert ids == sorted(ids, reverse=True)


def test_clear_history(repo: HistoryRepository) -> None:
    repo.save_prediction(make_request("a"), make_result())
    repo.save_prediction(make_request("b"), make_result())

    deleted = repo.clear_history()

    assert deleted == 2
    assert repo.list_predictions(HistoryQuery()).total == 0
    assert repo.clear_history() == 0
