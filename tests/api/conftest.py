"""Каждый тест получает своё приложение. Подмены не попадают в рабочий сервис."""

from collections.abc import Iterator
from unittest.mock import Mock, create_autospec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.core.security import require_admin
from src.api.main import create_app
from src.api.repositories.history import HistoryRepository, get_history_repository
from src.api.schemas.predictions import ForwardResponse, ModelVersions
from src.ml.decision_engine import RoutingDecision


@pytest.fixture
def app() -> FastAPI:
    return create_app()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def admin_client(app: FastAPI, client: TestClient) -> TestClient:
    app.dependency_overrides[require_admin] = lambda: None
    return client


@pytest.fixture
def repository(app: FastAPI) -> Mock:
    repo = create_autospec(HistoryRepository, instance=True, spec_set=True)
    app.dependency_overrides[get_history_repository] = lambda: repo
    return repo


@pytest.fixture
def prediction() -> ForwardResponse:
    return ForwardResponse(
        intent="wifi_problem",
        category="MAINTENANCE",
        needs_escalation=1,
        priority="medium",
        model_versions=ModelVersions(intent="test", priority="test", escalation="test"),
        routing=RoutingDecision(action="handoff_staff", reason="model_escalation"),
        experimental_only=True,
    )
