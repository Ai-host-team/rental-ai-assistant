"""Каждый тест получает своё приложение. Подмены не попадают в рабочий сервис."""

from collections.abc import Iterator
from unittest.mock import Mock, create_autospec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.api.core.security import require_admin
from src.api.repositories.history import HistoryRepository, get_history_repository


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    loader = Mock(side_effect=RuntimeError("ML выключен в тестах каркаса"))
    monkeypatch.setattr(api_main, "load_inference_service", loader)
    return api_main.create_app()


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
