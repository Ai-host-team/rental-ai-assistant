"""Каждый тест получает своё приложение. Подмены не попадают в рабочий сервис."""

from collections.abc import Iterator
from unittest.mock import Mock, create_autospec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.core.config import Settings, get_settings
from src.api.core.security import hash_password, require_admin
from src.api.main import create_app
from src.api.repositories.history import HistoryRepository, get_history_repository
from src.api.schemas.predictions import ForwardResponse, ModelVersions
from src.ml.decision_engine import RoutingDecision

from .auth_helpers import PASSWORD, SIGNING_KEY, IsolatedSettings, get_token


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
def auth_settings(app: FastAPI) -> Settings:
    settings = IsolatedSettings(
        admin_username="demo-admin",
        admin_password_hash=SecretStr(hash_password(PASSWORD)),
        jwt_secret_key=SecretStr(SIGNING_KEY),
        jwt_expire_minutes=15,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    return settings


@pytest.fixture
def admin_headers(client: TestClient, auth_settings: Settings) -> dict[str, str]:
    """Получаем JWT через API с тестовыми учётными данными."""
    return {"Authorization": f"Bearer {get_token(client)}"}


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
