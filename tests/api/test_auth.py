"""Автоматические тесты системы JWT-авторизации."""

from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
from uuid import uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.core.config import Settings, get_settings
from src.api.core.security import hash_password, verify_password


# Тестовые данные, не связанные с реальными секретами приложения
PASSWORD = "a-correct-long-demo-password"
SIGNING_KEY = "local-test-jwt-secret-with-at-least-32-characters!"


@pytest.fixture
def auth_settings(app: FastAPI) -> Settings:
    """Создаёт независимую тестовую конфигурацию авторизации."""

    settings = Settings(
        _env_file=None,
        admin_username="demo-admin",
        admin_password_hash=hash_password(PASSWORD),
        jwt_secret_key=SIGNING_KEY,
        jwt_expire_minutes=15,
    )

    # Подменяем рабочую конфигурацию тестовой
    app.dependency_overrides[get_settings] = lambda: settings

    return settings


def _get_token(client: TestClient) -> str:
    """Получает действительный JWT через HTTP-маршрут."""

    response = client.post(
        "/auth/token",
        json={
            "username": "demo-admin",
            "password": PASSWORD,
        },
    )

    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"

    return str(response.json()["access_token"])


def _make_token(
    settings: Settings,
    **overrides: object,
) -> str:
    """Создаёт JWT с возможностью изменения отдельных claims."""

    now = datetime.now(timezone.utc)

    payload: dict[str, object] = {
        "sub": "demo-admin",
        "role": "admin",
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "nbf": now,
        "exp": now + timedelta(minutes=5),
        "jti": str(uuid4()),
    }

    # Заменяем необходимые поля для негативных тестов
    payload.update(overrides)

    return jwt.encode(
        payload,
        SIGNING_KEY,
        algorithm="HS256",
    )


def test_password_hash_is_salted_and_verified() -> None:
    """Проверяет хеширование паролей и использование соли."""

    first = hash_password(PASSWORD)
    second = hash_password(PASSWORD)

    assert first != second
    assert PASSWORD not in first

    assert verify_password(PASSWORD, first)
    assert not verify_password("wrong-password", first)

    assert not verify_password(PASSWORD, "not-a-hash")

    assert not verify_password(
        PASSWORD,
        "pbkdf2_sha256$999999999$ab$cd",
    )


def test_token_issuance_contains_expected_claims(
    client: TestClient,
    auth_settings: Settings,
) -> None:
    """Проверяет выдачу JWT и содержимое его claims."""

    token = _get_token(client)

    payload = jwt.decode(
        token,
        SIGNING_KEY,
        algorithms=["HS256"],
        issuer=auth_settings.jwt_issuer,
        audience=auth_settings.jwt_audience,
    )

    assert payload["sub"] == "demo-admin"
    assert payload["role"] == "admin"
    assert payload["exp"] > payload["iat"]
    assert payload["jti"]

    assert PASSWORD not in token
    assert "password" not in payload


@pytest.mark.parametrize(
    "payload",
    [
        {
            "username": "demo-admin",
            "password": "wrong-password",
        },
        {
            "username": "wrong-name",
            "password": PASSWORD,
        },
        {
            "username": "администратор",
            "password": PASSWORD,
        },
    ],
)
def test_bad_credentials_are_rejected(
    client: TestClient,
    auth_settings: Settings,
    payload: dict[str, str],
) -> None:
    """Проверяет отклонение неправильных учётных данных."""

    response = client.post(
        "/auth/token",
        json=payload,
    )

    assert response.status_code == 401
    assert response.headers.get("WWW-Authenticate") == "Bearer"
    assert PASSWORD not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {
            "username": "demo-admin",
            "password": "",
        },
        {
            "username": "demo-admin",
        },
        {
            "username": "demo-admin",
            "password": PASSWORD,
            "role": "admin",
        },
    ],
)
def test_invalid_token_request_body(
    client: TestClient,
    auth_settings: Settings,
    payload: dict[str, str],
) -> None:
    """Проверяет валидацию тела HTTP-запроса."""

    response = client.post(
        "/auth/token",
        json=payload,
    )

    assert response.status_code == 422


def test_auth_unconfigured_fails_closed(
    app: FastAPI,
    client: TestClient,
) -> None:
    """Проверяет запрет доступа при отсутствии конфигурации."""

    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        admin_username="admin",
        jwt_secret_key=None,
        admin_password_hash=None,
    )

    response = client.post(
        "/auth/token",
        json={
            "username": "admin",
            "password": PASSWORD,
        },
    )

    assert response.status_code == 503

    assert client.delete("/history").status_code == 401

    response = client.delete(
        "/history",
        headers={"Authorization": "Bearer any"},
    )

    assert response.status_code == 503


def test_protected_routes_require_bearer(
    client: TestClient,
    auth_settings: Settings,
) -> None:
    """Проверяет обязательность Bearer-токена."""

    protected_routes = [
        ("GET", "/history"),
        ("DELETE", "/history"),
        ("GET", "/stats"),
    ]

    for method, path in protected_routes:
        # Запрос без заголовка Authorization
        response = client.request(method, path)

        assert response.status_code == 401

        # Запрос с неправильной схемой авторизации
        response = client.request(
            method,
            path,
            headers={"Authorization": "Basic fake"},
        )

        assert response.status_code == 401


@pytest.mark.parametrize(
    "invalid_claim",
    ["exp", "nbf", "aud", "iss", "sub"],
)
def test_invalid_claims_rejected(
    client: TestClient,
    auth_settings: Settings,
    invalid_claim: str,
) -> None:
    """Проверяет отклонение JWT с некорректными claims."""

    now = datetime.now(timezone.utc)

    invalid_values = {
        "exp": now - timedelta(minutes=2),
        "nbf": now + timedelta(minutes=10),
        "aud": "not-our-service",
        "iss": "unknown-issuer",
        "sub": "someone-else",
    }

    token = _make_token(
        auth_settings,
        **{invalid_claim: invalid_values[invalid_claim]},
    )

    response = client.get(
        "/history",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


def test_forged_signature_is_rejected(
    client: TestClient,
    auth_settings: Settings,
) -> None:
    """Проверяет отклонение JWT с неправильной подписью."""

    valid_token = _make_token(auth_settings)

    # Извлекаем claims тестового токена без проверки подписи
    payload = jwt.decode(
        valid_token,
        options={"verify_signature": False},
    )

    # Подписываем те же claims другим секретным ключом
    token = jwt.encode(
        payload,
        "another-testing-signing-key-longer-than-32-bytes",
        algorithm="HS256",
    )

    response = client.delete(
        "/history",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


def test_non_admin_role_gets_403(
    client: TestClient,
    auth_settings: Settings,
) -> None:
    """Проверяет запрет доступа для пользователя без прав admin."""

    token = _make_token(
        auth_settings,
        role="guest",
    )

    response = client.get(
        "/history",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 403


def test_rejected_token_does_not_clear_history(
    client: TestClient,
    repository: Mock,
    auth_settings: Settings,
) -> None:
    """Проверяет, что неправильный JWT не позволяет удалить историю."""

    response = client.delete(
        "/history",
        headers={"Authorization": "Bearer invalid"},
    )

    assert response.status_code == 401

    repository.clear_history.assert_not_called()


def test_valid_token_reaches_history_repository(
    client: TestClient,
    repository: Mock,
    auth_settings: Settings,
) -> None:
    """Проверяет доступ к репозиторию после успешной авторизации."""

    # Имитируем удаление трёх записей из базы данных
    repository.clear_history.return_value = 3

    token = _get_token(client)

    response = client.delete(
        "/history",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json() == {"deleted_count": 3}

    repository.clear_history.assert_called_once()


def test_openapi_declares_jwt_security(
    client: TestClient,
    auth_settings: Settings,
) -> None:
    """Проверяет наличие схемы JWT-авторизации в OpenAPI."""

    spec = client.get("/openapi.json").json()

    security_scheme = spec["components"]["securitySchemes"]["AdminJWT"]

    assert security_scheme["scheme"] == "bearer"

    assert spec["paths"]["/history"]["delete"]["security"] == [
        {"AdminJWT": []}
    ]