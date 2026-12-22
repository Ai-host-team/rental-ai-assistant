"""Общие настройки и вход через JWT для тестов API."""

from fastapi.testclient import TestClient
from pydantic_settings import SettingsConfigDict

from src.api.core.config import Settings

# Тестовые данные, не связанные с реальными секретами приложения
PASSWORD = "a-correct-long-demo-password"
SIGNING_KEY = "local-test-jwt-secret-with-at-least-32-characters!"


class IsolatedSettings(Settings):
    """Тесты не должны загружать локальный .env разработчика."""

    model_config = SettingsConfigDict(env_file=None)


def get_token(client: TestClient) -> str:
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
