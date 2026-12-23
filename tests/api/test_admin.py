"""Проверка очистки истории с настоящим JWT и изолированным репозиторием."""

from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api.repositories.history import HistoryUnavailable
from src.api.schemas.predictions import ForwardRequest, ForwardResponse


def test_clear_history_requires_admin_and_preserves_stats(
    client: TestClient,
    admin_headers: dict[str, str],
    memory_repository: Mock,
    prediction: ForwardResponse,
) -> None:
    for text in ("Нет Wi-Fi", "Не работает интернет"):
        memory_repository.save_prediction(ForwardRequest(instruction=text), prediction)

    before = client.get("/history", headers=admin_headers)
    assert before.status_code == 200
    assert before.json()["total"] == 2
    assert client.delete("/history").status_code == 401
    assert client.delete("/history", headers={"Authorization": "Bearer invalid"}).status_code == 401
    memory_repository.clear_history.assert_not_called()
    assert client.get("/history", headers=admin_headers).json() == before.json()

    assert client.post("/forward", json={"instruction": ""}).status_code == 422
    stats = client.get("/stats", headers=admin_headers).json()
    assert stats["total"] == 1

    deleted = client.delete("/history", headers=admin_headers)
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted_count": 2}
    memory_repository.clear_history.assert_called_once_with()
    assert client.get("/history", headers=admin_headers).json() == {"items": [], "total": 0}

    repeated = client.delete("/history", headers=admin_headers)
    assert repeated.status_code == 200
    assert repeated.json() == {"deleted_count": 0}
    assert client.get("/stats", headers=admin_headers).json() == stats


def test_clear_history_storage_failure(admin_client: TestClient, repository: Mock) -> None:
    repository.clear_history.side_effect = HistoryUnavailable("private database error")
    response = admin_client.delete("/history")
    assert response.status_code == 503
    assert response.json() == {"detail": "История недоступна"}
