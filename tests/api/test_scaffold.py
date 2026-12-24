from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.core.config import Settings
from src.api.repositories.history import HistoryUnavailable
from src.api.schemas.history import HistoryPage, HistoryQuery
from src.api.schemas.predictions import ForwardRequest, ForwardResponse
from src.api.services.inference import ModelUnavailable, get_predictor


def test_public_info_and_docs(client: TestClient) -> None:
    assert client.get("/info").json()["description"]
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "post" in paths["/forward"]
    assert "post" in paths["/auth/token"]
    assert "get" in paths["/health"]
    for path, method in [("/history", "get"), ("/history", "delete"), ("/stats", "get")]:
        assert paths[path][method]["security"]


@pytest.mark.parametrize("text", ["", "   "])
def test_invalid_input(client: TestClient, text: str) -> None:
    assert client.post("/forward", json={"instruction": text}).status_code == 422


@pytest.mark.parametrize(
    "method,path", [("GET", "/history"), ("DELETE", "/history"), ("GET", "/stats")]
)
def test_requires_authentication(client: TestClient, method: str, path: str) -> None:
    assert client.request(method, path).status_code == 401


def test_unknown_token_cannot_delete(client: TestClient, repository: Mock) -> None:
    response = client.delete("/history", headers={"Authorization": "Bearer invalid"})
    assert response.status_code in {401, 403, 503}
    repository.clear_history.assert_not_called()


def test_forward(
    app: FastAPI, client: TestClient, repository: Mock, prediction: ForwardResponse
) -> None:
    request = ForwardRequest(instruction="Не работает Wi-Fi")
    predict = Mock(return_value=prediction)
    app.dependency_overrides[get_predictor] = lambda: predict

    response = client.post("/forward", json={"instruction": request.instruction})
    assert response.status_code == 200
    assert response.json() == prediction.model_dump(mode="json")
    predict.assert_called_once_with(request)
    repository.save_prediction.assert_called_once_with(request, prediction)


def test_model_failure(app: FastAPI, client: TestClient, repository: Mock) -> None:
    app.dependency_overrides[get_predictor] = lambda: Mock(side_effect=ModelUnavailable())
    assert client.post("/forward", json={"instruction": "Где ключ?"}).status_code == 503
    repository.save_prediction.assert_not_called()


def test_filters(admin_client: TestClient, repository: Mock) -> None:
    repository.list_predictions.return_value = HistoryPage(items=[], total=0)
    response = admin_client.get("/history?needs_escalation=0&priority=low&limit=5&offset=2")
    assert response.status_code == 200
    repository.list_predictions.assert_called_once_with(
        HistoryQuery(needs_escalation=0, priority="low", limit=5, offset=2)
    )
    assert admin_client.get("/history?limit=0").status_code == 422


def test_delete(admin_client: TestClient, repository: Mock) -> None:
    repository.clear_history.return_value = 2
    assert admin_client.delete("/history").json() == {"deleted_count": 2}
    repository.clear_history.assert_called_once_with()


def test_storage_failure(admin_client: TestClient, repository: Mock) -> None:
    repository.list_predictions.side_effect = HistoryUnavailable("private database error")
    response = admin_client.get("/history")
    assert response.status_code == 503
    assert "private" not in response.text


@pytest.mark.parametrize(
    "database_url",
    [None, "invalid-url", "sqlite:///:memory:"],
    ids=["not-configured", "invalid-url", "missing-table"],
)
def test_unavailable_database(
    app: FastAPI,
    client: TestClient,
    auth_settings: Settings,
    admin_headers: dict[str, str],
    prediction: ForwardResponse,
    database_url: str | None,
) -> None:
    """Настоящие сессия и репозиторий не должны скрывать ошибки входа и авторизации."""
    auth_settings.database_url = database_url
    service = Mock()
    service.predict.return_value = prediction.model_dump(mode="json")
    app.state.inference_service = service

    assert client.post("/forward", json={"instruction": " "}).status_code == 422
    service.predict.assert_not_called()
    assert client.delete("/history").status_code == 401
    assert client.get("/health").status_code == 503
    response = client.post("/forward", json={"instruction": "Где ключ?"})
    assert response.status_code == 503
    assert response.json() == {"detail": "История недоступна"}
    for method in ("GET", "DELETE"):
        response = client.request(method, "/history", headers=admin_headers)
        assert response.status_code == 503
        assert response.json() == {"detail": "История недоступна"}
    assert client.get("/stats", headers=admin_headers).json()["by_status"] == {"422": 1, "503": 1}
