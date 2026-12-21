from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.repositories.history import HistoryUnavailable
from src.api.schemas.history import HistoryPage, HistoryQuery
from src.api.schemas.predictions import ForwardRequest, ForwardResponse, ModelVersions
from src.api.services.inference import ModelUnavailable, get_predictor
from src.ml.decision_engine import RoutingDecision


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


def test_forward(app: FastAPI, client: TestClient, repository: Mock) -> None:
    request = ForwardRequest(instruction="Не работает Wi-Fi")
    result = ForwardResponse(
        intent="wifi_problem",
        category="MAINTENANCE",
        needs_escalation=1,
        priority="medium",
        model_versions=ModelVersions(intent="test", priority="test", escalation="test"),
        routing=RoutingDecision(action="handoff_staff", reason="model_escalation"),
        experimental_only=True,
    )
    predict = Mock(return_value=result)
    app.dependency_overrides[get_predictor] = lambda: predict

    response = client.post("/forward", json={"instruction": request.instruction})
    assert response.status_code == 200
    assert response.json() == result.model_dump(mode="json")
    predict.assert_called_once_with(request)
    repository.save_prediction.assert_called_once_with(request, result)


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
