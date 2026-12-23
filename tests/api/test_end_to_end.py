"""Сценарий приёмки API с настоящим JWT, без внешней БД и загрузки моделей."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.schemas.predictions import ForwardRequest, ForwardResponse
from src.api.services.inference import get_predictor
from src.ml.decision_engine import RoutingDecision

from .auth_helpers import get_token

WIFI = "Не работает Wi-Fi в номере"
PARKING = "Где можно припарковаться?"


@pytest.fixture
def stub_predictor(app: FastAPI, prediction: ForwardResponse) -> None:
    answers = {
        WIFI: prediction,
        PARKING: ForwardResponse(
            intent="book_parking_space",
            category="PARKING_SPACE",
            priority="low",
            needs_escalation=0,
            model_versions=prediction.model_versions,
            routing=RoutingDecision(action="clarify", reason="missing_policy_context"),
            experimental_only=True,
        ),
    }

    def predict(request: ForwardRequest) -> ForwardResponse:
        return answers[request.instruction]

    app.dependency_overrides[get_predictor] = lambda: predict


@pytest.mark.usefixtures("auth_settings", "memory_repository", "stub_predictor")
def test_guest_requests_and_admin_history(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    info = client.get("/info")
    assert info.status_code == 200
    assert len(info.json()["models"]) == 3
    # В изолированном тесте нет подключения к PostgreSQL и загрузки моделей.
    health = client.get("/health")
    if health.status_code == 503:
        assert health.json()["detail"]
    else:
        assert health.status_code == 200
        assert health.json()["status"] == "ready"

    assert client.post("/forward", json={"instruction": ""}).status_code == 422
    wifi = client.post("/forward", json={"instruction": WIFI})
    parking = client.post("/forward", json={"instruction": PARKING})
    assert wifi.status_code == parking.status_code == 200
    assert wifi.json()["priority"] != parking.json()["priority"]

    headers = {"Authorization": f"Bearer {get_token(client)}"}
    history = client.get("/history", headers=headers)
    assert history.status_code == 200
    items = history.json()["items"]
    assert history.json()["total"] == len(items) == 2
    assert [item["instruction"] for item in items] == [PARKING, WIFI]
    assert [item["result"] for item in items] == [parking.json(), wifi.json()]
    assert items[0]["id"] != items[1]["id"]

    filtered = client.get("/history", headers=headers, params={"priority": wifi.json()["priority"]})
    assert filtered.status_code == 200
    assert filtered.json() == {"items": [items[1]], "total": 1}
    for offset, item in enumerate(items):
        page = client.get("/history", headers=headers, params={"limit": 1, "offset": offset})
        assert page.status_code == 200
        assert page.json() == {"items": [item], "total": 2}

    response = client.get("/stats", headers=headers)
    assert response.status_code == 200
    stats = response.json()
    assert stats["total"] == 3
    assert stats["by_status"] == {"200": 2, "422": 1}
    assert 0 <= stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]

    assert client.delete("/history").status_code == 401
    assert client.get("/history", headers=headers).json() == history.json()
    deleted = client.delete("/history", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted_count": 2}
    assert client.get("/history", headers=headers).json() == {"items": [], "total": 0}
    assert client.get("/stats", headers=headers).json() == stats
