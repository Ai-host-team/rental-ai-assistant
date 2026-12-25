import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.api.repositories.history import (
    HistoryRepository,
    HistoryUnavailable,
    get_history_repository,
)
from src.api.schemas.predictions import ForwardRequest, ForwardResponse
from src.api.services import inference
from src.ml.contracts import GuestRequest

BODY = {"instruction": "Не работает Wi-Fi", "property_type": "hotel", "guest_stage": "during"}
PREDICTION = {
    "intent": "wifi_problem",
    "category": "MAINTENANCE",
    "needs_escalation": 1,
    "priority": "medium",
    "model_versions": {"intent": "1.1.0", "escalation": "1.0.0", "priority": "1.0.0"},
    "routing": {"action": "handoff_staff", "reason": "model_escalation", "escalation_applied": 1},
    "experimental_only": True,
}


def test_missing_nlp_pipeline_fails_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deserialization can succeed even when a dependency required by predict is missing.
    module = Mock()
    service = module.MLService.load.return_value
    service.predict.return_value = {"error": {"message": "missing spaCy model"}}
    monkeypatch.setattr(inference, "importlib", Mock(import_module=Mock(return_value=module)))
    app = api_main.create_app()
    repository = Mock(spec_set=HistoryRepository)
    app.dependency_overrides[get_history_repository] = lambda: repository

    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert app.state.forward_stats.snapshot().total == 0
        service.predict.assert_called_once()
        repository.save_prediction.assert_not_called()


def test_lifespan_loads_once_and_forward_saves_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            {
                "intent": "intent_semantic",
                "intent_alternative": "intent_classical",
                "escalation": "escalation",
                "priority": "priority",
            }
        )
    )
    service = Mock()
    service.predict.return_value = PREDICTION
    loader = Mock(return_value=service)
    monkeypatch.setattr(api_main, "load_inference_service", loader)
    app = api_main.create_app(path)
    repository = Mock(spec_set=HistoryRepository)
    app.dependency_overrides[get_history_repository] = lambda: repository
    loader.assert_not_called()

    with TestClient(app) as client:
        assert client.get("/info").json()["models"] == ["intent_semantic", "escalation", "priority"]
        assert client.get("/health").json() == {"status": "ready"}
        repository.check_ready.assert_called_once_with()
        for _ in range(2):
            response = client.post("/forward", json=BODY)
            assert response.status_code == 200
            assert response.json()["model_versions"] == PREDICTION["model_versions"]
            assert response.json()["routing"]["action"] == "handoff_staff"
        loader.assert_called_once_with(path)
        assert service.predict.call_count == 2
        service.predict.assert_called_with(
            GuestRequest(
                instruction=BODY["instruction"], property_type="hotel", guest_stage="during"
            )
        )
        assert repository.save_prediction.call_count == 2
        repository.save_prediction.assert_called_with(
            ForwardRequest.model_validate(BODY), ForwardResponse.model_validate(PREDICTION)
        )

    assert app.state.inference_service is None


def test_failed_startup_keeps_info_and_validation_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            {"intent": "intent_classical", "escalation": "escalation", "priority": "priority"}
        )
    )
    loader = Mock(side_effect=FileNotFoundError("internal model path"))
    monkeypatch.setattr(api_main, "load_inference_service", loader)
    app = api_main.create_app(path)
    repository = Mock(spec_set=HistoryRepository)
    app.dependency_overrides[get_history_repository] = lambda: repository

    with TestClient(app) as client:
        assert client.get("/info").status_code == 200
        assert client.get("/health").status_code == 503
        repository.check_ready.assert_not_called()
        for payload in (
            {"instruction": " "},
            {**BODY, "language": "en"},
            {**BODY, "stage": "during"},
        ):
            assert client.post("/forward", json=payload).status_code == 422
        result = client.post("/forward", json=BODY)
        assert result.status_code == 503
        assert result.json()["routing"]["action"] == "manual_review"
        assert "internal model path" not in result.text
        repository.save_prediction.assert_not_called()
        loader.assert_called_once_with(path)


@pytest.mark.parametrize("failure", ["returned_error", "exception", "invalid_payload"])
def test_prediction_failure_is_not_saved(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    service = Mock()
    if failure == "returned_error":
        service.predict.return_value = {"error": {"message": "private detail"}}
    elif failure == "exception":
        service.predict.side_effect = RuntimeError("private detail")
    else:
        service.predict.return_value = {"intent": "wifi_problem"}
    monkeypatch.setattr(api_main, "load_inference_service", Mock(return_value=service))
    app = api_main.create_app()
    repository = Mock(spec_set=HistoryRepository)
    app.dependency_overrides[get_history_repository] = lambda: repository

    with TestClient(app) as client:
        result = client.post("/forward", json=BODY)
        assert result.status_code == 503
        assert result.json()["routing"]["action"] == "manual_review"
        assert result.json()["routing"]["execution_status"] == "not_executed"
        assert "private detail" not in result.text
        repository.save_prediction.assert_not_called()


def test_database_unavailable_reports_503(monkeypatch: pytest.MonkeyPatch) -> None:
    service = Mock()
    service.predict.return_value = PREDICTION
    monkeypatch.setattr(api_main, "load_inference_service", Mock(return_value=service))
    app = api_main.create_app()
    repository = Mock(spec_set=HistoryRepository)
    repository.check_ready.side_effect = HistoryUnavailable("internal database error")
    repository.save_prediction.side_effect = HistoryUnavailable("internal database error")
    app.dependency_overrides[get_history_repository] = lambda: repository

    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        repository.check_ready.assert_called_once_with()
        response = client.post("/forward", json=BODY)
        assert response.status_code == 503
        assert response.json() == {"detail": "История недоступна"}
        repository.save_prediction.assert_called_once()
