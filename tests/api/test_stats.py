from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.repositories.history import HistoryUnavailable
from src.api.schemas.predictions import ForwardRequest, ForwardResponse
from src.api.schemas.stats import StatsResponse
from src.api.services.inference import ModelUnavailable, get_predictor
from src.api.services.stats import ForwardStats


def test_empty_stats() -> None:
    assert ForwardStats().snapshot() == StatsResponse(
        total=0, by_status={}, p50_ms=None, p95_ms=None, p99_ms=None
    )


def test_single_response() -> None:
    stats = ForwardStats()
    stats.record(422, 2.5)

    assert stats.snapshot() == StatsResponse(
        total=1, by_status={422: 1}, p50_ms=2.5, p95_ms=2.5, p99_ms=2.5
    )


def test_percentiles_include_errors() -> None:
    stats = ForwardStats()
    stats.record(200, 30)
    stats.record(422, 10)
    stats.record(200, 20)
    stats.record(503, 50)
    stats.record(200, 40)

    assert stats.snapshot() == StatsResponse(
        total=5, by_status={200: 3, 422: 1, 503: 1}, p50_ms=30, p95_ms=48, p99_ms=49.6
    )


def test_only_durations_expire_after_1000_responses() -> None:
    stats = ForwardStats()
    stats.record(503, 1)
    for duration_ms in range(2, 1002):
        stats.record(200, duration_ms)

    assert stats.snapshot() == StatsResponse(
        total=1001, by_status={503: 1, 200: 1000}, p50_ms=501.5, p95_ms=951.05, p99_ms=991.01
    )


def test_forward_timing_includes_history(
    app: FastAPI, client: TestClient, repository: Mock, prediction: ForwardResponse
) -> None:
    now_ns = 1_000_000_000

    def predict(request: ForwardRequest) -> ForwardResponse:
        nonlocal now_ns
        now_ns += 10_000_000
        return prediction

    def save(request: ForwardRequest, result: ForwardResponse) -> None:
        nonlocal now_ns
        now_ns += 2_500_000

    app.dependency_overrides[get_predictor] = lambda: predict
    repository.save_prediction.side_effect = save
    with patch("src.api.middleware.perf_counter_ns", lambda: now_ns):
        response = client.post("/forward", json={"instruction": "Не работает Wi-Fi"})

    assert response.status_code == 200
    assert app.state.forward_stats.snapshot() == StatsResponse(
        total=1, by_status={200: 1}, p50_ms=12.5, p95_ms=12.5, p99_ms=12.5
    )


def test_forward_counts_validation_model_and_storage_errors(
    app: FastAPI, client: TestClient, repository: Mock, prediction: ForwardResponse
) -> None:
    predict = Mock(side_effect=[ModelUnavailable(), prediction])
    app.dependency_overrides[get_predictor] = lambda: predict
    repository.save_prediction.side_effect = HistoryUnavailable()
    payload = {"instruction": "Не работает Wi-Fi"}

    assert client.post("/forward", json={"instruction": " "}).status_code == 422
    assert client.post("/forward", json=payload).status_code == 503
    assert client.post("/forward", json=payload).status_code == 503
    repository.save_prediction.assert_called_once()
    stats = app.state.forward_stats.snapshot()
    assert stats.total == 3
    assert stats.by_status == {422: 1, 503: 2}


def test_unhandled_error_counted_once(app: FastAPI, repository: Mock) -> None:
    app.dependency_overrides[get_predictor] = lambda: Mock(side_effect=RuntimeError())
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post("/forward", json={"instruction": "Где ключ?"}).status_code == 500
    assert app.state.forward_stats.snapshot().by_status == {500: 1}


def test_other_requests_do_not_affect_stats(app: FastAPI, client: TestClient) -> None:
    client.get("/info")
    client.get("/forward")
    client.post("/auth/token", json={})
    client.get("/stats")
    assert app.state.forward_stats.snapshot().total == 0


def test_stats_before_first_forward(admin_client: TestClient) -> None:
    response = admin_client.get("/stats")
    assert response.status_code == 200
    assert response.json() == {
        "total": 0,
        "by_status": {},
        "p50_ms": None,
        "p95_ms": None,
        "p99_ms": None,
    }


def test_stats_after_forward_requests(
    app: FastAPI, admin_client: TestClient, repository: Mock, prediction: ForwardResponse
) -> None:
    predict = Mock(side_effect=[prediction, ModelUnavailable()])
    app.dependency_overrides[get_predictor] = lambda: predict
    payload = {"instruction": "Не работает Wi-Fi"}

    # Начало и конец каждого запроса в наносекундах. Длительности — 10, 20 и 30 мс.
    times_ns = [0, 10_000_000, 10_000_000, 30_000_000, 30_000_000, 60_000_000]
    with patch("src.api.middleware.perf_counter_ns", side_effect=times_ns):
        assert admin_client.post("/forward", json={"instruction": ""}).status_code == 422
        assert admin_client.post("/forward", json=payload).status_code == 200
        assert admin_client.post("/forward", json=payload).status_code == 503

    response = admin_client.get("/stats")
    assert response.status_code == 200
    assert response.json() == {
        "total": 3,
        "by_status": {"200": 1, "422": 1, "503": 1},
        "p50_ms": 20.0,
        "p95_ms": 29.0,
        "p99_ms": 29.8,
    }
    assert admin_client.get("/stats").json() == response.json()


def test_stats_rejects_unknown_token(client: TestClient) -> None:
    response = client.get("/stats", headers={"Authorization": "Bearer invalid"})
    assert response.status_code in {401, 403, 503}
    assert "by_status" not in response.json()
