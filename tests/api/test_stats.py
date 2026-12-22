from src.api.schemas.stats import StatsResponse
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
