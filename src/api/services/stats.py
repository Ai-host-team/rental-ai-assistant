"""Статистика POST /forward в памяти одного экземпляра приложения."""

from collections import Counter, deque
from statistics import quantiles
from threading import Lock

from src.api.schemas.stats import StatsResponse


class ForwardStats:
    """Считаем все ответы с запуска, а квантили — по последним 1000 ответам."""

    def __init__(self) -> None:
        self._by_status: Counter[int] = Counter()
        self._durations_ms: deque[float] = deque(maxlen=1000)
        self._lock = Lock()

    def record(self, status_code: int, duration_ms: float) -> None:
        with self._lock:
            self._by_status[status_code] += 1
            self._durations_ms.append(duration_ms)

    def snapshot(self) -> StatsResponse:
        with self._lock:
            by_status = dict(self._by_status)
            durations = list(self._durations_ms)

        if len(durations) < 2:
            p50 = p95 = p99 = durations[0] if durations else None
        else:
            # Линейная интерполяция между минимумом (0%) и максимумом (100%).
            percentiles = quantiles(durations, n=100, method="inclusive")
            p50, p95, p99 = percentiles[49], percentiles[94], percentiles[98]

        return StatsResponse(
            total=sum(by_status.values()),
            by_status=by_status,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
        )
