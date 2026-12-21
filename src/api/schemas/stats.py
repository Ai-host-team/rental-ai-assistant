from pydantic import BaseModel


class StatsResponse(BaseModel):
    total: int
    by_status: dict[int, int]
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
