from pydantic import BaseModel, Field


class StatsResponse(BaseModel):
    total: int = Field(description="Общее число ответов с запуска процесса", examples=[3])
    by_status: dict[int, int] = Field(
        description="Число ответов по HTTP-кодам", examples=[{"200": 2, "422": 1}]
    )
    p50_ms: float | None = Field(description="Медиана времени обработки, мс", examples=[20.0])
    p95_ms: float | None = Field(
        description="95-й процентиль времени обработки, мс", examples=[29.0]
    )
    p99_ms: float | None = Field(
        description="99-й процентиль времени обработки, мс", examples=[29.8]
    )
