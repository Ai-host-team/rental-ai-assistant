"""Замер времени обработки POST /forward до начала отправки ответа."""

from time import perf_counter_ns

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.api.services.stats import ForwardStats


class ForwardStatsMiddleware:
    def __init__(self, app: ASGIApp, stats: ForwardStats) -> None:
        self.app = app
        self.stats = stats

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/forward":
            await self.app(scope, receive, send)
            return

        started_ns = perf_counter_ns()
        response_started = False

        def record(status: int) -> None:
            self.stats.record(status, (perf_counter_ns() - started_ns) / 1_000_000)

        async def send_with_stats(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                record(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_with_stats)
        except Exception:
            # Необработанную ошибку превратит в 500 внешний обработчик Starlette.
            if not response_started:
                record(500)
            raise
