import asyncio

from app.api.limits import RequestLimitsMiddleware
from app.core.config import settings


def test_concurrency_limit_releases_slot_after_completion(monkeypatch):
    monkeypatch.setattr(settings, "max_concurrent_requests", 1)

    async def scenario():
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def app(scope, receive, send):
            await receive()
            entered.set()
            await finish.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        middleware = RequestLimitsMiddleware(app)
        scope = {"type": "http", "method": "POST", "client": ("127.0.0.1", 1234)}
        output = []

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def send(event):
            output.append(event)

        first = asyncio.create_task(middleware(scope, receive, send))
        await entered.wait()
        await middleware(scope, receive, send)
        assert output[0]["status"] == 503
        finish.set()
        await first
        assert middleware.active == 0

    asyncio.run(scenario())


def test_disconnect_releases_slot():
    async def scenario():
        async def app(*args):
            raise AssertionError("Disconnected request must not reach endpoint")

        async def receive():
            return {"type": "http.disconnect"}

        async def send(event):
            raise AssertionError("No response after disconnect")

        middleware = RequestLimitsMiddleware(app)
        await middleware({"type": "http", "method": "POST"}, receive, send)
        assert middleware.active == 0

    asyncio.run(scenario())
