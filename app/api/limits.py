import time
import asyncio
from collections import OrderedDict

from starlette.responses import JSONResponse

from app.core.config import settings


class RequestLimitsMiddleware:
    def __init__(self, app):
        self.app = app
        self.clients = OrderedDict()
        self.active = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        now = time.monotonic()
        while self.clients and next(iter(self.clients.values()))[0] <= now - 60:
            self.clients.popitem(last=False)
        client = (scope.get("client") or ("unknown",))[0]
        since, count = self.clients.get(client, (now, 0))
        if count >= settings.rate_limit_per_minute:
            response = JSONResponse({"detail": "Слишком много запросов. Повторите через минуту."},
                                    429, headers={"Retry-After": str(max(1, int(60 - (now - since))))})
            return await response(scope, receive, send)
        if self.active >= settings.max_concurrent_requests:
            response = JSONResponse({"detail": "Сервис занят. Повторите чуть позже."}, 503,
                                    headers={"Retry-After": "2"})
            return await response(scope, receive, send)
        if len(self.clients) >= 10000 and client not in self.clients:
            response = JSONResponse({"detail": "Сервис занят. Повторите позже."}, 503)
            return await response(scope, receive, send)
        self.clients[client] = (since, count + 1)
        self.active += 1
        try:
            body = bytearray()
            deadline = time.monotonic() + 10
            while True:
                try:
                    event = await asyncio.wait_for(receive(), timeout=max(0.01, deadline - time.monotonic()))
                except TimeoutError:
                    response = JSONResponse({"detail": "Истекло время передачи запроса."}, 408)
                    return await response(scope, receive, send)
                if event["type"] == "http.disconnect":
                    return
                body.extend(event.get("body", b""))
                if len(body) > settings.max_request_bytes:
                    response = JSONResponse({"detail": "Слишком большой запрос."}, 413)
                    return await response(scope, receive, send)
                if not event.get("more_body", False):
                    break
            delivered = False

            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
        finally:
            self.active -= 1
