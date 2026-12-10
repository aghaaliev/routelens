import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from starlette.types import ASGIApp, Message, Scope

CLIENT_TIMEOUT = 5
CHAT_PATH = "/v1/chat/completions"
CHAT_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": "Bearer gateway-test-key",
}


class ASGIExchange:
    def __init__(
        self, app: ASGIApp, payload: dict[str, object], spec_version: str
    ) -> None:
        self.messages: list[Message] = []
        self._incoming: asyncio.Queue[Message] = asyncio.Queue()
        self._outgoing: asyncio.Queue[Message] = asyncio.Queue()
        self._incoming.put_nowait(
            {
                "type": "http.request",
                "body": json.dumps(payload).encode(),
                "more_body": False,
            }
        )
        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec_version},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": CHAT_PATH,
            "raw_path": CHAT_PATH.encode(),
            "root_path": "",
            "query_string": b"",
            "headers": [
                (name.lower().encode(), value.encode())
                for name, value in CHAT_HEADERS.items()
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("test", 80),
        }
        self._task = asyncio.ensure_future(app(scope, self._incoming.get, self._send))

    async def _send(self, message: Message) -> None:
        self.messages.append(message)
        self._outgoing.put_nowait(message)

    async def next_message(self) -> Message:
        return await asyncio.wait_for(self._outgoing.get(), CLIENT_TIMEOUT)

    def disconnect(self) -> None:
        self._incoming.put_nowait({"type": "http.disconnect"})

    async def wait_closed(self) -> None:
        await asyncio.wait_for(asyncio.shield(self._task), CLIENT_TIMEOUT)

    async def close(self) -> None:
        if not self._task.done():
            self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task


@asynccontextmanager
async def asgi_exchange(
    app: ASGIApp, payload: dict[str, object], *, spec_version: str = "2.4"
) -> AsyncIterator[ASGIExchange]:
    # HTTPX's ASGI transport combines body messages before exposing them to a client.
    exchange = ASGIExchange(app, payload, spec_version)
    try:
        yield exchange
    finally:
        await exchange.close()
