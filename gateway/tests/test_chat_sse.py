import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator

import httpx
import pytest
import respx
from fastapi import FastAPI

from gateway.app import create_app
from gateway.app.contracts import APIErrorEnvelope, ChatCompletionChunk
from gateway.app.settings import Settings
from gateway.app.telemetry import TelemetryStore
from gateway.tests.asgi import CHAT_HEADERS, CHAT_PATH, CLIENT_TIMEOUT, asgi_exchange

UPSTREAM_URL = "https://provider.test/v1/chat/completions"
UPSTREAM_HEADERS = {"Content-Type": "text/event-stream"}
UPSTREAM_METADATA = {
    "id": "chatcmpl-upstream",
    "object": "chat.completion.chunk",
    "created": 1_730_000_000,
    "model": "model-a",
}
REQUEST = {
    "model": "routelens-auto",
    "messages": [{"role": "user", "content": "What is the forecast?"}],
    "stream": True,
}
USAGE = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
DONE = b"data: [DONE]\n\n"
PRIVATE_DATA = "private upstream data"


def _frame(fields: dict[str, object], *, newline: str = "\n") -> bytes:
    body = json.dumps({**UPSTREAM_METADATA, **fields}, ensure_ascii=False)
    return f"data: {body}{newline}{newline}".encode()


def _choice(
    delta: dict[str, object], finish_reason: str | None = None, *, newline: str = "\n"
) -> bytes:
    return _frame(
        {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]},
        newline=newline,
    )


def _payloads(data: bytes) -> list[bytes]:
    *frames, trailing = data.split(b"\n\n")
    assert trailing == b""
    assert all(frame.startswith(b"data: ") and b"\n" not in frame for frame in frames)
    return [frame.removeprefix(b"data: ") for frame in frames]


class ProviderStream(httpx.AsyncByteStream):
    def __init__(self, data: AsyncGenerator[bytes, None]) -> None:
        self._data = data
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._data:
            yield chunk

    async def aclose(self) -> None:
        await self._data.aclose()
        self.closed = True


def _app(settings: Settings, store: TelemetryStore) -> FastAPI:
    return create_app(settings, telemetry_store=store, clock=lambda: 100.0)


@pytest.mark.asyncio
@respx.mock
async def test_frames_reach_client_while_later_upstream_frames_are_blocked(
    gateway_settings: Settings, telemetry_store: TelemetryStore
) -> None:
    release_content = asyncio.Event()
    release_finish = asyncio.Event()

    async def produce() -> AsyncGenerator[bytes, None]:
        yield b": provider heartbeat\r\n\r\n"
        yield _choice({"role": "assistant"}, newline="\r\n")
        await release_content.wait()
        text = _choice({"content": "Salam, Bakı!"})
        split = text.index("ı".encode()) + 1
        yield text[:split]
        yield text[split:]
        await release_finish.wait()
        yield _choice({}, "stop") + DONE

    stream = ProviderStream(produce())
    route = respx.post(UPSTREAM_URL).mock(
        return_value=httpx.Response(200, headers=UPSTREAM_HEADERS, stream=stream)
    )
    app = _app(gateway_settings, telemetry_store)

    async with (
        app.router.lifespan_context(app),
        asgi_exchange(app, REQUEST) as exchange,
    ):
        start = await exchange.next_message()
        assert start["type"] == "http.response.start"
        assert start["status"] == 200
        headers = httpx.Headers(start["headers"])
        assert headers["content-type"].split(";")[0] == "text/event-stream"
        assert headers["cache-control"] == "no-cache"
        first = await exchange.next_message()
        assert first["type"] == "http.response.body"
        assert first["more_body"] is True
        (role_payload,) = _payloads(first["body"])
        role = ChatCompletionChunk.model_validate_json(role_payload)
        assert role.choices[0].delta.role == "assistant"
        assert role.choices[0].finish_reason is None
        assert "usage" not in role.model_fields_set
        assert not release_content.is_set()

        release_content.set()
        next_message = await exchange.next_message()
        assert next_message["type"] == "http.response.body"
        assert next_message["more_body"] is True
        (content_payload,) = _payloads(next_message["body"])
        content = ChatCompletionChunk.model_validate_json(content_payload)
        assert content.choices[0].delta.content == "Salam, Bakı!"
        assert not release_finish.is_set()

        release_finish.set()
        await exchange.wait_closed()
        tail = b"".join(message["body"] for message in exchange.messages[3:])

    assert route.call_count == 1
    (finish_payload, done) = _payloads(tail)
    assert done == b"[DONE]"
    assert stream.closed
    finish = ChatCompletionChunk.model_validate_json(finish_payload)
    assert finish.choices[0].delta.model_dump(exclude_unset=True) == {}
    assert finish.choices[0].finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("include_usage", "provider_reports_usage"),
    [(True, True), (True, False), (False, True)],
    ids=["usage-included", "no-provider-usage", "usage-disabled"],
)
@respx.mock
async def test_tool_deltas_keep_order_and_usage_precedes_one_done(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    include_usage: bool,
    provider_reports_usage: bool,
) -> None:
    forecast_initial = {
        "index": 0,
        "id": "call_forecast",
        "type": "function",
        "function": {"name": "fore", "arguments": '{"city":'},
    }
    time_initial = {
        "index": 1,
        "id": "call_time",
        "type": "function",
        "function": {"name": "time", "arguments": "{"},
    }
    forecast_final = {"index": 0, "function": {"name": "cast", "arguments": '"Baku"}'}}
    time_final = {"index": 1, "function": {"arguments": "}"}}
    expected_deltas: list[dict[str, object]] = [
        {"role": "assistant"},
        {"content": "I will check. "},
        {"tool_calls": [forecast_initial, time_initial]},
        {"tool_calls": [forecast_final]},
        {"tool_calls": [time_final]},
    ]
    upstream = b"".join(_choice(delta) for delta in expected_deltas[:-1])
    upstream += _choice(expected_deltas[-1], "tool_calls")
    if provider_reports_usage:
        upstream += _frame({"choices": [], "usage": USAGE})
    route = respx.post(UPSTREAM_URL).mock(
        return_value=httpx.Response(
            200, headers=UPSTREAM_HEADERS, content=upstream + DONE
        )
    )
    request = {
        **REQUEST,
        "tools": [
            {"type": "function", "function": {"name": "forecast"}},
            {"type": "function", "function": {"name": "time"}},
        ],
        "stream_options": {"include_usage": include_usage},
    }

    app = _app(gateway_settings, telemetry_store)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        response = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=request)

    assert response.status_code == 200
    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content)["stream"] is True
    payloads = _payloads(response.content)
    assert payloads[-1] == b"[DONE]"
    assert payloads.count(b"[DONE]") == 1
    chunks = [
        ChatCompletionChunk.model_validate_json(payload) for payload in payloads[:-1]
    ]
    assert {chunk.model for chunk in chunks} == {"model-a"}
    assert len({(chunk.id, chunk.created) for chunk in chunks}) == 1
    assert chunks[0].id != UPSTREAM_METADATA["id"]
    choices = [chunk.choices[0] for chunk in chunks if chunk.choices]
    assert [choice.delta.model_dump(exclude_unset=True) for choice in choices] == [
        *expected_deltas,
        {},
    ]
    assert [choice.finish_reason for choice in choices] == [None] * len(
        expected_deltas
    ) + ["tool_calls"]
    if include_usage and provider_reports_usage:
        usage_chunk = chunks.pop()
        assert usage_chunk.choices == []
        assert usage_chunk.usage is not None
        assert usage_chunk.usage.model_dump(exclude_unset=True) == USAGE
    assert len(chunks) == len(choices)
    assert all(chunk.usage is None for chunk in chunks)
    assert all(("usage" in chunk.model_fields_set) == include_usage for chunk in chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "body", "status", "code"),
    [
        (200, b"data: private upstream data\n\n", 502, "provider_error"),
        (429, b"private upstream data", 503, "provider_unavailable"),
        (408, b"private upstream data", 504, "provider_timeout"),
    ],
    ids=["malformed-first-event", "provider-rate-limit", "provider-timeout"],
)
@respx.mock
async def test_error_before_first_choice_uses_json_status(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    upstream_status: int,
    body: bytes,
    status: int,
    code: str,
) -> None:
    route = respx.post(UPSTREAM_URL).mock(
        return_value=httpx.Response(
            upstream_status, headers=UPSTREAM_HEADERS, content=body
        )
    )
    app = _app(gateway_settings, telemetry_store)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        response = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)

    assert route.call_count == 1
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    assert PRIVATE_DATA not in response.text
    error = APIErrorEnvelope.model_validate_json(response.content).error
    assert error.code == code
    assert error.type == "server_error"
    assert error.param is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "code"),
    [
        ("malformed", "provider_error"),
        ("premature-eof", "provider_error"),
        ("idle", "provider_timeout"),
    ],
)
@respx.mock
async def test_upstream_failure_after_commit_emits_error_without_done(
    gateway_settings: Settings, telemetry_store: TelemetryStore, failure: str, code: str
) -> None:
    async def produce() -> AsyncGenerator[bytes, None]:
        yield _choice({"role": "assistant"})
        yield _choice({"content": "partial answer"})
        if failure == "malformed":
            yield f"data: {PRIVATE_DATA}\n\n".encode()
        elif failure == "idle":
            raise httpx.ReadTimeout(PRIVATE_DATA)
        else:
            yield _choice({}, "stop")

    stream = ProviderStream(produce())
    route = respx.post(UPSTREAM_URL).mock(
        return_value=httpx.Response(200, headers=UPSTREAM_HEADERS, stream=stream)
    )
    app = _app(gateway_settings, telemetry_store)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        response = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)

    assert route.call_count == 1
    assert response.status_code == 200
    assert stream.closed
    assert PRIVATE_DATA not in response.text
    *choices, error_payload = _payloads(response.content)
    assert len(choices) == (3 if failure == "premature-eof" else 2)
    assert b"[DONE]" not in choices
    chunks = [ChatCompletionChunk.model_validate_json(payload) for payload in choices]
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[1].choices[0].delta.content == "partial answer"
    error = APIErrorEnvelope.model_validate_json(error_payload).error
    assert error.code == code
    assert error.type == "server_error"
    assert error.param is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "committed", [False, True], ids=["first-choice", "stream-idle"]
)
@respx.mock
async def test_late_choice_expires_the_gateway_budget(
    gateway_settings: Settings, telemetry_store: TelemetryStore, committed: bool
) -> None:
    now = 100.0
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def produce() -> AsyncGenerator[bytes, None]:
        if committed:
            yield _choice({"role": "assistant"})
        waiting.set()
        await release.wait()
        yield _choice({"content": "late answer"})

    stream = ProviderStream(produce())
    route = respx.post(UPSTREAM_URL).mock(
        return_value=httpx.Response(200, headers=UPSTREAM_HEADERS, stream=stream)
    )
    app = create_app(
        gateway_settings, telemetry_store=telemetry_store, clock=lambda: now
    )

    async with (
        app.router.lifespan_context(app),
        asgi_exchange(app, REQUEST) as exchange,
    ):
        await asyncio.wait_for(waiting.wait(), CLIENT_TIMEOUT)
        assert len(exchange.messages) == (2 if committed else 0)
        budget = (
            gateway_settings.provider_stream_idle_timeout_ms
            if committed
            else gateway_settings.provider_first_chunk_timeout_ms
        )
        now += budget / 1000 + 1
        release.set()
        await exchange.wait_closed()

    assert route.call_count == 1
    assert stream.closed
    assert exchange.messages[0]["status"] == (200 if committed else 504)
    assert b"late answer" not in exchange.messages[-1]["body"]
    body = exchange.messages[-1]["body"]
    (error_payload,) = _payloads(body) if committed else (body,)
    assert (
        APIErrorEnvelope.model_validate_json(error_payload).error.code
        == "provider_timeout"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "committed", [False, True], ids=["before-headers", "after-headers"]
)
@respx.mock
async def test_client_disconnect_cancels_blocked_upstream_without_error_frame(
    gateway_settings: Settings, telemetry_store: TelemetryStore, committed: bool
) -> None:
    waiting = asyncio.Event()
    cancelled = asyncio.Event()

    async def produce() -> AsyncGenerator[bytes, None]:
        if committed:
            yield _choice({"role": "assistant"})
        waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    stream = ProviderStream(produce())
    route = respx.post(UPSTREAM_URL).mock(
        return_value=httpx.Response(200, headers=UPSTREAM_HEADERS, stream=stream)
    )
    app = _app(gateway_settings, telemetry_store)

    async with (
        app.router.lifespan_context(app),
        asgi_exchange(app, REQUEST) as exchange,
    ):
        if committed:
            assert (await exchange.next_message())["type"] == "http.response.start"
            first = await exchange.next_message()
            (role_payload,) = _payloads(first["body"])
            assert ChatCompletionChunk.model_validate_json(role_payload).choices[
                0
            ].delta.role == ("assistant")
        await asyncio.wait_for(waiting.wait(), CLIENT_TIMEOUT)
        messages_before_disconnect = exchange.messages.copy()
        exchange.disconnect()
        await exchange.wait_closed()

    assert route.call_count == 1
    assert cancelled.is_set()
    assert stream.closed
    assert [message for message in exchange.messages if message.get("body", True)] == (
        messages_before_disconnect
    )
