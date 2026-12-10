import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
import pytest
import respx
from conftest import MemoryTelemetryStore
from pydantic import HttpUrl, SecretStr
from starlette.types import Message, Receive, Scope, Send

from gateway.app import create_app
from gateway.app.contracts import APIErrorEnvelope, ChatCompletionChunk
from gateway.app.settings import Settings
from gateway.tests.asgi import CHAT_HEADERS, CHAT_PATH

PRIMARY = "https://provider.test/v1/chat/completions"
FALLBACK = "https://fallback.test/v1/chat/completions"
REQUEST = {
    "model": "routelens-auto",
    "messages": [{"role": "user", "content": "Say hello"}],
}
STREAM_REQUEST = {**REQUEST, "stream": True}
COMPLETION = {
    "id": "chatcmpl-upstream",
    "object": "chat.completion",
    "created": 1_730_000_000,
    "model": "upstream-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
}
STREAM_HEADERS = {"Content-Type": "text/event-stream"}
DONE = b"data: [DONE]\n\n"


def _choice(delta: dict[str, str], finish_reason: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-upstream",
        "object": "chat.completion.chunk",
        "created": 1_730_000_000,
        "model": "upstream-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


@dataclass
class FakeClock:
    elapsed_ms: int = 0

    def __call__(self) -> float:
        return self.elapsed_ms / 1000

    def advance(self, milliseconds: int) -> None:
        self.elapsed_ms += milliseconds


class TimedBody(httpx.AsyncByteStream):
    def __init__(self, clock: FakeClock, *chunks: tuple[int, bytes]) -> None:
        self.clock = clock
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay_ms, chunk in self.chunks:
            self.clock.advance(delay_ms)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def fallback_settings(gateway_settings: Settings) -> Settings:
    return gateway_settings.model_copy(
        update={
            "fallback_base_url": HttpUrl("https://fallback.test/v1"),
            "fallback_api_key": SecretStr("fallback-test-key"),
            "fallback_tier_3_model": "model-b",
        }
    )


@asynccontextmanager
async def _gateway(
    settings: Settings, telemetry_store: MemoryTelemetryStore, clock: FakeClock
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings, telemetry_store=telemetry_store, clock=clock)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        yield client


def _assert_fallback(
    response: httpx.Response,
    primary: respx.Route,
    fallback: respx.Route,
    telemetry_store: MemoryTelemetryStore,
    *,
    elapsed_ms: int,
) -> None:
    assert response.status_code == 200
    assert (primary.call_count, fallback.call_count) == (1, 1)
    assert primary.calls.last.request.url.host != fallback.calls.last.request.url.host
    assert json.loads(primary.calls.last.request.content)["model"] == "model-a"
    assert json.loads(fallback.calls.last.request.content)["model"] == "model-b"
    (record,) = telemetry_store.records
    assert record.request_id == response.headers["x-request-id"]
    assert record.outcome == "success"
    assert (record.router_score, record.selected_tier) == (1.0, "tier_3")
    assert record.router_reason == "router_unavailable"
    assert (record.provider, record.model) == ("fallback", "model-b")
    assert record.fallback_triggered is True
    assert record.total_latency_ms == pytest.approx(elapsed_ms)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["socket-setup", "pool-wait"])
async def test_connect_budget_admits_fallback(
    fallback_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    stage: str,
) -> None:
    clock = FakeClock()

    async def connect(request: httpx.Request) -> httpx.Response:
        timeouts = request.extensions["timeout"]
        assert timeouts["connect"] == pytest.approx(2)
        assert timeouts["pool"] == pytest.approx(2)
        clock.advance(2_000)
        if stage == "pool-wait":
            raise httpx.PoolTimeout(
                "provider connection did not become ready", request=request
            )
        # Respx replaces httpcore, so emit the trace that normally follows socket setup.
        await request.extensions["trace"]("http11.send_request_headers.started", {})
        return httpx.Response(200, json=COMPLETION)

    with respx.mock(assert_all_called=True) as router:
        primary = router.post(PRIMARY).mock(side_effect=connect)
        fallback = router.post(FALLBACK).respond(200, json=COMPLETION)
        async with _gateway(fallback_settings, telemetry_store, clock) as client:
            response = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)

    _assert_fallback(response, primary, fallback, telemetry_store, elapsed_ms=2_000)
    assert response.json()["model"] == "model-b"


@pytest.mark.asyncio
async def test_twelve_second_json_body_timeout_leaves_time_for_fallback(
    fallback_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> None:
    clock = FakeClock()
    late_completion = {**COMPLETION, "usage": None}
    slow_body = TimedBody(clock, (12_000, json.dumps(late_completion).encode()))

    with respx.mock(assert_all_called=True) as router:
        primary = router.post(PRIMARY).respond(
            200, headers={"Content-Type": "application/json"}, stream=slow_body
        )
        fallback = router.post(FALLBACK).respond(200, json=COMPLETION)
        async with _gateway(fallback_settings, telemetry_store, clock) as client:
            response = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)

    assert slow_body.closed
    _assert_fallback(response, primary, fallback, telemetry_store, elapsed_ms=12_000)
    assert response.json()["model"] == "model-b"
    assert response.json()["usage"] == COMPLETION["usage"]
    (record,) = telemetry_store.records
    assert (record.prompt_tokens, record.completion_tokens) == (None, None)


@pytest.mark.asyncio
async def test_exhausted_json_deadline_prevents_fallback_without_opening_breaker(
    fallback_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> None:
    settings = fallback_settings.model_copy(
        update={"request_timeout_ms": 10_000, "breaker_failure_threshold": 1}
    )
    clock = FakeClock()
    slow_body = TimedBody(clock, (10_000, json.dumps(COMPLETION).encode()))

    with respx.mock(assert_all_called=False) as router:
        primary = router.post(PRIMARY).mock(
            side_effect=[
                httpx.Response(200, stream=slow_body),
                httpx.Response(200, json=COMPLETION),
            ]
        )
        fallback = router.post(FALLBACK).respond(200, json=COMPLETION)
        async with _gateway(settings, telemetry_store, clock) as client:
            expired = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)
            healthy = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)

    assert expired.status_code == 504
    assert expired.json()["error"]["code"] == "provider_timeout"
    assert slow_body.closed
    assert healthy.status_code == 200
    assert healthy.json()["model"] == "model-a"
    assert (primary.call_count, fallback.call_count) == (2, 0)
    assert [record.fallback_triggered for record in telemetry_store.records] == [
        False,
        False,
    ]


@pytest.mark.asyncio
async def test_fallback_connect_budget_is_clipped_to_shared_json_deadline(
    fallback_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> None:
    settings = fallback_settings.model_copy(
        update={"provider_response_timeout_ms": 30_000}
    )
    clock = FakeClock()

    async def primary_error(request: httpx.Request) -> httpx.Response:
        await request.extensions["trace"]("http11.send_request_headers.started", {})
        clock.advance(29_000)
        return httpx.Response(503)

    async def fallback_connect(request: httpx.Request) -> httpx.Response:
        timeouts = request.extensions["timeout"]
        assert timeouts["connect"] == pytest.approx(1)
        assert timeouts["pool"] == pytest.approx(1)
        clock.advance(1_000)
        await request.extensions["trace"]("http11.send_request_headers.started", {})
        return httpx.Response(200, json=COMPLETION)

    with respx.mock(assert_all_called=True) as router:
        primary = router.post(PRIMARY).mock(side_effect=primary_error)
        fallback = router.post(FALLBACK).mock(side_effect=fallback_connect)
        async with _gateway(settings, telemetry_store, clock) as client:
            response = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "provider_timeout"
    assert (primary.call_count, fallback.call_count) == (1, 1)
    (record,) = telemetry_store.records
    assert (record.provider, record.model) == ("fallback", "model-b")
    assert record.fallback_triggered is True
    assert record.total_latency_ms == pytest.approx(30_000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fallback_delay_ms", "status"),
    [(1_000, 200), (2_000, 504)],
    ids=["within-deadline", "shared-deadline-exhausted"],
)
async def test_first_choice_timeout_shares_absolute_deadline_with_fallback(
    fallback_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    fallback_delay_ms: int,
    status: int,
) -> None:
    clock = FakeClock()
    primary_stream = TimedBody(
        clock,
        (4_000, b": heartbeat\n\n"),
        (4_000, _choice({"content": "late primary answer"})),
    )
    fallback_stream = TimedBody(
        clock,
        (fallback_delay_ms, _choice({"content": "fallback answer"})),
        (0, _choice({}, "stop") + DONE),
    )

    with respx.mock(assert_all_called=True) as router:
        primary = router.post(PRIMARY).respond(
            200, headers=STREAM_HEADERS, stream=primary_stream
        )
        fallback = router.post(FALLBACK).respond(
            200, headers=STREAM_HEADERS, stream=fallback_stream
        )
        async with _gateway(fallback_settings, telemetry_store, clock) as client:
            response = await client.post(
                CHAT_PATH, headers=CHAT_HEADERS, json=STREAM_REQUEST
            )

    assert primary_stream.closed
    assert fallback_stream.closed
    assert response.status_code == status
    if status == 504:
        assert response.headers["content-type"] == "application/json"
        assert response.json()["error"]["code"] == "provider_timeout"
        assert (primary.call_count, fallback.call_count) == (1, 1)
        (record,) = telemetry_store.records
        assert record.fallback_triggered is True
        assert record.total_latency_ms == pytest.approx(10_000)
        return

    _assert_fallback(response, primary, fallback, telemetry_store, elapsed_ms=9_000)
    first, finish, done, trailing = response.content.split(b"\n\n")
    assert (done, trailing) == (b"data: [DONE]", b"")
    first_chunk = ChatCompletionChunk.model_validate_json(first.removeprefix(b"data: "))
    finish_chunk = ChatCompletionChunk.model_validate_json(
        finish.removeprefix(b"data: ")
    )
    assert first_chunk.choices[0].delta.content == "fallback answer"
    assert first_chunk.choices[0].delta.role == "assistant"
    assert finish_chunk.choices[0].finish_reason == "stop"
    assert (first_chunk.model, finish_chunk.model) == ("model-b", "model-b")


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["idle", "total"])
async def test_committed_sse_timeout_ends_with_error_without_fallback(
    fallback_settings: Settings, telemetry_store: MemoryTelemetryStore, phase: str
) -> None:
    clock = FakeClock()
    if phase == "idle":
        settings = fallback_settings
        chunks = (
            (0, _choice({"content": "partial answer"})),
            (8_000, b": heartbeat\n\n"),
            (7_000, _choice({"content": "late answer"})),
        )
        expected_ms = 15_000
    else:
        settings = fallback_settings.model_copy(update={"stream_timeout_ms": 20_000})
        chunks = (
            (6_000, _choice({"role": "assistant"})),
            (9_000, _choice({"content": "partial answer"})),
            (5_000, _choice({"content": "late answer"})),
        )
        expected_ms = 20_000
    stream = TimedBody(clock, *chunks)

    with respx.mock(assert_all_called=False) as router:
        primary = router.post(PRIMARY).respond(
            200, headers=STREAM_HEADERS, stream=stream
        )
        fallback = router.post(FALLBACK).respond(200, json=COMPLETION)
        async with _gateway(settings, telemetry_store, clock) as client:
            response = await client.post(
                CHAT_PATH, headers=CHAT_HEADERS, json=STREAM_REQUEST
            )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert b"partial answer" in response.content
    assert b"late answer" not in response.content
    assert DONE not in response.content
    *_, error_frame, trailing = response.content.split(b"\n\n")
    assert trailing == b""
    error = APIErrorEnvelope.model_validate_json(error_frame.removeprefix(b"data: "))
    assert error.error.code == "provider_timeout"
    assert (primary.call_count, fallback.call_count) == (1, 0)
    assert stream.closed
    (record,) = telemetry_store.records
    assert record.outcome == "error"
    assert (record.provider, record.model) == ("primary", "model-a")
    assert record.fallback_triggered is False
    assert record.total_latency_ms == pytest.approx(expected_ms)


@pytest.mark.asyncio
async def test_downstream_backpressure_counts_toward_total_stream_deadline(
    fallback_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> None:
    clock = FakeClock()
    settings = fallback_settings.model_copy(update={"stream_timeout_ms": 20_000})
    app = create_app(settings, telemetry_store=telemetry_store, clock=clock)

    async def backpressured(scope: Scope, receive: Receive, send: Send) -> None:
        async def slow_send(message: Message) -> None:
            if (
                message["type"] == "http.response.body"
                and b"partial answer" in message["body"]
            ):
                clock.advance(20_000)
            await send(message)

        await app(scope, receive, slow_send)

    with respx.mock(assert_all_called=False) as router:
        primary = router.post(PRIMARY).respond(
            200,
            headers=STREAM_HEADERS,
            content=_choice({"content": "partial answer"}) + _choice({}, "stop") + DONE,
        )
        fallback = router.post(FALLBACK).respond(200, json=COMPLETION)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=backpressured),
                base_url="http://gateway.test",
            ) as client,
        ):
            response = await client.post(
                CHAT_PATH, headers=CHAT_HEADERS, json=STREAM_REQUEST
            )

    assert response.status_code == 200
    assert DONE not in response.content
    assert b"provider_timeout" in response.content
    assert (primary.call_count, fallback.call_count) == (1, 0)
    (record,) = telemetry_store.records
    assert record.outcome == "error"
    assert record.total_latency_ms == pytest.approx(20_000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_status", "fallback_status", "status", "code"),
    [
        (408, 503, 503, "provider_unavailable"),
        (502, 408, 504, "provider_timeout"),
        (429, 200, 502, "provider_error"),
    ],
)
async def test_two_failed_attempts_report_last_admitted_failure(
    fallback_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    primary_status: int,
    fallback_status: int,
    status: int,
    code: str,
) -> None:
    with respx.mock(assert_all_called=True) as router:
        primary = router.post(PRIMARY).respond(primary_status)
        fallback = router.post(FALLBACK).respond(fallback_status, json={"choices": []})
        async with _gateway(fallback_settings, telemetry_store, FakeClock()) as client:
            response = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)

    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert (primary.call_count, fallback.call_count) == (1, 1)
    (record,) = telemetry_store.records
    assert record.outcome == "error"
    assert (record.provider, record.model) == ("fallback", "model-b")
    assert record.fallback_triggered is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "status", "code"),
    [(400, 400, "provider_rejected_request"), (401, 502, "provider_error")],
)
async def test_nonretryable_provider_error_skips_fallback(
    fallback_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    upstream_status: int,
    status: int,
    code: str,
) -> None:
    with respx.mock(assert_all_called=False) as router:
        primary = router.post(PRIMARY).respond(
            upstream_status, content=b"private detail"
        )
        fallback = router.post(FALLBACK).respond(200, json=COMPLETION)
        async with _gateway(fallback_settings, telemetry_store, FakeClock()) as client:
            response = await client.post(CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST)

    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert b"private detail" not in response.content
    assert (primary.call_count, fallback.call_count) == (1, 0)
    (record,) = telemetry_store.records
    assert record.fallback_triggered is False


@pytest.mark.asyncio
async def test_open_primary_admits_fallback_and_records_serving_provider(
    fallback_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> None:
    clock = FakeClock()
    with respx.mock(assert_all_called=True) as router:
        primary = router.post(PRIMARY).respond(503)
        fallback = router.post(FALLBACK).respond(200, json=COMPLETION)
        async with _gateway(fallback_settings, telemetry_store, clock) as client:
            for _ in range(3):
                failed_over = await client.post(
                    CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST
                )
                assert failed_over.status_code == 200
            assert (primary.call_count, fallback.call_count) == (3, 3)

            clock.advance(29_999)
            skipped_primary = await client.post(
                CHAT_PATH, headers=CHAT_HEADERS, json=REQUEST
            )

    assert skipped_primary.status_code == 200
    assert skipped_primary.json()["model"] == "model-b"
    assert (primary.call_count, fallback.call_count) == (3, 4)
    assert len(telemetry_store.records) == 4
    record = telemetry_store.records[-1]
    assert record.request_id == skipped_primary.headers["x-request-id"]
    assert record.outcome == "success"
    assert (record.router_score, record.selected_tier) == (1.0, "tier_3")
    assert record.router_reason == "router_unavailable"
    assert (record.provider, record.model) == ("fallback", "model-b")
    assert record.fallback_triggered is True
    assert (record.prompt_tokens, record.completion_tokens) == (8, 4)
