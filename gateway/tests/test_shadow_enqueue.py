import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
from threading import Event
from time import monotonic
from uuid import uuid4

import httpx
import pytest
import respx
from pydantic import HttpUrl, SecretStr
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.typing import EncodableT, FieldT

from gateway.app import create_app
from gateway.app.contracts import ChatCompletionRequest
from gateway.app.pricing import PricingTable
from gateway.app.settings import Settings
from gateway.app.shadow_enqueue import SHADOW_JOB_FIELD, ShadowEnqueuer, ShadowJob
from gateway.app.telemetry import TelemetryStore
from gateway.tests.asgi import CHAT_HEADERS, CHAT_PATH, CLIENT_TIMEOUT, asgi_exchange
from gateway.tests.shadow_fixtures import ShadowRedis
from gateway.tests.shadow_fixtures import shadow_redis as _shadow_redis  # noqa: F401
from gateway.tests.test_chat_sse import ProviderStream

PROVIDER_URL = "https://provider.test/v1/chat/completions"
FALLBACK_URL = "https://fallback.test/v1/chat/completions"
REQUEST = {
    "model": "routelens-auto",
    "messages": [
        {"role": "system", "content": "Stay brief."},
        {"role": "user", "content": "Say hello."},
    ],
    "max_completion_tokens": 25,
}
USAGE = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
DONE = b"data: [DONE]\n\n"
PRICING = PricingTable.model_validate(
    {
        "revision": "enqueue-test",
        "providers": {
            "primary": {
                "model-a": {
                    "prompt_usd_per_million": "1.25",
                    "completion_usd_per_million": "5",
                }
            },
            "fallback": {
                "same-model": {
                    "prompt_usd_per_million": "2.5",
                    "completion_usd_per_million": "1.25",
                }
            },
        },
    }
)


class RecordingRedis:
    def __init__(self) -> None:
        self.writes: list[tuple[str, dict[FieldT, EncodableT]]] = []

    async def xadd(self, name: str, fields: dict[FieldT, EncodableT]) -> str:
        self.writes.append((name, fields))
        return f"{len(self.writes)}-0"


class GatedRedis(RecordingRedis):
    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.entered = Event()
        self.release = asyncio.Event()
        self.finished = Event()
        self.fail = fail

    async def xadd(self, name: str, fields: dict[FieldT, EncodableT]) -> str:
        self.entered.set()
        try:
            await self.release.wait()
            if self.fail:
                raise RedisConnectionError("test Redis unavailable")
            return await super().xadd(name, fields)
        finally:
            self.finished.set()


@dataclass
class Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


def make_enqueuer(
    redis: RecordingRedis,
    *,
    stream: str,
    sample_rate: float = 1.0,
    shadow_model: str = "model-a",
    timeout_ms: int = 1_000,
    clock: Callable[[], float] = monotonic,
) -> ShadowEnqueuer:
    return ShadowEnqueuer(
        redis,
        stream=stream,
        shadow_provider="fallback",
        shadow_model=shadow_model,
        sample_rate=sample_rate,
        timeout_ms=timeout_ms,
        clock=clock,
        pricing=PRICING,
    )


@asynccontextmanager
async def gateway_client(
    settings: Settings,
    telemetry: TelemetryStore,
    enqueuer: ShadowEnqueuer,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings, telemetry_store=telemetry, shadow=enqueuer)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        yield client


def completion(
    text: str = "Hello!", *, finish_reason: str = "stop", **message_fields: object
) -> dict[str, object]:
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text, **message_fields},
                "finish_reason": finish_reason,
            },
        ],
        "usage": USAGE,
    }


def sse_frame(
    delta: dict[str, object] | None = None, finish_reason: str | None = None
) -> bytes:
    if delta is None:
        payload: dict[str, object] = {"choices": [], "usage": USAGE}
    else:
        payload = {
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def upstream_completion(text: str, *, stream: bool) -> httpx.Response:
    if not stream:
        return httpx.Response(200, json=completion(text))
    middle = len(text) // 2
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content=b"".join(
            [
                sse_frame({"role": "assistant"}),
                sse_frame({"content": text[:middle]}),
                sse_frame({"content": text[middle:]}),
                sse_frame({}, "stop"),
                sse_frame(),
                DONE,
            ]
        ),
    )


def assert_served(response: httpx.Response, *, stream: bool, answer: str) -> None:
    assert response.status_code == 200
    if not stream:
        assert response.json()["choices"][0]["message"]["content"] == answer
        assert response.json()["usage"] == USAGE
        return
    *frames, done, trailing = response.content.split(b"\n\n")
    assert (done, trailing) == (b"data: [DONE]", b"")
    chunks = [json.loads(frame.removeprefix(b"data: ")) for frame in frames]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all("usage" not in chunk for chunk in chunks)
    assert (
        "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
        == answer
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_rate", [0.0, 1.0], ids=["sample-none", "sample-all"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_sampling_boundaries_use_one_job_per_eligible_completion(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    sample_rate: float,
    stream: bool,
) -> None:
    redis = RecordingRedis()
    stream_name = f"shadow:{uuid4().hex}"
    enqueuer = make_enqueuer(redis, stream=stream_name, sample_rate=sample_rate)
    payload = {**REQUEST, "stream": stream}
    async with gateway_client(gateway_settings, telemetry_store, enqueuer) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL).mock(
                side_effect=lambda _: upstream_completion("Hello!", stream=stream)
            )
            responses = [
                await client.post(CHAT_PATH, json=payload, headers=CHAT_HEADERS)
                for _ in range(2)
            ]
            assert provider.call_count == len(responses)
        await enqueuer.drain()

    for response in responses:
        assert_served(response, stream=stream, answer="Hello!")
    request_ids = {response.headers["X-Request-ID"] for response in responses}
    assert len(request_ids) == len(responses)
    assert len(redis.writes) == int(sample_rate * len(responses))
    for destination, fields in redis.writes:
        assert destination == stream_name
        job = ShadowJob.model_validate_json(fields[SHADOW_JOB_FIELD])
        request_ids.remove(job.request_id)
        assert (job.primary_provider, job.primary_model) == ("primary", "model-a")
        assert job.primary_answer == "Hello!"
        assert job.primary_cost_usd == Decimal("0.000030")
        assert ChatCompletionRequest.model_validate_json(job.request_json) == (
            ChatCompletionRequest.model_validate(payload)
        )
    assert len(request_ids) == len(responses) - len(redis.writes)


@pytest.mark.asyncio
async def test_one_completed_response_is_serialized_to_a_real_redis_stream(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    shadow_redis: ShadowRedis,
) -> None:
    enqueuer = ShadowEnqueuer(
        shadow_redis.client,
        stream=shadow_redis.stream,
        shadow_provider="fallback",
        shadow_model="model-b",
        sample_rate=1.0,
        timeout_ms=1_000,
        clock=monotonic,
    )
    async with gateway_client(gateway_settings, telemetry_store, enqueuer) as client:
        with respx.mock as upstream:
            upstream.post(PROVIDER_URL).respond(json=completion())
            response = await client.post(CHAT_PATH, json=REQUEST, headers=CHAT_HEADERS)
        await enqueuer.drain()

    assert_served(response, stream=False, answer="Hello!")
    ((_, fields),) = await shadow_redis.client.xrange(shadow_redis.stream)
    field = (
        SHADOW_JOB_FIELD if SHADOW_JOB_FIELD in fields else SHADOW_JOB_FIELD.encode()
    )
    job = ShadowJob.model_validate_json(fields[field])
    assert job.request_id == response.headers["X-Request-ID"]
    assert job.primary_answer == "Hello!"


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", ["blocked", "error", "expired"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_enqueue_lifetime_cannot_delay_or_change_a_response(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    monkeypatch: pytest.MonkeyPatch,
    behavior: str,
    stream: bool,
) -> None:
    redis = GatedRedis(fail=behavior == "error")
    clock = Clock()
    timeout_ms = 15 if behavior == "expired" else 1_000
    enqueuer = make_enqueuer(
        redis, stream=f"shadow:{uuid4().hex}", timeout_ms=timeout_ms, clock=clock
    )

    async with gateway_client(gateway_settings, telemetry_store, enqueuer) as client:
        with respx.mock as upstream:
            upstream.post(PROVIDER_URL).mock(
                return_value=upstream_completion("Served answer", stream=stream)
            )
            with monkeypatch.context() as patch:
                if behavior == "expired":
                    # Use the same controlled clock for the deadline and its async timer.
                    patch.setattr(asyncio.get_running_loop(), "time", clock)
                served = Event()
                request = asyncio.create_task(
                    client.post(
                        CHAT_PATH,
                        json={**REQUEST, "stream": stream},
                        headers=CHAT_HEADERS,
                    )
                )
                request.add_done_callback(lambda _: served.set())
                try:
                    assert await asyncio.to_thread(served.wait, CLIENT_TIMEOUT)
                    response = request.result()
                    assert await asyncio.to_thread(redis.entered.wait, CLIENT_TIMEOUT)
                    assert_served(response, stream=stream, answer="Served answer")
                    assert not redis.finished.is_set()
                    assert redis.writes == []
                    if behavior == "expired":
                        clock.now = 0.014
                        await asyncio.sleep(0)
                        assert not redis.finished.is_set()
                        clock.now = 0.015
                        # A real-time wait bounds the assertion while the event loop clock is fixed.
                        assert await asyncio.to_thread(
                            redis.finished.wait, CLIENT_TIMEOUT
                        )
                    else:
                        redis.release.set()
                    await enqueuer.drain()
                finally:
                    redis.release.set()
                    if not request.done():
                        request.cancel()
                        await asyncio.gather(request, return_exceptions=True)

    assert len(redis.writes) == (1 if behavior == "blocked" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("over_limit", [False, True], ids=["at-cap", "over-cap"])
async def test_shadow_output_cap_uses_utf8_bytes_across_chunks(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    stream: bool,
    over_limit: bool,
) -> None:
    answer = "é" * (32_768 + over_limit)
    redis = RecordingRedis()
    enqueuer = make_enqueuer(redis, stream=f"shadow:{uuid4().hex}")
    async with gateway_client(gateway_settings, telemetry_store, enqueuer) as client:
        with respx.mock as upstream:
            upstream.post(PROVIDER_URL).mock(
                return_value=upstream_completion(answer, stream=stream)
            )
            response = await client.post(
                CHAT_PATH, json={**REQUEST, "stream": stream}, headers=CHAT_HEADERS
            )
        await enqueuer.drain()

    assert_served(response, stream=stream, answer=answer)
    if over_limit:
        assert redis.writes == []
    else:
        ((_, fields),) = redis.writes
        assert (
            ShadowJob.model_validate_json(fields[SHADOW_JOB_FIELD]).primary_answer
            == answer
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_response",
    [
        pytest.param(
            httpx.Response(200, json=completion(finish_reason="length")), id="length"
        ),
        pytest.param(
            httpx.Response(200, json=completion(refusal="declined")), id="refusal"
        ),
        pytest.param(
            httpx.Response(
                200,
                json=completion(
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": "lookup-call",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                ),
            ),
            id="tools",
        ),
        pytest.param(httpx.Response(503), id="upstream-error"),
    ],
)
async def test_ineligible_json_completions_are_not_enqueued(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    provider_response: httpx.Response,
) -> None:
    redis = RecordingRedis()
    enqueuer = make_enqueuer(redis, stream=f"shadow:{uuid4().hex}")
    async with gateway_client(gateway_settings, telemetry_store, enqueuer) as client:
        with respx.mock as upstream:
            upstream.post(PROVIDER_URL).mock(return_value=provider_response)
            response = await client.post(CHAT_PATH, json=REQUEST, headers=CHAT_HEADERS)
        await enqueuer.drain()

    assert response.status_code == provider_response.status_code
    assert redis.writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disconnect", [False, True], ids=["upstream-eof", "client-disconnect"]
)
async def test_stream_without_successful_terminal_frame_is_not_enqueued(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    disconnect: bool,
) -> None:
    redis = RecordingRedis()
    enqueuer = make_enqueuer(redis, stream=f"shadow:{uuid4().hex}")
    app = create_app(gateway_settings, telemetry_store=telemetry_store, shadow=enqueuer)
    release = asyncio.Event()

    async def produce() -> AsyncGenerator[bytes, None]:
        yield sse_frame({"role": "assistant"})
        yield sse_frame({"content": "Partial answer"})
        await release.wait()

    async with app.router.lifespan_context(app):
        with respx.mock as upstream:
            upstream.post(PROVIDER_URL).mock(
                return_value=httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=ProviderStream(produce()),
                )
            )
            async with asgi_exchange(app, {**REQUEST, "stream": True}) as exchange:
                assert (await exchange.next_message())["status"] == 200
                assert b'"role":"assistant"' in (await exchange.next_message())["body"]
                assert b"Partial answer" in (await exchange.next_message())["body"]
                assert redis.writes == []
                if disconnect:
                    exchange.disconnect()
                else:
                    release.set()
                await exchange.wait_closed()
                assert all(
                    DONE not in event.get("body", b"") for event in exchange.messages
                )
        await enqueuer.drain()

    assert redis.writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("shadow_model", ["same-model", "different-model"])
async def test_shadow_pair_compares_to_served_fallback(
    gateway_settings: Settings,
    telemetry_store: TelemetryStore,
    shadow_model: str,
) -> None:
    settings = gateway_settings.model_copy(
        update={
            "fallback_base_url": HttpUrl("https://fallback.test/v1"),
            "fallback_api_key": SecretStr("fallback-test-key"),
            "fallback_tier_3_model": "same-model",
        }
    )
    redis = RecordingRedis()
    enqueuer = make_enqueuer(
        redis, stream=f"shadow:{uuid4().hex}", shadow_model=shadow_model
    )
    async with gateway_client(settings, telemetry_store, enqueuer) as client:
        with respx.mock as upstream:
            upstream.post(PROVIDER_URL).respond(503)
            upstream.post(FALLBACK_URL).respond(json=completion())
            response = await client.post(CHAT_PATH, json=REQUEST, headers=CHAT_HEADERS)
        await enqueuer.drain()

    assert_served(response, stream=False, answer="Hello!")
    assert response.json()["model"] == "same-model"
    if shadow_model == "same-model":
        assert redis.writes == []
    else:
        ((_, fields),) = redis.writes
        job = ShadowJob.model_validate_json(fields[SHADOW_JOB_FIELD])
        assert (job.primary_provider, job.primary_model) == ("fallback", "same-model")
        assert job.primary_cost_usd == Decimal("0.000025")
