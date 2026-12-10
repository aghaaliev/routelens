import asyncio
import json
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import respx
from conftest import MemoryTelemetryStore
from pydantic import SecretStr
from sqlalchemy import select, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import create_async_engine

from gateway.app import create_app
from gateway.app.pricing import PricingTable
from gateway.app.settings import Settings
from gateway.app.telemetry import (
    REQUEST_TELEMETRY,
    PostgresTelemetryStore,
    RequestTelemetry,
)
from gateway.tests.asgi import asgi_exchange

CHAT_PATH = "/v1/chat/completions"
PROVIDER_URL = "https://provider.test/v1/chat/completions"
AUTHORIZATION = {"Authorization": "Bearer gateway-test-key"}
REQUEST = {
    "model": "routelens-auto",
    "messages": [{"role": "user", "content": "Say hello"}],
}
USAGE = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
UPSTREAM_METADATA = {
    "id": "chatcmpl-provider",
    "created": 1_730_000_000,
    "model": "model-a",
}
UPSTREAM_COMPLETION = {
    **UPSTREAM_METADATA,
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello!"},
            "finish_reason": "stop",
        }
    ],
}


@dataclass
class Clock:
    now: float = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, milliseconds: int) -> None:
        self.now += milliseconds / 1000


@pytest.fixture
def priced_settings(gateway_settings: Settings, tmp_path: Path) -> Settings:
    pricing_file = tmp_path / "pricing.json"
    pricing_file.write_text(
        json.dumps(
            {
                "revision": "telemetry-test-v1",
                "providers": {
                    "primary": {
                        "model-a": {
                            "prompt_usd_per_million": "1.25",
                            "completion_usd_per_million": "5.00",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return gateway_settings.model_copy(update={"pricing_file": pricing_file})


def sse_chunk(
    delta: dict[str, object] | None = None,
    *,
    finish_reason: str | None = None,
) -> bytes:
    payload = {
        **UPSTREAM_METADATA,
        "object": "chat.completion.chunk",
        "choices": (
            []
            if delta is None
            else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
        ),
        "usage": USAGE if delta is None else None,
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


class TimedStream(httpx.AsyncByteStream):
    def __init__(
        self,
        clock: Clock,
        opening_delta: dict[str, object],
        token_delta: dict[str, object],
        finish_reason: str,
    ) -> None:
        self.clock = clock
        self.opening_delta = opening_delta
        self.token_delta = token_delta
        self.finish_reason = finish_reason

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.clock.advance(4)
        yield sse_chunk({"role": "assistant"})
        self.clock.advance(6)
        yield sse_chunk(self.opening_delta)
        self.clock.advance(10)
        yield sse_chunk(self.token_delta)
        self.clock.advance(5)
        yield sse_chunk({}, finish_reason=self.finish_reason)
        yield sse_chunk()
        yield b"data: [DONE]\n\n"


class DisconnectStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.waiting = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield sse_chunk({"role": "assistant"})
        yield sse_chunk({"content": "Hello!"})
        self.waiting.set()
        try:
            await asyncio.Future[None]()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    async def aclose(self) -> None:
        self.closed.set()


def assert_common_record_fields(record: RequestTelemetry) -> None:
    assert record.pricing_revision == "telemetry-test-v1"
    assert record.completed_at.utcoffset() == timedelta(0)
    assert record.cache_hit is False
    assert record.fallback_triggered is False


def assert_router_degraded(record: RequestTelemetry) -> None:
    assert record.router_score == 1.0
    assert record.selected_tier == "tier_3"
    assert record.router_reason == "router_unavailable"
    assert record.router_latency_ms is not None and record.router_latency_ms >= 0


def assert_priced_attempt(record: RequestTelemetry) -> None:
    assert record.tenant_id == "default"
    assert record.outcome == "success"
    assert (record.provider, record.model) == ("primary", "model-a")
    assert (record.prompt_tokens, record.completion_tokens) == (8, 4)
    assert record.estimated_cost_usd == Decimal("0.000030")
    assert record.estimated_cost_usd.as_tuple().exponent == -8
    assert_common_record_fields(record)
    assert_router_degraded(record)


@pytest.mark.asyncio
async def test_json_telemetry_records_exact_cost_and_resolved_tenant(
    priced_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
) -> None:
    clock = Clock()
    app = create_app(priced_settings, telemetry_store=telemetry_store, clock=clock)

    def upstream(_: httpx.Request) -> httpx.Response:
        clock.advance(21)
        return httpx.Response(200, json={**UPSTREAM_COMPLETION, "usage": USAGE})

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        with respx.mock(assert_all_called=True) as router:
            router.post(PROVIDER_URL).mock(side_effect=upstream)
            response = await client.post(
                CHAT_PATH,
                json={**REQUEST, "user": "client-metadata"},
                headers=AUTHORIZATION,
            )

    assert response.status_code == 200
    (record,) = telemetry_store.records
    assert record.request_id == response.headers["X-Request-ID"]
    assert response.json()["id"] == f"chatcmpl-{record.request_id}"
    assert record.ttft_ms is None
    assert record.total_latency_ms == pytest.approx(21)
    assert_priced_attempt(record)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opening_delta", "token_delta", "finish_reason"),
    [
        pytest.param({"content": ""}, {"content": "Hello!"}, "stop", id="text"),
        pytest.param({"refusal": ""}, {"refusal": "Declined"}, "stop", id="refusal"),
        pytest.param(
            {"tool_calls": [{"index": 0, "id": "call-1", "type": "function"}]},
            {
                "tool_calls": [
                    {"index": 0, "function": {"name": "test", "arguments": "{}"}}
                ]
            },
            "tool_calls",
            id="tool-call",
        ),
    ],
)
async def test_completed_stream_prices_usage_hidden_from_client_and_measures_first_token(
    priced_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    opening_delta: dict[str, object],
    token_delta: dict[str, object],
    finish_reason: str,
) -> None:
    clock = Clock()
    app = create_app(priced_settings, telemetry_store=telemetry_store, clock=clock)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        with respx.mock(assert_all_called=True) as router:
            provider = router.post(PROVIDER_URL).respond(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=TimedStream(clock, opening_delta, token_delta, finish_reason),
            )
            response = await client.post(
                CHAT_PATH, json={**REQUEST, "stream": True}, headers=AUTHORIZATION
            )

    assert response.status_code == 200
    assert json.loads(provider.calls.last.request.content)["stream_options"] == {
        "include_usage": True
    }
    assert response.text.count("data: [DONE]\n\n") == 1
    assert '"usage"' not in response.text
    (record,) = telemetry_store.records
    assert record.request_id == response.headers["X-Request-ID"]
    assert record.ttft_ms == pytest.approx(20)
    assert record.total_latency_ms == pytest.approx(25)
    assert_priced_attempt(record)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "with_usage", [False, True], ids=["missing-usage", "missing-rate"]
)
async def test_unknown_cost_is_distinct_from_zero(
    priced_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    with_usage: bool,
) -> None:
    if with_usage:
        assert priced_settings.pricing_file is not None
        priced_settings.pricing_file.write_text(
            json.dumps({"revision": "telemetry-test-v1", "providers": {}}),
            encoding="utf-8",
        )
    app = create_app(priced_settings, telemetry_store=telemetry_store)
    usage = USAGE if with_usage else None
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        with respx.mock(assert_all_called=True) as router:
            router.post(PROVIDER_URL).respond(
                200, json={**UPSTREAM_COMPLETION, "usage": usage}
            )
            response = await client.post(CHAT_PATH, json=REQUEST, headers=AUTHORIZATION)

    assert response.status_code == 200
    (record,) = telemetry_store.records
    assert record.outcome == "success"
    assert record.estimated_cost_usd is None
    assert (record.prompt_tokens, record.completion_tokens) == (
        (8, 4) if with_usage else (None, None)
    )
    assert record.pricing_revision == "telemetry-test-v1"


@pytest.mark.parametrize(
    ("input_rate", "output_rate", "expected"),
    [
        ("0.005", "0", "0.00000000"),
        ("0.015", "0", "0.00000002"),
        ("0.005", "0.005", "0.00000001"),
    ],
)
def test_cost_rounds_half_even_after_summing_token_charges(
    input_rate: str, output_rate: str, expected: str
) -> None:
    pricing = PricingTable.model_validate(
        {
            "revision": "test-v1",
            "providers": {
                "primary": {
                    "model-a": {
                        "prompt_usd_per_million": input_rate,
                        "completion_usd_per_million": output_rate,
                    }
                }
            },
        }
    )
    assert pricing.estimate_cost("primary", "model-a", 1, 1) == Decimal(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "payload", "status", "tenant"),
    [
        pytest.param({}, REQUEST, 401, None, id="unauthenticated"),
        pytest.param(
            AUTHORIZATION, {**REQUEST, "n": 2}, 400, "default", id="invalid-payload"
        ),
    ],
)
async def test_rejected_admitted_request_records_zero_provider_usage(
    priced_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    headers: dict[str, str],
    payload: dict[str, object],
    status: int,
    tenant: str | None,
) -> None:
    app = create_app(priced_settings, telemetry_store=telemetry_store)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        with respx.mock(assert_all_called=False) as router:
            provider = router.post(PROVIDER_URL).respond(500)
            response = await client.post(CHAT_PATH, json=payload, headers=headers)
            assert provider.call_count == 0

    assert response.status_code == status
    (record,) = telemetry_store.records
    assert record.request_id == response.headers["X-Request-ID"]
    assert record.outcome == "error"
    assert record.tenant_id == tenant
    assert (record.provider, record.model) == (None, None)
    assert (record.prompt_tokens, record.completion_tokens) == (0, 0)
    assert record.estimated_cost_usd == Decimal(0)
    assert record.ttft_ms is None
    assert record.total_latency_ms >= 0
    assert_common_record_fields(record)
    assert record.router_score is None
    assert record.selected_tier is None
    assert record.router_reason is None
    assert record.router_latency_ms is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "committed-sse"])
async def test_provider_failure_records_attempt_with_unknown_usage(
    priced_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    stream: bool,
) -> None:
    clock = Clock()
    app = create_app(priced_settings, telemetry_store=telemetry_store, clock=clock)

    def upstream(_: httpx.Request) -> httpx.Response:
        clock.advance(14)
        if stream:
            # A valid choice commits headers, then EOF arrives before the finish and DONE frames.
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_chunk({"role": "assistant", "content": "Partial"}),
            )
        return httpx.Response(503)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        with respx.mock(assert_all_called=True) as router:
            provider = router.post(PROVIDER_URL).mock(side_effect=upstream)
            response = await client.post(
                CHAT_PATH, json={**REQUEST, "stream": stream}, headers=AUTHORIZATION
            )

    assert provider.call_count == 1
    assert response.status_code == (200 if stream else 503)
    if stream:
        assert "provider_error" in response.text
        assert "[DONE]" not in response.text
    else:
        assert response.json()["error"]["code"] == "provider_unavailable"
    (record,) = telemetry_store.records
    assert record.request_id == response.headers["X-Request-ID"]
    assert record.outcome == "error"
    assert record.tenant_id == "default"
    assert (record.provider, record.model) == ("primary", "model-a")
    assert (
        record.prompt_tokens,
        record.completion_tokens,
        record.estimated_cost_usd,
    ) == (
        None,
        None,
        None,
    )
    assert record.ttft_ms == (pytest.approx(14) if stream else None)
    assert record.total_latency_ms == pytest.approx(14)
    assert_common_record_fields(record)
    assert_router_degraded(record)


@pytest.mark.asyncio
async def test_disconnect_finalizes_once_and_cancels_provider(
    priced_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
) -> None:
    clock = Clock()
    app = create_app(priced_settings, telemetry_store=telemetry_store, clock=clock)
    upstream = DisconnectStream()

    def start_upstream(_: httpx.Request) -> httpx.Response:
        clock.advance(9)
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=upstream
        )

    async with app.router.lifespan_context(app):
        with respx.mock(assert_all_called=True) as router:
            router.post(PROVIDER_URL).mock(side_effect=start_upstream)
            async with asgi_exchange(app, {**REQUEST, "stream": True}) as exchange:
                headers = await exchange.next_message()
                assert headers["type"] == "http.response.start"
                assert headers["status"] == 200
                role = await exchange.next_message()
                assert b'"role":"assistant"' in role["body"]
                token = await exchange.next_message()
                assert b"Hello!" in token["body"]
                await asyncio.wait_for(upstream.waiting.wait(), timeout=2)
                clock.advance(11)
                exchange.disconnect()
                await exchange.wait_closed()
                assert all(
                    b"[DONE]" not in event.get("body", b"")
                    for event in exchange.messages
                )

    assert upstream.cancelled.is_set()
    assert upstream.closed.is_set()
    (record,) = telemetry_store.records
    assert record.request_id.encode() == dict(headers["headers"])[b"x-request-id"]
    assert record.outcome == "client_disconnected"
    assert record.tenant_id == "default"
    assert (record.provider, record.model) == ("primary", "model-a")
    assert (
        record.prompt_tokens,
        record.completion_tokens,
        record.estimated_cost_usd,
    ) == (
        None,
        None,
        None,
    )
    assert record.ttft_ms == pytest.approx(9)
    assert record.total_latency_ms == pytest.approx(20)
    assert_common_record_fields(record)
    assert_router_degraded(record)


class GatedTelemetryStore:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.records: list[RequestTelemetry] = []

    async def persist(self, record: RequestTelemetry) -> None:
        self.started.set()
        await self.release.wait()
        self.records.append(record)


@pytest.mark.asyncio
async def test_unpersisted_record_saturates_handoff_without_delaying_served_response(
    priced_settings: Settings,
) -> None:
    store = GatedTelemetryStore()
    settings = priced_settings.model_copy(update={"telemetry_capacity": 1})
    app = create_app(settings, telemetry_store=store)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        with respx.mock(assert_all_called=True) as router:
            provider = router.post(PROVIDER_URL).respond(
                200, json={**UPSTREAM_COMPLETION, "usage": USAGE}
            )
            try:
                first = await asyncio.wait_for(
                    client.post(CHAT_PATH, json=REQUEST, headers=AUTHORIZATION),
                    timeout=2,
                )
                await asyncio.wait_for(store.started.wait(), timeout=2)
                assert first.status_code == 200
                assert store.records == []

                overloaded = await client.post(
                    CHAT_PATH, json=REQUEST, headers=AUTHORIZATION
                )
                assert overloaded.status_code == 503
                assert overloaded.json()["error"]["code"] == "gateway_overloaded"
                assert provider.call_count == 1
                assert app.state.telemetry.overload_count == 1
            finally:
                store.release.set()

            await asyncio.wait_for(app.state.telemetry.drain(), timeout=2)
            next_response = await client.post(
                CHAT_PATH, json=REQUEST, headers=AUTHORIZATION
            )
            assert next_response.status_code == 200
            assert (
                next_response.headers["X-Request-ID"] != first.headers["X-Request-ID"]
            )
            assert provider.call_count == 2

    # Exiting lifespan drains any records still queued.
    assert {record.request_id for record in store.records} == {
        first.headers["X-Request-ID"],
        next_response.headers["X-Request-ID"],
    }
    assert len(store.records) == 2
    for record in store.records:
        assert_priced_attempt(record)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "legacy_schema", [False, True], ids=["new-table", "existing-table"]
)
async def test_postgres_persists_idempotently_in_isolated_schema(
    priced_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    legacy_schema: bool,
) -> None:
    dsn = os.environ.get("ROUTELENS_TEST_POSTGRES_URL")
    if not dsn:
        pytest.skip(
            "Set ROUTELENS_TEST_POSTGRES_URL to a PostgreSQL asyncpg URL for this test"
        )

    schema = f"routelens_test_{uuid4().hex}"
    url = make_url(dsn)
    settings = priced_settings.model_copy(
        update={
            "postgres_user": url.username or priced_settings.postgres_user,
            "postgres_password": SecretStr(url.password or ""),
            "postgres_host": url.host or priced_settings.postgres_host,
            "postgres_port": url.port or priced_settings.postgres_port,
            "postgres_db": url.database or priced_settings.postgres_db,
        }
    )
    database_url = settings.postgres_url()
    assert database_url is not None
    url = database_url.set(query=url.query)

    def open_isolated_store(configured_url: URL) -> PostgresTelemetryStore:
        assert configured_url == database_url
        return PostgresTelemetryStore(url, schema=schema)

    # Keep the configured app's real writer and restrict its table to this test's schema.
    monkeypatch.setattr("gateway.app.PostgresTelemetryStore", open_isolated_store)
    engine = create_async_engine(
        url, execution_options={"schema_translate_map": {None: schema}}
    )
    replay_store = PostgresTelemetryStore(url, schema=schema)
    try:
        async with engine.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            if legacy_schema:
                await connection.run_sync(REQUEST_TELEMETRY.create)
                await connection.execute(
                    text(
                        f'ALTER TABLE "{schema}".request_telemetry '
                        "DROP COLUMN router_reason, DROP COLUMN router_latency_ms, "
                        "DROP COLUMN cache_similarity, DROP COLUMN cache_guard_passed"
                    )
                )

        app = create_app(settings)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
            ) as client,
        ):
            with respx.mock(assert_all_called=True) as router:
                router.post(PROVIDER_URL).respond(
                    200, json={**UPSTREAM_COMPLETION, "usage": USAGE}
                )
                response = await client.post(
                    CHAT_PATH, json=REQUEST, headers=AUTHORIZATION
                )
            assert response.status_code == 200
            await asyncio.wait_for(app.state.telemetry.drain(), timeout=5)

        async with engine.connect() as connection:
            (saved,) = (
                (await connection.execute(select(REQUEST_TELEMETRY))).mappings().all()
            )
        record = RequestTelemetry(**dict(saved))
        assert record.request_id == response.headers["X-Request-ID"]
        assert record.cache_similarity is None
        assert record.cache_guard_passed is None
        assert record.ttft_ms is None
        assert record.total_latency_ms >= 0
        assert_priced_attempt(record)

        await replay_store.persist(replace(record, outcome="error"))
        async with engine.connect() as connection:
            assert (
                await connection.execute(select(REQUEST_TELEMETRY))
            ).mappings().all() == [saved]
    finally:
        await replay_store.close()
        try:
            async with engine.begin() as connection:
                await connection.execute(
                    text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                )
        finally:
            await engine.dispose()
