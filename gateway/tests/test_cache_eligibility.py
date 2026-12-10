import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
import respx
from conftest import MemoryTelemetryStore
from pydantic import SecretStr

from gateway.app import chat, create_app
from gateway.app.cache import CompletionCache
from gateway.app.settings import Settings
from gateway.tests.asgi import CHAT_HEADERS, CHAT_PATH
from gateway.tests.cache_fixtures import MemoryRedis

PROVIDER_URL = "https://provider.test/v1/chat/completions"
TTL_SECONDS = 60
USER_MESSAGE = {"role": "user", "content": "Say hello"}
REQUEST = {"model": "routelens-auto", "messages": [USER_MESSAGE], "temperature": 0}
USAGE = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
TOOL_CALL = {
    "id": "call-1",
    "type": "function",
    "function": {"name": "greet", "arguments": "{}"},
}


def completion(
    *,
    finish_reason: str | None = "stop",
    message: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "id": "chatcmpl-provider",
        "object": "chat.completion",
        "created": 1_730_000_000,
        "model": "model-a",
        "choices": [
            {
                "index": 0,
                "message": (
                    {"role": "assistant", "content": "Hello!"}
                    if message is None
                    else {"role": "assistant", **message}
                ),
                "finish_reason": finish_reason,
            }
        ],
        "usage": USAGE,
    }


def stream_response(*, complete: bool) -> httpx.Response:
    def frame(delta: dict[str, str], finish_reason: str | None = None) -> bytes:
        payload = {
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    opening = frame({"role": "assistant", "content": "Hello from the stream!"})
    ending = frame({}, "stop") + b"data: [DONE]\n\n" if complete else b""
    return httpx.Response(
        200, headers={"Content-Type": "text/event-stream"}, content=opening + ending
    )


@asynccontextmanager
async def chat_client(
    settings: Settings, telemetry_store: MemoryTelemetryStore, redis: MemoryRedis
) -> AsyncIterator[httpx.AsyncClient]:
    cache = CompletionCache(
        redis,
        None,
        None,
        collection="test_cache_eligibility",
        threshold=0.95,
        ttl_seconds=TTL_SECONDS,
        timeout_ms=75,
        policy_revision="eligibility-test-v1",
    )
    app = create_app(
        settings, cache=cache, telemetry_store=telemetry_store, clock=lambda: 100.0
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
            headers=CHAT_HEADERS,
        ) as client,
    ):
        yield client


@pytest.mark.asyncio
async def test_exact_hit_uses_canonical_request_and_skips_routing_and_provider(
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    redis = MemoryRedis()
    pricing_file = tmp_path / "pricing.json"
    pricing_file.write_text(
        json.dumps(
            {
                "revision": "cache-eligibility-test-v1",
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
    settings = gateway_settings.model_copy(update={"pricing_file": pricing_file})
    seconds = iter((1_730_000_001, 1_730_000_002))
    monkeypatch.setattr(chat, "time", lambda: next(seconds))
    request = {
        **REQUEST,
        "top_p": 1,
        "response_format": {"type": "text"},
        "messages": [
            {"role": "system", "content": "Answer concisely"},
            {"role": "developer", "content": "Reply in English"},
            USER_MESSAGE,
        ],
    }

    async with chat_client(settings, telemetry_store, redis) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL).respond(200, json=completion())
            original = await client.post(CHAT_PATH, json={**request, "max_tokens": 64})
            hit = await client.post(
                CHAT_PATH, json={"max_completion_tokens": 64, **request}
            )

    assert original.status_code == hit.status_code == 200
    assert provider.call_count == 1
    assert original.json()["usage"] == USAGE
    assert "usage" not in hit.json()
    assert hit.json()["choices"] == original.json()["choices"]
    assert hit.json()["model"] == original.json()["model"] == "model-a"
    assert hit.json()["id"] == f"chatcmpl-{hit.headers['X-Request-ID']}"
    assert hit.json()["id"] != original.json()["id"]
    assert original.json()["created"] == 1_730_000_001
    assert hit.json()["created"] == 1_730_000_002
    ((key, ttl),) = redis.writes
    assert ttl == TTL_SECONDS
    assert redis.lookups == [key, key]

    miss_record, hit_record = telemetry_store.records
    assert miss_record.request_id == original.headers["X-Request-ID"]
    assert miss_record.cache_hit is False
    assert miss_record.cache_similarity is None
    assert miss_record.cache_guard_passed is False
    assert (miss_record.prompt_tokens, miss_record.completion_tokens) == (8, 4)
    assert miss_record.estimated_cost_usd == Decimal("0.000030")
    assert hit_record.request_id == hit.headers["X-Request-ID"]
    assert hit_record.outcome == "success"
    assert hit_record.cache_hit is True
    assert hit_record.cache_similarity == 1.0
    assert hit_record.cache_guard_passed is True
    assert (hit_record.provider, hit_record.model) == (None, "model-a")
    assert (hit_record.router_score, hit_record.selected_tier) == (None, None)
    assert (hit_record.router_reason, hit_record.router_latency_ms) == (None, None)
    assert (hit_record.prompt_tokens, hit_record.completion_tokens) == (0, 0)
    assert hit_record.estimated_cost_usd == Decimal(0)
    assert hit_record.fallback_triggered is False


@pytest.mark.asyncio
async def test_exact_cache_isolates_tenants_users_and_generation_settings(
    gateway_settings: Settings, telemetry_store: MemoryTelemetryStore
) -> None:
    redis = MemoryRedis()
    settings = gateway_settings.model_copy(
        update={
            "gateway_api_key": None,
            "gateway_api_keys": {
                "tenant-a": SecretStr("tenant-a-test-key"),
                "tenant-b": SecretStr("tenant-b-test-key"),
            },
        }
    )
    tenant_a = {"Authorization": "Bearer tenant-a-test-key"}
    tenant_b = {"Authorization": "Bearer tenant-b-test-key"}
    first_request = {**REQUEST, "user": "client-a", "seed": 12}
    cases = [
        (tenant_a, first_request),
        (tenant_b, first_request),
        (tenant_a, {**first_request, "user": "client-b"}),
        (tenant_a, {**first_request, "seed": 13}),
    ]

    async with chat_client(settings, telemetry_store, redis) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL)
            provider.side_effect = [
                httpx.Response(200, json=completion(message={"content": f"Answer {i}"}))
                for i in range(len(cases))
            ]
            for i, (headers, request) in enumerate(cases * 2):
                response = await client.post(CHAT_PATH, headers=headers, json=request)
                assert response.status_code == 200
                expected = f"Answer {i % len(cases)}"
                assert response.json()["choices"][0]["message"]["content"] == expected

    assert provider.call_count == len(cases)
    assert len(redis.values) == len(redis.writes) == len(cases)
    assert [record.cache_hit for record in telemetry_store.records] == (
        [False] * len(cases) + [True] * len(cases)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        pytest.param(None, id="default-temperature"),
        pytest.param({"temperature": None}, id="null-temperature"),
        pytest.param({"temperature": 0.1}, id="nonzero-temperature"),
        pytest.param({"top_p": 0.9}, id="nucleus-sampling"),
        pytest.param({"response_format": {"type": "json_object"}}, id="json-mode"),
        pytest.param({"tool_choice": "none"}, id="tool-option"),
        pytest.param(
            {"tools": [{"type": "function", "function": {"name": "greet"}}]},
            id="declared-tool",
        ),
        pytest.param(
            {
                "messages": [
                    USER_MESSAGE,
                    {"role": "assistant", "tool_calls": [TOOL_CALL]},
                    {"role": "tool", "content": "Hello!", "tool_call_id": "call-1"},
                ]
            },
            id="tool-history",
        ),
        pytest.param({"messages": [USER_MESSAGE, USER_MESSAGE]}, id="multiple-users"),
        pytest.param(
            {"messages": [{"role": "assistant", "content": "Hi!"}, USER_MESSAGE]},
            id="assistant-history",
        ),
        pytest.param(
            {"messages": [{"role": "system", "content": "Say hello"}]},
            id="missing-user",
        ),
        pytest.param(
            {"messages": [USER_MESSAGE, {"role": "developer", "content": "Reply"}]},
            id="policy-after-user",
        ),
    ],
)
async def test_ineligible_json_bypasses_cache_lookup_and_insertion(
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    options: dict[str, object] | None,
) -> None:
    redis = MemoryRedis()
    request = {**REQUEST, **(options or {})}
    if options is None:
        del request["temperature"]

    async with chat_client(gateway_settings, telemetry_store, redis) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL).respond(200, json=completion())
            for _ in range(2):
                response = await client.post(CHAT_PATH, json=request)
                assert response.status_code == 200
                assert response.json()["usage"] == USAGE

    assert provider.call_count == 2
    assert not redis.lookups
    assert not redis.writes
    assert len(telemetry_store.records) == 2
    for record in telemetry_store.records:
        assert record.cache_hit is False
        assert record.cache_similarity is None
        assert record.cache_guard_passed is None


@pytest.mark.asyncio
@pytest.mark.parametrize("complete", [True, False], ids=["finished", "interrupted"])
async def test_stream_bypasses_existing_cache_entry_without_writing(
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    complete: bool,
) -> None:
    redis = MemoryRedis()

    async with chat_client(gateway_settings, telemetry_store, redis) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL)
            provider.side_effect = [
                httpx.Response(200, json=completion()),
                stream_response(complete=complete),
            ]
            original = await client.post(CHAT_PATH, json=REQUEST)
            ((key, _),) = redis.writes
            streamed = await client.post(CHAT_PATH, json={**REQUEST, "stream": True})
            assert redis.lookups == [key]
            hit = await client.post(CHAT_PATH, json=REQUEST)

    assert original.status_code == streamed.status_code == hit.status_code == 200
    assert provider.call_count == 2
    assert streamed.headers["Content-Type"].startswith("text/event-stream")
    assert "Hello from the stream!" in streamed.text
    assert ("data: [DONE]" in streamed.text) is complete
    assert ("provider_error" in streamed.text) is not complete
    assert hit.json()["choices"] == original.json()["choices"]
    assert redis.lookups == [key, key]
    assert redis.writes == [(key, TTL_SECONDS)]
    miss_record, stream_record, hit_record = telemetry_store.records
    assert miss_record.cache_hit is False
    assert stream_record.cache_hit is False
    assert stream_record.cache_guard_passed is None
    assert stream_record.outcome == ("success" if complete else "error")
    assert hit_record.cache_hit is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "expected_status"),
    [
        pytest.param(503, None, 503, id="upstream-error"),
        pytest.param(200, completion(finish_reason=None), 502, id="missing-finish"),
        pytest.param(200, completion(finish_reason="length"), 200, id="truncated"),
        pytest.param(
            200, completion(finish_reason="content_filter"), 200, id="filtered"
        ),
        pytest.param(200, completion(message={"content": ""}), 200, id="empty-text"),
        pytest.param(
            200,
            completion(message={"content": "Declined", "refusal": "Cannot answer"}),
            200,
            id="refusal",
        ),
        pytest.param(
            200,
            completion(finish_reason="tool_calls", message={"tool_calls": [TOOL_CALL]}),
            200,
            id="tool-output",
        ),
    ],
)
async def test_failed_or_nonreusable_completion_does_not_create_cache_entry(
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    status: int,
    body: dict[str, object] | None,
    expected_status: int,
) -> None:
    redis = MemoryRedis()

    async with chat_client(gateway_settings, telemetry_store, redis) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL)
            provider.side_effect = [
                httpx.Response(status, json=body),
                httpx.Response(200, json=completion()),
            ]
            failed = await client.post(CHAT_PATH, json=REQUEST)
            assert failed.status_code == expected_status
            assert not redis.writes
            recovered = await client.post(CHAT_PATH, json=REQUEST)
            hit = await client.post(CHAT_PATH, json=REQUEST)

    assert provider.call_count == 2
    assert recovered.status_code == hit.status_code == 200
    assert recovered.json()["usage"] == USAGE
    assert "usage" not in hit.json()
    assert hit.json()["choices"] == recovered.json()["choices"]
    ((key, ttl),) = redis.writes
    assert ttl == TTL_SECONDS
    assert redis.lookups == [key, key, key]
    assert [record.cache_hit for record in telemetry_store.records] == [
        False,
        False,
        True,
    ]
