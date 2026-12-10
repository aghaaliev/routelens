import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from threading import Event
from time import monotonic
from uuid import uuid4

import httpx
import onnx
import pytest
import pytest_asyncio
import respx
from conftest import MemoryTelemetryStore
from onnx import TensorProto, helper
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.http.models import QueryResponse
from redis.exceptions import ConnectionError as RedisConnectionError

from gateway.app import cache as cache_module
from gateway.app import create_app
from gateway.app.cache import CompletionCache
from gateway.app.contracts import (
    CacheResult,
    ChatCompletionRequest,
    ChatCompletionResponse,
    TextMessage,
)
from gateway.app.deadlines import Deadline
from gateway.app.embedding import OnnxEmbedder
from gateway.app.settings import Settings
from gateway.tests.cache_fixtures import MemoryRedis

QUERY = "describe Alice in 10 words"
SEMANTIC = "please describe Alice in 10 words"
ENTITY_MISMATCH = "describe Bob in 10 words"
NUMBER_MISMATCH = "describe Alice in 11 words"
BOUNDARY_A = "could you describe Alice in 10 words"
BOUNDARY_B = "would you describe Alice in 10 words"
BELOW = "can you describe Alice in 10 words"
ZERO = "zero embedding"
CHAT_PATH = "/v1/chat/completions"
PROVIDER_URL = "https://provider.test/v1/chat/completions"
HEADERS = {"Authorization": "Bearer gateway-test-key"}
VECTORS = {
    QUERY: (1.0, 0.0),
    SEMANTIC: (3.0, 0.0),
    ENTITY_MISMATCH: (1.0, 0.0),
    NUMBER_MISMATCH: (1.0, 0.0),
    BOUNDARY_A: (0.0, 1.0),
    BOUNDARY_B: (0.0, -1.0),
    BELOW: (-1.0, 0.0),
    ZERO: (0.0, 0.0),
}


def make_embedding_artifact(path: Path, version: int = 1) -> Path:
    # CategoryMapper and Gather turn a controlled text corpus into distinct real vectors.
    graph = helper.make_graph(
        [
            helper.make_node(
                "CategoryMapper",
                ["text"],
                ["vector_index"],
                domain="ai.onnx.ml",
                cats_strings=list(VECTORS),
                cats_int64s=list(range(len(VECTORS))),
                default_int64=len(VECTORS) - 1,
            ),
            helper.make_node("Gather", ["vectors", "vector_index"], ["embedding"]),
        ],
        "cache-vector-corpus",
        [helper.make_tensor_value_info("text", TensorProto.STRING, [1])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 2])],
        initializer=[
            helper.make_tensor(
                "vectors",
                TensorProto.FLOAT,
                [len(VECTORS), 2],
                [number for vector in VECTORS.values() for number in vector],
            )
        ],
    )
    model = helper.make_model(
        graph,
        ir_version=8,
        model_version=version,
        opset_imports=[
            helper.make_opsetid("", 13),
            helper.make_opsetid("ai.onnx.ml", 2),
        ],
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


@pytest.fixture
def embedding_artifact(tmp_path: Path) -> Path:
    return make_embedding_artifact(tmp_path / "embedding.onnx")


@pytest_asyncio.fixture
async def embedder(embedding_artifact: Path) -> AsyncIterator[OnnxEmbedder]:
    embedding = await OnnxEmbedder.load(embedding_artifact)
    try:
        yield embedding
    finally:
        embedding.close()


@dataclass
class CacheBackends:
    redis: MemoryRedis
    qdrant: AsyncQdrantClient
    collection: str
    embedder: OnnxEmbedder
    stack: AsyncExitStack

    def cache(
        self,
        *,
        threshold: float = 0.95,
        timeout_ms: int = 500,
        policy_revision: str = "policy-v1",
        embedder: OnnxEmbedder | None = None,
    ) -> CompletionCache:
        cache = CompletionCache(
            self.redis,
            self.qdrant,
            embedder if embedder is not None else self.embedder,
            collection=self.collection,
            threshold=threshold,
            ttl_seconds=3600,
            timeout_ms=timeout_ms,
            policy_revision=policy_revision,
        )
        self.stack.push_async_callback(cache.close)
        return cache


@pytest_asyncio.fixture
async def backends(embedder: OnnxEmbedder) -> AsyncIterator[CacheBackends]:
    qdrant = AsyncQdrantClient(location=":memory:")
    async with AsyncExitStack() as stack:
        stack.push_async_callback(qdrant.close)
        yield CacheBackends(
            MemoryRedis(), qdrant, f"cache_{uuid4().hex}", embedder, stack
        )


def request_for(text: str, **options: object) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": "routelens-auto",
            "messages": [TextMessage(role="user", content=text)],
            "temperature": 0.0,
            **options,
        }
    )


def completion(text: str) -> ChatCompletionResponse:
    return ChatCompletionResponse.model_validate(
        {
            "id": "chatcmpl-from-cache",
            "created": 1,
            "object": "chat.completion",
            "model": "cached-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        }
    )


def deadline(clock: Callable[[], float] = monotonic) -> Deadline:
    return Deadline(clock() + 2, clock)


async def seed(
    cache: CompletionCache,
    requests: list[ChatCompletionRequest],
) -> dict[str, str]:
    prepared = []
    for request in requests:
        miss, context = await cache.lookup(request, "default", deadline())
        assert miss == CacheResult(
            hit=False, similarity=None, guard_passed=False, cached_response=None
        )
        assert context is not None
        prepared.append((request.messages[-1].content, context))
    entry_ids = {}
    for prompt, context in prepared:
        assert prompt is not None
        await cache.store(context, completion(prompt), deadline())
        entry_ids[prompt] = context.entry_id
    return entry_ids


@asynccontextmanager
async def gateway_client(
    settings: Settings,
    store: MemoryTelemetryStore,
    cache: CompletionCache,
    clock: Callable[[], float] = monotonic,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings, telemetry_store=store, clock=clock, cache=cache)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        yield client


async def chat(
    client: httpx.AsyncClient, request: ChatCompletionRequest
) -> httpx.Response:
    return await client.post(
        CHAT_PATH,
        headers=HEADERS,
        json=request.model_dump(mode="json", exclude_none=True),
    )


@pytest.mark.asyncio
async def test_onnx_embedding_loads_and_runs_the_controlled_corpus(
    embedder: OnnxEmbedder, embedding_artifact: Path, tmp_path: Path
) -> None:
    assert embedder.revision is not None
    assert embedder.dimensions == 2
    assert await embedder.embed(QUERY) == [1.0, 0.0]
    assert await embedder.embed(SEMANTIC) == [1.0, 0.0]
    assert await embedder.embed(BOUNDARY_A) == [0.0, 1.0]
    assert await embedder.embed(BOUNDARY_B) == [0.0, -1.0]
    assert await embedder.embed(BELOW) == [-1.0, 0.0]
    assert await embedder.embed(ZERO) is None

    same = await OnnxEmbedder.load(embedding_artifact)
    other = await OnnxEmbedder.load(make_embedding_artifact(tmp_path / "v2.onnx", 2))
    missing = await OnnxEmbedder.load(tmp_path / "missing.onnx")
    try:
        assert same.revision == embedder.revision
        assert other.revision is not None and other.revision != embedder.revision
        assert await other.embed(BOUNDARY_A) == [0.0, 1.0]
        assert missing.revision is None
        assert missing.dimensions is None
        assert await missing.embed(QUERY) is None
    finally:
        same.close()
        other.close()
        missing.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("page_size", [2, 32], ids=["ties-span-pages", "single-page"])
async def test_qdrant_reuses_first_verified_candidate_at_inclusive_threshold(
    backends: CacheBackends,
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    monkeypatch: pytest.MonkeyPatch,
    page_size: int,
) -> None:
    monkeypatch.setattr(cache_module, "_PAGE_SIZE", page_size)
    cache = backends.cache(threshold=0.0)
    entries = await seed(
        cache,
        [
            request_for(text)
            for text in (ENTITY_MISMATCH, BOUNDARY_A, BOUNDARY_B, BELOW)
        ],
    )
    expected = min((BOUNDARY_A, BOUNDARY_B), key=entries.__getitem__)
    real_query = backends.qdrant.query_points
    retrieved_scores = []

    async def out_of_order(*args: object, **kwargs: object) -> QueryResponse:
        offset = kwargs.pop("offset")
        limit = kwargs.pop("limit")
        response = await real_query(*args, **kwargs, offset=0, limit=len(entries))
        # Real Qdrant calculates scores. Reverse tie order across or within pages.
        ordered = sorted(
            response.points,
            key=lambda point: (point.score, point.payload["entry_id"]),
            reverse=True,
        )
        page = ordered[offset : offset + limit]
        retrieved_scores.extend(point.score for point in page)
        return QueryResponse(points=page)

    monkeypatch.setattr(backends.qdrant, "query_points", out_of_order)
    async with gateway_client(gateway_settings, telemetry_store, cache) as client:
        with respx.mock(assert_all_called=False) as upstream:
            provider = upstream.post(PROVIDER_URL).respond(500)
            response = await chat(client, request_for(QUERY))
            assert provider.call_count == 0

    assert retrieved_scores[:3] == [1.0, 0.0, 0.0]
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == f"chatcmpl-{response.headers['X-Request-ID']}"
    assert data["id"] != "chatcmpl-from-cache"
    assert data["created"] > 1
    assert data["model"] == "cached-model"
    assert data["choices"][0]["message"]["content"] == expected
    assert "usage" not in data
    (record,) = telemetry_store.records
    assert record.cache_hit and record.cache_guard_passed is True
    assert record.cache_similarity == 0.0
    assert (record.provider, record.model) == (None, "cached-model")
    assert (record.router_score, record.selected_tier, record.router_reason) == (
        None,
        None,
        None,
    )
    assert (
        record.prompt_tokens,
        record.completion_tokens,
        record.estimated_cost_usd,
    ) == (
        0,
        0,
        Decimal(0),
    )


@pytest.mark.asyncio
async def test_below_threshold_is_not_inspected(
    backends: CacheBackends,
) -> None:
    cache = backends.cache(threshold=0.01)
    await seed(cache, [request_for(BOUNDARY_A)])
    result, _ = await cache.lookup(request_for(QUERY), "default", deadline())
    assert result == CacheResult(
        hit=False, similarity=None, guard_passed=False, cached_response=None
    )


@pytest.mark.asyncio
async def test_expired_or_invalid_payload_is_not_reused(
    backends: CacheBackends,
) -> None:
    cache = backends.cache()
    await seed(cache, [request_for(SEMANTIC)])
    (key,) = backends.redis.values
    for invalid in ("{}", "{"):
        backends.redis.values[key] = invalid
        result, _ = await cache.lookup(request_for(QUERY), "default", deadline())
        assert result == CacheResult(
            hit=False, similarity=1.0, guard_passed=True, cached_response=None
        )
    del backends.redis.values[key]
    result, _ = await cache.lookup(request_for(QUERY), "default", deadline())
    assert result == CacheResult(
        hit=False, similarity=1.0, guard_passed=True, cached_response=None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [ENTITY_MISMATCH, NUMBER_MISMATCH])
async def test_guard_rejection_reaches_provider_and_records_candidate(
    backends: CacheBackends,
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    text: str,
) -> None:
    cache = backends.cache()
    await seed(cache, [request_for(text)])
    async with gateway_client(gateway_settings, telemetry_store, cache) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL).respond(
                json=completion("fresh answer").model_dump(
                    mode="json", exclude_none=True
                )
            )
            response = await chat(client, request_for(QUERY))
            assert provider.call_count == 1

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "fresh answer"
    (record,) = telemetry_store.records
    assert record.cache_hit is False
    assert record.cache_similarity == 1.0
    assert record.cache_guard_passed is False
    assert (record.provider, record.model) == ("primary", "model-a")
    assert (record.prompt_tokens, record.completion_tokens) == (8, 4)


@pytest.mark.asyncio
async def test_highest_verified_candidate_wins_even_if_backend_order_is_wrong(
    backends: CacheBackends, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = backends.cache(threshold=0.0)
    await seed(cache, [request_for(BOUNDARY_A), request_for(SEMANTIC)])
    real_query = backends.qdrant.query_points

    async def lowest_first(*args: object, **kwargs: object) -> QueryResponse:
        response = await real_query(*args, **kwargs)
        return QueryResponse(
            points=sorted(response.points, key=lambda point: point.score)
        )

    monkeypatch.setattr(backends.qdrant, "query_points", lowest_first)
    result, _ = await cache.lookup(request_for(QUERY), "default", deadline())
    assert result.hit is True
    assert result.similarity == 1.0
    assert result.guard_passed is True
    assert result.cached_response is not None
    assert result.cached_response.choices[0].message.content == SEMANTIC


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mismatch",
    ["tenant", "user", "policy", "transform", "ordered-messages", "settings", "alias"],
)
async def test_scope_filter_and_verification_reject_identical_vectors(
    backends: CacheBackends,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    cache = backends.cache()
    seed_options: dict[str, object] = {}
    query_options: dict[str, object] = {}
    tenant = "default"
    alternate = None
    if mismatch == "tenant":
        tenant = "other-tenant"
    elif mismatch == "user":
        seed_options["user"] = "customer-a"
        query_options["user"] = "customer-b"
    elif mismatch == "policy":
        cache = backends.cache(policy_revision="policy-v2")
    elif mismatch == "transform":
        alternate = await OnnxEmbedder.load(
            make_embedding_artifact(tmp_path / "v2.onnx", 2)
        )
        cache = backends.cache(embedder=alternate)
    elif mismatch == "ordered-messages":
        policy_messages = [
            TextMessage(role="system", content="use short answers"),
            TextMessage(role="developer", content="use metric units"),
        ]
        seed_options["messages"] = [
            *policy_messages,
            TextMessage(role="user", content=SEMANTIC),
        ]
        query_options["messages"] = [
            *reversed(policy_messages),
            TextMessage(role="user", content=QUERY),
        ]
    elif mismatch == "settings":
        seed_options["max_completion_tokens"] = 20
        query_options["max_completion_tokens"] = 30
    else:
        query_options["model"] = "different-alias"

    try:
        await seed(backends.cache(), [request_for(SEMANTIC, **seed_options)])
        lookup = request_for(QUERY, **query_options)
        filtered, _ = await cache.lookup(lookup, tenant, deadline())
        assert filtered == CacheResult(
            hit=False, similarity=None, guard_passed=False, cached_response=None
        )

        real_query = backends.qdrant.query_points

        async def ignore_filter(*args: object, **kwargs: object) -> QueryResponse:
            kwargs["query_filter"] = None
            return await real_query(*args, **kwargs)

        monkeypatch.setattr(backends.qdrant, "query_points", ignore_filter)
        rejected, _ = await cache.lookup(lookup, tenant, deadline())
        assert rejected == CacheResult(
            hit=False, similarity=1.0, guard_passed=False, cached_response=None
        )
    finally:
        if alternate is not None:
            alternate.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    [
        "redis-exact-read",
        "redis-payload-read",
        "redis-write",
        "qdrant-query",
        "qdrant-write",
    ],
)
async def test_cache_backend_failure_leaves_the_provider_response_available(
    backends: CacheBackends,
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    cache = backends.cache()
    if operation in {"redis-payload-read", "qdrant-query"}:
        await seed(cache, [request_for(SEMANTIC)])
    hits = []

    async def unavailable(*args: object, **kwargs: object) -> None:
        hits.append(operation)
        if operation.startswith("qdrant"):
            raise ResponseHandlingException(httpx.ConnectError("Qdrant is unreachable"))
        raise RedisConnectionError("Redis is unreachable")

    if operation == "redis-payload-read":
        redis_get = backends.redis.get

        async def fail_on_payload(key: str) -> str | bytes | None:
            value = await redis_get(key)
            if value is not None:
                await unavailable()
            return value

        monkeypatch.setattr(backends.redis, "get", fail_on_payload)
    else:
        target, method = {
            "redis-exact-read": (backends.redis, "get"),
            "redis-write": (backends.redis, "set"),
            "qdrant-query": (backends.qdrant, "query_points"),
            "qdrant-write": (backends.qdrant, "upsert"),
        }[operation]
        monkeypatch.setattr(target, method, unavailable)

    async with gateway_client(gateway_settings, telemetry_store, cache) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL).respond(
                json=completion("provided").model_dump(mode="json", exclude_none=True)
            )
            response = await chat(client, request_for(QUERY))
            assert provider.call_count == 1

    assert hits
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "provided"
    (record,) = telemetry_store.records
    assert record.cache_hit is False
    assert record.cache_similarity == (
        1.0 if operation == "redis-payload-read" else None
    )
    assert record.cache_guard_passed is (operation == "redis-payload-read")
    assert record.provider == "primary"


@dataclass
class Clock:
    now: float = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase", ["exact", "embedding", "semantic", "guard", "payload"]
)
async def test_shared_cache_budget_expires_at_75_ms_and_serves_from_provider(
    backends: CacheBackends,
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    await seed(backends.cache(), [request_for(SEMANTIC)])
    cache = backends.cache(timeout_ms=75)
    clock = Clock()
    entered = Event()
    closed = Event()
    release_guard = Event()
    real_get = backends.redis.get
    real_embed = backends.embedder.embed
    real_fingerprint = cache_module.semantic_guard_fingerprint

    async def stalled() -> None:
        if entered.is_set():
            return
        entered.set()
        try:
            await asyncio.Future[None]()
        finally:
            closed.set()

    async def read_exact(key: str) -> str | bytes | None:
        if phase == "exact" or (phase == "payload" and key in backends.redis.values):
            await stalled()
        if phase != "exact" and clock.now < 0.040:
            # Forty milliseconds spent on exact lookup also count against the next phase.
            clock.now = 0.040
        return await real_get(key)

    async def embed(text: str) -> list[float] | None:
        await stalled()
        return await real_embed(text)

    async def query_semantic(*args: object, **kwargs: object) -> QueryResponse:
        await stalled()
        return QueryResponse(points=[])

    def guard(text: str) -> str | None:
        if not entered.is_set():
            entered.set()
            if not release_guard.wait(timeout=2):
                raise RuntimeError("test did not release the guard worker")
            closed.set()
        return real_fingerprint(text)

    monkeypatch.setattr(asyncio.get_running_loop(), "time", clock)
    monkeypatch.setattr(backends.redis, "get", read_exact)
    if phase == "embedding":
        monkeypatch.setattr(backends.embedder, "embed", embed)
    elif phase == "semantic":
        monkeypatch.setattr(backends.qdrant, "query_points", query_semantic)
    elif phase == "guard":
        monkeypatch.setattr(cache_module, "semantic_guard_fingerprint", guard)

    async with gateway_client(
        gateway_settings, telemetry_store, cache, clock
    ) as client:
        with respx.mock as upstream:
            provider = upstream.post(PROVIDER_URL).respond(
                json=completion("served on timeout").model_dump(
                    mode="json", exclude_none=True
                )
            )
            finished = Event()
            task = asyncio.create_task(chat(client, request_for(QUERY)))
            task.add_done_callback(lambda _: finished.set())
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                assert clock.now == (0.0 if phase == "exact" else 0.040)
                clock.now = 0.074
                await asyncio.sleep(0)
                assert provider.call_count == 0
                assert not finished.is_set()
                clock.now = 0.075
                assert await asyncio.to_thread(finished.wait, 2)
                response = await task
                assert provider.call_count == 1
                if phase == "guard":
                    assert not closed.is_set()
                else:
                    assert closed.is_set()
            finally:
                release_guard.set()
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "served on timeout"
    (record,) = telemetry_store.records
    assert record.total_latency_ms == pytest.approx(75)
    assert record.cache_hit is False
    assert record.cache_similarity == (1.0 if phase in {"guard", "payload"} else None)
    assert record.cache_guard_passed is (phase == "payload")
