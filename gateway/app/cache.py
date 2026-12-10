"""Redis completion payloads and Qdrant semantic candidate lookup."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from time import monotonic, time
from typing import Protocol
from uuid import UUID

from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ApiException
from redis.asyncio import Redis
from redis.exceptions import RedisError

from .cache_guard import semantic_guard_fingerprint
from .contracts import (
    CacheResult,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Contract,
)
from .deadlines import Deadline
from .settings import Settings

logger = logging.getLogger(__name__)

_CACHE_VERSION = "routelens:completion:v1"
_PAGE_SIZE = 32
_WORKER_CAPACITY = 8
_EXPIRATION_SWEEP_SECONDS = 300
_WRITE_TIMEOUT_SECONDS = 0.5


class _CacheWorkerFull(Exception):
    """All cache preparation slots are occupied."""


_CACHE_ERRORS = (ApiException, RedisError, OSError, ValueError, _CacheWorkerFull)


class RedisCacheClient(Protocol):
    def get(self, key: str, /) -> Awaitable[bytes | str | None]: ...

    def set(self, key: str, value: str, /, *, ex: int) -> Awaitable[object]: ...


class Embedder(Protocol):
    @property
    def revision(self) -> str | None: ...

    async def embed(self, text: str) -> list[float] | None: ...


def cache_eligible(request: ChatCompletionRequest) -> bool:
    return (
        not request.stream
        and request.temperature == 0
        and request.top_p in (None, 1)
        and (request.response_format is None or request.response_format.type == "text")
        and request.tools is None
        and request.tool_choice is None
        and request.parallel_tool_calls is None
        and request.messages[-1].role == "user"
        and all(
            message.role in ("system", "developer") for message in request.messages[:-1]
        )
    )


def _cacheable_completion(response: ChatCompletionResponse) -> bool:
    choice = response.choices[0]
    message = choice.message
    return (
        choice.finish_reason == "stop"
        and message.content is not None
        and bool(message.content.strip())
        and message.refusal is None
        and message.tool_calls is None
    )


def _digest(*values: object) -> str:
    canonical = json.dumps(
        values, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(canonical.encode()).hexdigest()


def _redis_key(entry_id: str) -> str:
    return f"{_CACHE_VERSION}:{entry_id}"


@dataclass(slots=True)
class CacheContext:
    """Prepared request metadata carried from lookup through successful completion."""

    scope: str
    entry_id: str
    text: str
    semantic_scope: str | None
    vector: list[float] | None = None
    guard_fingerprint: str | None = None
    guard_evaluated: bool = False


class _StoredCompletion(Contract):
    scope: str
    entry_id: str
    guard_fingerprint: str | None
    response: ChatCompletionResponse


class _IndexedCompletion(Contract):
    scope: str
    entry_id: str
    guard_fingerprint: str | None
    expires_at: float


def _stored_completion(raw: str | bytes | None) -> _StoredCompletion | None:
    if raw is not None:
        try:
            return _StoredCompletion.model_validate_json(raw)
        except ValidationError:
            logger.debug("Ignoring invalid Redis completion cache data")
    return None


def _indexed_completion(point: models.ScoredPoint) -> _IndexedCompletion | None:
    try:
        entry = _IndexedCompletion.model_validate(point.payload)
    except ValidationError:
        return None
    if len(entry.entry_id) != 64 or any(
        char not in "0123456789abcdef" for char in entry.entry_id
    ):
        return None
    return entry


def _point_id(scope: str, entry_id: str) -> str:
    return str(UUID(hex=_digest(scope, entry_id)[:32]))


@dataclass(slots=True)
class _LookupObservation:
    first_similarity: float | None = None
    first_guard_passed: bool = False
    hit_similarity: float | None = None

    def inspect(self, similarity: float) -> bool:
        if self.first_similarity is None:
            self.first_similarity = similarity
            return True
        return False

    def result(self, response: ChatCompletionResponse | None) -> CacheResult:
        if response is not None:
            return CacheResult(
                hit=True,
                similarity=self.hit_similarity,
                guard_passed=True,
                cached_response=response,
            )
        return CacheResult(
            hit=False,
            similarity=self.first_similarity,
            guard_passed=self.first_guard_passed,
            cached_response=None,
        )


def _candidate_order(candidate: tuple[float, models.ScoredPoint]) -> tuple[float, str]:
    score, point = candidate
    entry_id = (point.payload or {}).get("entry_id")
    return -score, entry_id if isinstance(entry_id, str) else str(point.id)


class CompletionCache:
    def __init__(
        self,
        redis: RedisCacheClient,
        qdrant: AsyncQdrantClient | None,
        embedder: Embedder | None,
        *,
        collection: str,
        threshold: float,
        ttl_seconds: int,
        timeout_ms: int,
        policy_revision: str,
    ) -> None:
        self._redis = redis
        self._redis_connection: Redis | None = None
        self._qdrant = qdrant
        self._embedder = embedder if qdrant is not None else None
        self._collection = collection
        self._collection_dimensions: int | None = None
        self._collection_lock = asyncio.Lock()
        self._threshold = threshold
        self._ttl_seconds = ttl_seconds
        self._next_expiration_sweep = monotonic() + _EXPIRATION_SWEEP_SECONDS
        self._timeout = timeout_ms / 1000
        self._policy_revision = policy_revision
        self._worker = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="completion-cache"
        )
        self._pending_jobs = 0

    @classmethod
    def open(
        cls, settings: Settings, *, policy_revision: str, embedder: Embedder | None
    ) -> "CompletionCache":
        if settings.redis_url is None:
            raise ValueError("Redis is required for completion caching")
        redis: Redis = Redis.from_url(str(settings.redis_url))
        qdrant = None
        if (
            settings.qdrant_url is not None
            and embedder is not None
            and embedder.revision
        ):
            key = settings.qdrant_api_key
            qdrant = AsyncQdrantClient(
                url=str(settings.qdrant_url),
                api_key=key.get_secret_value() if key is not None else None,
                check_compatibility=False,
            )
        cache = cls(
            redis,
            qdrant,
            embedder,
            collection=settings.qdrant_collection,
            threshold=settings.cache_similarity_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
            timeout_ms=settings.cache_timeout_ms,
            policy_revision=policy_revision,
        )
        cache._redis_connection = redis
        return cache

    async def close(self) -> None:
        self._worker.shutdown(wait=False, cancel_futures=True)
        try:
            if self._qdrant is not None:
                await self._qdrant.close()
        finally:
            if self._redis_connection is not None:
                await self._redis_connection.aclose()

    def _context(self, request: ChatCompletionRequest, tenant_id: str) -> CacheContext:
        options = request.model_dump(
            mode="json", exclude_none=True, exclude={"messages", "max_tokens", "user"}
        )
        if request.max_tokens is not None:
            options["max_completion_tokens"] = request.max_tokens
        options["temperature"] = 0.0
        policy_messages = [
            message.model_dump(mode="json", exclude_none=True)
            for message in request.messages[:-1]
        ]
        user_message = request.messages[-1]
        assert user_message.role == "user"
        scope = _digest(
            _CACHE_VERSION,
            tenant_id,
            request.user,
            self._policy_revision,
            options,
            policy_messages,
            user_message.name,
        )
        revision = self._embedder.revision if self._embedder is not None else None
        return CacheContext(
            scope=scope,
            entry_id=_digest(scope, user_message.content),
            text=user_message.content,
            semantic_scope=_digest(scope, revision) if revision is not None else None,
        )

    def _deadline(self, request_deadline: Deadline) -> Deadline:
        clock = request_deadline.clock
        return Deadline(min(request_deadline.when, clock() + self._timeout), clock)

    async def lookup(
        self, request: ChatCompletionRequest, tenant_id: str, deadline: Deadline
    ) -> tuple[CacheResult | None, CacheContext | None]:
        if not cache_eligible(request):
            return None, None

        lookup_deadline = self._deadline(deadline)
        context = None
        observed = _LookupObservation()
        try:
            async with lookup_deadline.enforce():
                context = await self._run(partial(self._context, request, tenant_id))
                lookup_deadline.check()
                response = await self._lookup(context, observed, lookup_deadline)
        except _CACHE_ERRORS as exc:
            logger.debug("Completion cache lookup failed (%s)", type(exc).__name__)
            response = None
        return observed.result(response), context if response is None else None

    async def _lookup(
        self, context: CacheContext, observed: _LookupObservation, deadline: Deadline
    ) -> ChatCompletionResponse | None:
        raw = await self._redis.get(_redis_key(context.entry_id))
        deadline.check()
        if raw is not None:
            observed.inspect(1.0)
            exact = await self._run(partial(_stored_completion, raw))
            deadline.check()
            if (
                exact is not None
                and exact.entry_id == context.entry_id
                and exact.scope == context.scope
            ):
                observed.first_guard_passed = True
                if _cacheable_completion(exact.response):
                    observed.hit_similarity = 1.0
                    return exact.response

        if (
            self._embedder is None
            or self._qdrant is None
            or context.semantic_scope is None
        ):
            return None
        context.vector = await self._embedder.embed(context.text)
        deadline.check()
        if context.vector is None:
            return None
        if not await self._ensure_collection(
            self._qdrant, len(context.vector), create=False
        ):
            return None
        deadline.check()

        async for similarity, point in self._candidates(
            self._qdrant, context.vector, context.semantic_scope, deadline
        ):
            similarity = min(similarity, 1.0)
            is_first = observed.inspect(similarity)
            candidate = _indexed_completion(point)
            if (
                candidate is None
                or candidate.scope != context.semantic_scope
                or candidate.expires_at <= time()
            ):
                continue

            if candidate.entry_id != context.entry_id:
                guard = await self._guard(context)
                deadline.check()
                if guard is None or candidate.guard_fingerprint != guard:
                    continue

            if is_first:
                observed.first_guard_passed = True
            raw = await self._redis.get(_redis_key(candidate.entry_id))
            deadline.check()
            live = (
                await self._run(partial(_stored_completion, raw))
                if raw is not None
                else None
            )
            deadline.check()
            if live is None:
                continue
            if (
                live.entry_id != candidate.entry_id
                or live.scope != context.scope
                or live.guard_fingerprint != candidate.guard_fingerprint
            ):
                if is_first:
                    observed.first_guard_passed = False
                continue
            if _cacheable_completion(live.response):
                observed.hit_similarity = similarity
                return live.response
        return None

    async def _candidates(
        self,
        qdrant: AsyncQdrantClient,
        vector: list[float],
        scope: str,
        deadline: Deadline,
    ) -> AsyncIterator[tuple[float, models.ScoredPoint]]:
        filters = models.Filter(
            must=[
                models.FieldCondition(
                    key="scope", match=models.MatchValue(value=scope)
                ),
                models.FieldCondition(key="expires_at", range=models.Range(gt=time())),
            ]
        )
        offset = 0
        pending: list[tuple[float, models.ScoredPoint]] = []
        while True:
            result = await qdrant.query_points(
                collection_name=self._collection,
                query=vector,
                query_filter=filters,
                with_payload=True,
                limit=_PAGE_SIZE,
                offset=offset,
            )
            deadline.check()
            # Apply the inclusive threshold locally. Cosine rounding may cross ±1 by
            # a few float32 ULPs, which need to fit the CacheResult contract.
            for point in result.points:
                if self._threshold <= point.score <= 1.000001:
                    pending.append((point.score, point))
            pending.sort(key=_candidate_order)
            exhausted = len(result.points) < _PAGE_SIZE or any(
                point.score < self._threshold for point in result.points
            )
            if exhausted:
                for candidate in pending:
                    yield candidate
                return

            # Finish each score group before inspecting it so ties crossing page
            # boundaries also use the cache entry ID.
            if pending:
                last_score = pending[-1][0]
                split = next(
                    index for index, item in enumerate(pending) if item[0] == last_score
                )
                for candidate in pending[:split]:
                    yield candidate
                del pending[:split]
            offset += len(result.points)

    async def _run[T](self, operation: Callable[[], T]) -> T:
        if self._pending_jobs >= _WORKER_CAPACITY:
            raise _CacheWorkerFull("The completion cache worker is at capacity")

        def finished(job: asyncio.Future[T]) -> None:
            self._pending_jobs -= 1
            if not job.cancelled():
                job.exception()

        job = asyncio.get_running_loop().run_in_executor(self._worker, operation)
        self._pending_jobs += 1
        job.add_done_callback(finished)
        return await asyncio.shield(job)

    async def _guard(self, context: CacheContext) -> str | None:
        if context.guard_evaluated:
            return context.guard_fingerprint
        try:
            context.guard_fingerprint = await self._run(
                partial(semantic_guard_fingerprint, context.text)
            )
        except Exception as exc:
            logger.debug("Completion cache guard failed (%s)", type(exc).__name__)
        context.guard_evaluated = True
        return context.guard_fingerprint

    async def store(
        self,
        context: CacheContext,
        response: ChatCompletionResponse,
        deadline: Deadline,
    ) -> None:
        if not _cacheable_completion(response):
            return
        # A first write can create the vector collection after the client response.
        clock = deadline.clock
        write_deadline = Deadline(
            min(deadline.when, clock() + _WRITE_TIMEOUT_SECONDS), clock
        )
        try:
            async with write_deadline.enforce():
                await self._store(context, response, write_deadline)
        except _CACHE_ERRORS as exc:
            logger.debug("Completion cache write failed (%s)", type(exc).__name__)

    async def _store(
        self,
        context: CacheContext,
        response: ChatCompletionResponse,
        deadline: Deadline,
    ) -> None:
        guard = (
            await self._guard(context) if context.semantic_scope is not None else None
        )
        payload = _StoredCompletion(
            scope=context.scope,
            entry_id=context.entry_id,
            guard_fingerprint=guard,
            response=response.model_copy(update={"usage": None}),
        )
        serialized = await self._run(payload.model_dump_json)
        deadline.check()
        expires_at = time() + self._ttl_seconds
        await self._redis.set(
            _redis_key(context.entry_id),
            serialized,
            ex=self._ttl_seconds,
        )

        if (
            self._qdrant is None
            or self._embedder is None
            or context.semantic_scope is None
        ):
            return
        vector = context.vector
        if vector is None:
            vector = await self._embedder.embed(context.text)
        if vector is None:
            return
        deadline.check()
        await self._index(self._qdrant, context, vector, guard, expires_at)

    async def _ensure_collection(
        self, qdrant: AsyncQdrantClient, dimensions: int, *, create: bool
    ) -> bool:
        if self._collection_dimensions is not None:
            return self._collection_dimensions == dimensions
        async with self._collection_lock:
            if self._collection_dimensions is not None:
                return self._collection_dimensions == dimensions
            if not await qdrant.collection_exists(self._collection):
                if not create:
                    return False
                try:
                    await qdrant.create_collection(
                        self._collection,
                        vectors_config=models.VectorParams(
                            size=dimensions, distance=models.Distance.COSINE
                        ),
                    )
                except (ApiException, ValueError):
                    if not await qdrant.collection_exists(self._collection):
                        raise
            info = await qdrant.get_collection(self._collection)
            params = info.config.params.vectors
            if (
                not isinstance(params, models.VectorParams)
                or params.distance != models.Distance.COSINE
            ):
                return False
            self._collection_dimensions = params.size
            return params.size == dimensions

    async def _index(
        self,
        qdrant: AsyncQdrantClient,
        context: CacheContext,
        vector: list[float],
        guard: str | None,
        expires_at: float,
    ) -> None:
        scope = context.semantic_scope
        assert scope is not None
        if not await self._ensure_collection(qdrant, len(vector), create=True):
            return

        payload = _IndexedCompletion(
            scope=scope,
            entry_id=context.entry_id,
            guard_fingerprint=guard,
            expires_at=expires_at,
        )
        try:
            await qdrant.upsert(
                self._collection,
                [
                    models.PointStruct(
                        id=_point_id(scope, context.entry_id),
                        vector=vector,
                        payload=payload.model_dump(mode="json"),
                    )
                ],
                wait=True,
            )
        except _CACHE_ERRORS:
            self._collection_dimensions = None
            raise
        await self._sweep_expired(qdrant)

    async def _sweep_expired(self, qdrant: AsyncQdrantClient) -> None:
        now = monotonic()
        if now < self._next_expiration_sweep:
            return
        self._next_expiration_sweep = now + _EXPIRATION_SWEEP_SECONDS
        expires = models.FieldCondition(
            key="expires_at", range=models.Range(lte=time())
        )
        try:
            await qdrant.delete(
                self._collection,
                models.FilterSelector(filter=models.Filter(must=[expires])),
                wait=False,
            )
        except _CACHE_ERRORS as exc:
            logger.debug(
                "Completion cache expiration sweep failed (%s)", type(exc).__name__
            )
