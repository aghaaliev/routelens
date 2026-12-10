import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
import respx
from conftest import MemoryTelemetryStore
from pydantic import HttpUrl, RedisDsn, SecretStr
from redis.asyncio.client import Pipeline
from sqlalchemy import Executable, Result, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.sql.dml import Insert

from gateway.app import create_app
from gateway.app.pricing import PricingTable
from gateway.app.provider import OpenAIProvider
from gateway.app.settings import Settings
from gateway.app.shadow_enqueue import SHADOW_JOB_FIELD, ShadowJob
from gateway.app.shadow_judge import ShadowEvaluator
from gateway.app.shadow_worker import (
    SHADOW_EVALUATIONS,
    PostgresShadowStore,
    ShadowWorker,
)
from gateway.tests.shadow_fixtures import ShadowRedis
from gateway.tests.shadow_fixtures import shadow_redis as _shadow_redis  # noqa: F401

SHADOW_BASE_URL = "https://shadow.test/v1"
JUDGE_BASE_URL = "https://judge.test/v1"
SHADOW_URL = f"{SHADOW_BASE_URL}/chat/completions"
JUDGE_URL = f"{JUDGE_BASE_URL}/chat/completions"
WORKER_TIMEOUT_MS = 5_000
PRICING = {
    "revision": "shadow-worker-test-v1",
    "providers": {
        "primary": {
            "model-a": {
                "prompt_usd_per_million": "2.00",
                "completion_usd_per_million": "4.00",
            }
        },
        "fallback": {
            "model-b": {
                "prompt_usd_per_million": "0.50",
                "completion_usd_per_million": "1.25",
            }
        },
    },
}


@dataclass
class Clock:
    now: float = 100.0

    def __call__(self) -> float:
        return self.now

    def expire_worker(self) -> None:
        self.now += WORKER_TIMEOUT_MS / 1_000


@dataclass(frozen=True)
class ShadowDatabase:
    store: PostgresShadowStore
    observer: AsyncEngine

    async def rows(self) -> list[dict[str, object]]:
        async with self.observer.connect() as connection:
            result = await connection.execute(select(SHADOW_EVALUATIONS))
            return [dict(row) for row in result.mappings()]


@pytest_asyncio.fixture
async def shadow_database() -> AsyncIterator[ShadowDatabase]:
    url = os.environ.get("ROUTELENS_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Set ROUTELENS_TEST_POSTGRES_URL to a PostgreSQL asyncpg URL")

    schema = f"routelens_test_{uuid4().hex}"
    observer = create_async_engine(
        url, execution_options={"schema_translate_map": {None: schema}}
    )
    store = PostgresShadowStore(url, schema=schema)
    try:
        async with observer.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        yield ShadowDatabase(store, observer)
    finally:
        try:
            await store.close()
        finally:
            try:
                async with observer.begin() as connection:
                    await connection.execute(
                        text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    )
            finally:
                await observer.dispose()


@pytest_asyncio.fixture
async def evaluator(gateway_settings: Settings) -> AsyncIterator[ShadowEvaluator]:
    pricing = PricingTable.model_validate(PRICING)
    async with httpx.AsyncClient(timeout=None) as client:
        shadow = OpenAIProvider(
            client,
            name="fallback",
            model="model-b",
            base_url=SHADOW_BASE_URL,
            api_key="shadow-test-key",
        )
        judge = OpenAIProvider(
            client,
            name="primary",
            model="judge",
            base_url=JUDGE_BASE_URL,
            api_key="judge-test-key",
        )
        yield ShadowEvaluator(
            shadow, judge, pricing, gateway_settings, swap_order=lambda: False
        )


@pytest.fixture
def job() -> ShadowJob:
    return ShadowJob(
        request_id=uuid4().hex,
        request_json=json.dumps(
            {
                "model": "routelens-auto",
                "messages": [{"role": "user", "content": "Name a moon of Jupiter."}],
            }
        ),
        primary_provider="primary",
        primary_model="model-a",
        primary_answer="Titan.",
        primary_cost_usd=Decimal("0.00032000"),
    )


def _completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 20, "total_tokens": 80},
        },
    )


def _judgment(first: int, second: int) -> httpx.Response:
    return _completion(
        json.dumps(
            {"score_first": first, "score_second": second, "rationale": "Accuracy."}
        )
    )


def _worker(
    redis: ShadowRedis,
    database: ShadowDatabase,
    evaluator: ShadowEvaluator,
    clock: Clock,
    consumer: str,
) -> ShadowWorker:
    return ShadowWorker(
        redis.client,
        database.store,
        evaluator,
        stream=redis.stream,
        group=redis.group,
        timeout_ms=WORKER_TIMEOUT_MS,
        clock=clock,
        consumer=consumer,
    )


async def _enqueue(redis: ShadowRedis, job: ShadowJob) -> bytes:
    return await redis.client.xadd(
        redis.stream, {SHADOW_JOB_FIELD: job.model_dump_json()}
    )


async def _pending(redis: ShadowRedis) -> int:
    summary = await redis.client.xpending(redis.stream, redis.group)
    return summary["pending"]


@asynccontextmanager
async def _delivery(worker: ShadowWorker) -> AsyncIterator[asyncio.Task[bool]]:
    task = asyncio.create_task(worker.run_once())
    try:
        yield task
    finally:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_redelivery_after_commit_and_before_ack_preserves_one_evaluation(
    shadow_redis: ShadowRedis,
    shadow_database: ShadowDatabase,
    evaluator: ShadowEvaluator,
    job: ShadowJob,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis = shadow_redis
    clock = Clock()
    worker = _worker(redis, shadow_database, evaluator, clock, "before-crash")
    message_id = await _enqueue(redis, job)
    ack_started = asyncio.Event()

    async def block_ack(delivery: Pipeline) -> list[int]:
        assert [command for command, _ in delivery.command_stack] == [
            ("XACK", redis.stream, redis.group, message_id),
            ("XDEL", redis.stream, message_id),
        ]
        ack_started.set()
        return await asyncio.Future[list[int]]()

    with respx.mock(assert_all_called=True) as routes:
        shadow = routes.post(SHADOW_URL).mock(return_value=_completion("Europa."))
        judge = routes.post(JUDGE_URL).mock(
            side_effect=[_judgment(1, 9), _judgment(7, 3)]
        )
        with monkeypatch.context() as patch:
            patch.setattr(Pipeline, "execute", block_ack)
            async with _delivery(worker) as delivery:
                await asyncio.wait_for(ack_started.wait(), timeout=5)
                assert await _pending(redis) == 1
                # A separate Postgres connection can only see the committed row.
                (saved,) = await shadow_database.rows()
                assert saved["request_id"] == job.request_id
                assert (saved["primary_model"], saved["shadow_model"]) == (
                    "model-a",
                    "model-b",
                )
                assert (saved["score_primary"], saved["score_shadow"]) == (2, 8)
                assert saved["swapped_order"] is False
                assert saved["judge_winner"] == "shadow"
                assert isinstance(saved["cost_delta_usd"], Decimal)
                assert (
                    saved["cost_delta_usd"].as_tuple()
                    == Decimal("-0.00026500").as_tuple()
                )
                delivery.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await delivery

        assert await _pending(redis) == 1
        # Age the pending delivery in Redis without a real-time sleep.
        await redis.client.xclaim(
            redis.stream,
            redis.group,
            "before-crash",
            0,
            [message_id],
            idle=WORKER_TIMEOUT_MS * 2,
        )
        restarted = _worker(redis, shadow_database, evaluator, clock, "after-crash")
        assert await asyncio.wait_for(restarted.run_once(), timeout=5)
        assert await _pending(redis) == 0
        assert await redis.client.xlen(redis.stream) == 0
        assert await shadow_database.rows() == [saved]
        assert shadow.call_count == 1
        assert judge.call_count == 2


@pytest.mark.asyncio
async def test_worker_interrupted_during_shadow_request_leaves_delivery_pending(
    shadow_redis: ShadowRedis,
    shadow_database: ShadowDatabase,
    evaluator: ShadowEvaluator,
    job: ShadowJob,
) -> None:
    provider_started = asyncio.Event()

    async def block_provider(_: httpx.Request) -> httpx.Response:
        provider_started.set()
        return await asyncio.Future[httpx.Response]()

    redis = shadow_redis
    worker = _worker(redis, shadow_database, evaluator, Clock(), "interrupted")
    await _enqueue(redis, job)
    with respx.mock(assert_all_called=False) as routes:
        routes.post(SHADOW_URL).mock(side_effect=block_provider)
        judge = routes.post(JUDGE_URL).respond(500)
        async with _delivery(worker) as delivery:
            await asyncio.wait_for(provider_started.wait(), timeout=5)
            delivery.cancel()
            with pytest.raises(asyncio.CancelledError):
                await delivery

        assert judge.call_count == 0

    assert await _pending(redis) == 1
    assert await shadow_database.rows() == []


@pytest.mark.asyncio
async def test_worker_expiry_while_judging_discards_without_completed_record_or_ack(
    shadow_redis: ShadowRedis,
    shadow_database: ShadowDatabase,
    evaluator: ShadowEvaluator,
    job: ShadowJob,
) -> None:
    clock = Clock()
    redis = shadow_redis
    worker = _worker(redis, shadow_database, evaluator, clock, "judge-expiry")
    await _enqueue(redis, job)
    judging = asyncio.Event()
    release = asyncio.Event()

    async def hold_judgment(_: httpx.Request) -> httpx.Response:
        judging.set()
        await release.wait()
        return _judgment(1, 9)

    with respx.mock(assert_all_called=True) as routes:
        routes.post(SHADOW_URL).mock(return_value=_completion("Europa."))
        judge = routes.post(JUDGE_URL).mock(side_effect=hold_judgment)
        async with _delivery(worker) as delivery:
            await asyncio.wait_for(judging.wait(), timeout=5)
            clock.expire_worker()
            release.set()
            assert await delivery

        assert judge.call_count == 1

    assert await shadow_database.rows() == []
    assert await _pending(redis) == 1
    assert await redis.client.xlen(redis.stream) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True], ids=["expiry", "interruption"])
async def test_worker_rolls_back_insert_if_stopped_before_commit(
    shadow_redis: ShadowRedis,
    shadow_database: ShadowDatabase,
    evaluator: ShadowEvaluator,
    job: ShadowJob,
    monkeypatch: pytest.MonkeyPatch,
    interrupt: bool,
) -> None:
    redis = shadow_redis
    clock = Clock()
    worker = _worker(redis, shadow_database, evaluator, clock, "precommit")
    await _enqueue(redis, job)
    inserted = asyncio.Event()
    release = asyncio.Event()
    original_execute = AsyncConnection.execute

    async def hold_after_insert(
        connection: AsyncConnection, statement: Executable, *args: Any, **kwargs: Any
    ) -> Result[Any]:
        result = await original_execute(connection, statement, *args, **kwargs)
        if (
            isinstance(statement, Insert)
            and statement.table.name == SHADOW_EVALUATIONS.name
        ):
            inserted.set()
            await release.wait()
        return result

    monkeypatch.setattr(AsyncConnection, "execute", hold_after_insert)
    with respx.mock(assert_all_called=True) as routes:
        routes.post(SHADOW_URL).mock(return_value=_completion("Europa."))
        routes.post(JUDGE_URL).mock(side_effect=[_judgment(1, 9), _judgment(7, 3)])
        async with _delivery(worker) as delivery:
            await asyncio.wait_for(inserted.wait(), timeout=5)
            assert await shadow_database.rows() == []
            assert await _pending(redis) == 1
            if interrupt:
                delivery.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await delivery
            else:
                clock.expire_worker()
                release.set()
                assert await delivery

    assert await shadow_database.rows() == []
    assert await _pending(redis) == 1
    if not interrupt:
        assert await redis.client.xlen(redis.stream) == 0


@pytest.mark.asyncio
async def test_app_lifespan_enqueues_and_evaluates_after_serving_client(
    shadow_redis: ShadowRedis,
    shadow_database: ShadowDatabase,
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = make_url(os.environ["ROUTELENS_TEST_POSTGRES_URL"])
    pricing_file = tmp_path / "pricing.json"
    pricing_file.write_text(json.dumps(PRICING), encoding="utf-8")
    settings = gateway_settings.model_copy(
        update={
            "pricing_file": pricing_file,
            "fallback_base_url": HttpUrl(SHADOW_BASE_URL),
            "fallback_api_key": SecretStr("shadow-test-key"),
            "fallback_tier_3_model": "model-b",
            "redis_url": RedisDsn(shadow_redis.url),
            "postgres_user": url.username or gateway_settings.postgres_user,
            "postgres_password": SecretStr(url.password or ""),
            "postgres_host": url.host or gateway_settings.postgres_host,
            "postgres_port": url.port or gateway_settings.postgres_port,
            "postgres_db": url.database or gateway_settings.postgres_db,
            "shadow_enabled": True,
            "shadow_sample_rate": 1.0,
            "shadow_stream": shadow_redis.stream,
            "shadow_consumer_group": shadow_redis.group,
            "shadow_provider": "fallback",
            "shadow_model": "model-b",
            "judge_provider": "primary",
            "judge_model": "judge",
            "shadow_enqueue_timeout_ms": 2_000,
        }
    )
    shadow_started, release_shadow = asyncio.Event(), asyncio.Event()
    judge_started, release_judge = asyncio.Event(), asyncio.Event()
    acknowledged = asyncio.Event()
    observed_orders: list[list[str]] = []
    execute = Pipeline.execute

    async def signal_ack(delivery: Pipeline) -> list[object]:
        commands = [command for command, _ in delivery.command_stack]
        result = await execute(delivery)
        if commands[0][:3] == ("XACK", shadow_redis.stream, shadow_redis.group):
            assert result == [1, 1]
            acknowledged.set()
        return result

    monkeypatch.setattr(Pipeline, "execute", signal_ack)
    monkeypatch.setattr(
        "gateway.app.PostgresShadowStore", lambda _: shadow_database.store
    )
    app = create_app(settings, telemetry_store=telemetry_store)

    async def shadow_response(_: httpx.Request) -> httpx.Response:
        shadow_started.set()
        await release_shadow.wait()
        return _completion("Europa.")

    async def primary_or_judge(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload["model"] == "model-a":
            return _completion("Titan.")
        assert payload["model"] == "judge"
        order = json.loads(payload["messages"][1]["content"])["answers"]
        observed_orders.append(order)
        judge_started.set()
        await release_judge.wait()
        return _judgment(9, 1) if order[0] == "Europa." else _judgment(1, 9)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
        ) as client,
    ):
        with respx.mock(assert_all_called=True) as routes:
            routes.post("https://provider.test/v1/chat/completions").mock(
                side_effect=primary_or_judge
            )
            routes.post(SHADOW_URL).mock(side_effect=shadow_response)
            request = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer gateway-test-key"},
                    json={
                        "model": "routelens-auto",
                        "messages": [
                            {"role": "user", "content": "Name a moon of Jupiter."}
                        ],
                    },
                )
            )
            try:
                await asyncio.wait_for(shadow_started.wait(), timeout=5)
                response = await asyncio.wait_for(request, timeout=5)
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == "Titan."
                assert not judge_started.is_set()

                release_shadow.set()
                await asyncio.wait_for(judge_started.wait(), timeout=5)
                assert await shadow_database.rows() == []
                assert await _pending(shadow_redis) == 1

                release_judge.set()
                await asyncio.wait_for(acknowledged.wait(), timeout=5)
                (saved,) = await shadow_database.rows()
                assert len(observed_orders) == 2
                assert saved["request_id"] == response.headers["X-Request-ID"]
                assert saved["swapped_order"] == (observed_orders[0][0] == "Europa.")
                assert (saved["score_primary"], saved["score_shadow"]) == (1, 9)
                assert observed_orders[0] == observed_orders[1][::-1]
            finally:
                release_shadow.set()
                release_judge.set()
                if not request.done():
                    request.cancel()
                    with suppress(asyncio.CancelledError):
                        await request
