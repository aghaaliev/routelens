"""Consume shadow evaluations and acknowledge only durably recorded work."""

import asyncio
import logging
from collections.abc import Callable
from time import monotonic
from typing import Protocol, cast
from uuid import uuid4

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import ResponseError
from sqlalchemy import (
    Boolean,
    Column,
    Integer,
    MetaData,
    Numeric,
    Table,
    Text,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from .contracts import ShadowEvalRecord
from .deadlines import Deadline, DeadlineExceeded
from .provider import ProviderError
from .shadow_enqueue import SHADOW_JOB_FIELD, ShadowJob
from .shadow_judge import ShadowEvaluator

logger = logging.getLogger(__name__)

type _RedisText = str | bytes
type _StreamEntry = tuple[_RedisText, dict[_RedisText, _RedisText]]


SHADOW_EVALUATIONS = Table(
    "shadow_evaluations",
    MetaData(),
    Column("request_id", Text, primary_key=True),
    Column("primary_model", Text, nullable=False),
    Column("shadow_model", Text, nullable=False),
    Column("swapped_order", Boolean, nullable=False),
    Column("judge_winner", Text, nullable=False),
    Column("score_primary", Integer, nullable=False),
    Column("score_shadow", Integer, nullable=False),
    Column("judge_rationale", Text, nullable=False),
    Column("cost_delta_usd", Numeric(18, 8), nullable=False),
)


async def prepare_shadow_evaluations(
    connection: AsyncConnection, *, schema: str = "public"
) -> None:
    # Startup can race across gateway processes sharing the same database.
    await connection.execute(
        text("SELECT pg_advisory_xact_lock(hashtext(:table_name))"),
        {"table_name": f"{schema}.{SHADOW_EVALUATIONS.name}"},
    )
    await connection.run_sync(SHADOW_EVALUATIONS.create, checkfirst=True)


class ShadowStore(Protocol):
    async def exists(self, request_id: str) -> bool: ...

    async def persist(
        self, request_id: str, record: ShadowEvalRecord, deadline: Deadline
    ) -> None: ...


class PostgresShadowStore:
    def __init__(self, url: URL | str, *, schema: str | None = None) -> None:
        self._engine = create_async_engine(
            url,
            pool_pre_ping=True,
            connect_args={"timeout": 5, "command_timeout": 10},
            hide_parameters=True,
        )
        if schema is not None:
            self._engine.update_execution_options(schema_translate_map={None: schema})
        self._schema = schema or "public"
        self._prepared = False

    async def _prepare(self) -> None:
        if self._prepared:
            return
        async with self._engine.begin() as connection:
            await prepare_shadow_evaluations(connection, schema=self._schema)
        self._prepared = True

    async def exists(self, request_id: str) -> bool:
        await self._prepare()
        statement = select(SHADOW_EVALUATIONS.c.request_id).where(
            SHADOW_EVALUATIONS.c.request_id == request_id
        )
        async with self._engine.connect() as connection:
            return (await connection.scalar(statement)) is not None

    async def persist(
        self, request_id: str, record: ShadowEvalRecord, deadline: Deadline
    ) -> None:
        deadline.check()
        await self._prepare()
        statement = insert(SHADOW_EVALUATIONS).values(
            request_id=request_id, **record.model_dump()
        )
        statement = statement.on_conflict_do_nothing(
            index_elements=[SHADOW_EVALUATIONS.c.request_id]
        )
        async with self._engine.begin() as connection:
            await connection.execute(text("SET LOCAL synchronous_commit = on"))
            deadline.check()
            await connection.execute(statement)
            # Leave the transaction by rollback if the insert used the last of the budget.
            deadline.check()

    async def close(self) -> None:
        await self._engine.dispose()


class ShadowWorker:
    def __init__(
        self,
        redis: Redis,
        store: ShadowStore,
        evaluator: ShadowEvaluator,
        *,
        stream: str,
        group: str,
        timeout_ms: int,
        clock: Callable[[], float] = monotonic,
        consumer: str | None = None,
    ) -> None:
        self._redis = redis
        self._store = store
        self._evaluator = evaluator
        self._stream = stream
        self._group = group
        self._consumer = consumer or uuid4().hex
        self._timeout_ms = timeout_ms
        self._clock = clock
        self._group_ready = False
        self._claim_cursor: _RedisText = "0-0"
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._task is not None:
            raise RuntimeError("shadow worker already started")
        self._task = asyncio.create_task(self._run(), name="shadow-worker")

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _run(self) -> None:
        delay = 0.25
        while True:
            try:
                await self.run_once(block_ms=1_000)
                delay = 0.25
            except Exception as error:
                logger.warning(
                    "Shadow worker failed (%s), retrying in %.2f seconds",
                    type(error).__name__,
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 5.0)

    async def run_once(self, *, block_ms: int | None = None) -> bool:
        if not self._group_ready:
            try:
                await self._redis.xgroup_create(
                    self._stream, self._group, id="0-0", mkstream=True
                )
            except ResponseError as exc:
                if not str(exc).startswith("BUSYGROUP"):
                    raise
            self._group_ready = True

        try:
            entry = await self._next_entry(block_ms)
            if entry is None:
                return False
            await self._process(entry)
        except ResponseError as exc:
            if str(exc).startswith("NOGROUP"):
                self._group_ready = False
                self._claim_cursor = "0-0"
            raise
        return True

    async def _next_entry(self, block_ms: int | None) -> _StreamEntry | None:
        # Allow an active consumer its whole execution budget before taking over.
        cursor, entries, *_ = await self._redis.xautoclaim(
            self._stream,
            self._group,
            self._consumer,
            self._timeout_ms + 1_000,
            start_id=self._claim_cursor,
            count=1,
        )
        self._claim_cursor = cursor
        if entries:
            return cast(_StreamEntry, entries[0])

        deliveries = await self._redis.xreadgroup(
            self._group,
            self._consumer,
            {self._stream: ">"},
            count=1,
            block=block_ms,
        )
        if isinstance(deliveries, dict):
            # The RESP3 parser groups message batches under their stream names.
            batches = (batch for stream in deliveries.values() for batch in stream)
        else:
            batches = (batch for _, batch in deliveries)
        return next(
            (cast(_StreamEntry, batch[0]) for batch in batches if batch), None
        )

    async def _process(self, entry: _StreamEntry) -> None:
        message_id, fields = entry
        deadline = Deadline(self._clock() + self._timeout_ms / 1_000, self._clock)
        raw = fields.get(SHADOW_JOB_FIELD) or fields.get(SHADOW_JOB_FIELD.encode())
        persisted = False
        try:
            if raw is not None:
                job = ShadowJob.model_validate_json(raw)
                async with deadline.enforce() as timer:
                    persisted = await self._store.exists(job.request_id)
                    if not persisted:
                        record = await self._evaluator.evaluate(job, deadline)
                        if record is not None:
                            deadline.check()
                            await self._store.persist(job.request_id, record, deadline)
                            persisted = True
                    if persisted:
                        timer.reschedule(None)
        except (DeadlineExceeded, ProviderError, ValidationError) as error:
            logger.debug(
                "Dropping incomplete shadow evaluation (%s)", type(error).__name__
            )

        if persisted:
            # The configured group owns the stream. Acknowledge and remove the prompt
            # together so a worker exit cannot strand an acknowledged payload.
            async with self._redis.pipeline(transaction=True) as delivery:
                delivery.xack(self._stream, self._group, message_id)
                delivery.xdel(self._stream, message_id)
                await delivery.execute()
        else:
            # Redis 7 clears pending IDs for discarded entries on XAUTOCLAIM.
            await self._redis.xdel(self._stream, message_id)
