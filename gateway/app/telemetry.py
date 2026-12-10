"""Bounded request telemetry admission and asynchronous Postgres persistence."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal, Protocol

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Double,
    Index,
    MetaData,
    Numeric,
    Table,
    Text,
    and_,
    inspect,
    literal_column,
    text,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import URL, Connection
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from .contracts import RoutingReason, Tier

logger = logging.getLogger(__name__)

RequestOutcome = Literal["success", "error", "client_disconnected"]


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestTelemetry:
    request_id: str
    tenant_id: str | None
    completed_at: datetime
    outcome: RequestOutcome
    cache_hit: bool
    router_score: float | None
    selected_tier: Tier | None
    provider: str | None
    model: str | None
    ttft_ms: float | None
    total_latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    estimated_cost_usd: Decimal | None
    fallback_triggered: bool
    pricing_revision: str | None
    router_reason: RoutingReason | None = None
    router_latency_ms: float | None = None
    cache_similarity: float | None = None
    cache_guard_passed: bool | None = None


class TelemetryStore(Protocol):
    async def persist(self, record: RequestTelemetry) -> None: ...


REQUEST_TELEMETRY = Table(
    "request_telemetry",
    MetaData(),
    Column("request_id", Text, primary_key=True),
    Column("tenant_id", Text),
    Column("completed_at", DateTime(timezone=True), nullable=False),
    Column("outcome", Text, nullable=False),
    Column("cache_hit", Boolean, nullable=False),
    Column("cache_similarity", Double),
    Column("cache_guard_passed", Boolean),
    Column("router_score", Double),
    Column("selected_tier", Text),
    Column("router_reason", Text),
    Column("router_latency_ms", Double),
    Column("provider", Text),
    Column("model", Text),
    Column("ttft_ms", Double),
    Column("total_latency_ms", Double, nullable=False),
    Column("prompt_tokens", Numeric),
    Column("completion_tokens", Numeric),
    Column("estimated_cost_usd", Numeric),
    Column("fallback_triggered", Boolean, nullable=False),
    Column("pricing_revision", Text),
)
# Keep the predicate identical in the index and the analytics query. A constant
# outcome lets PostgreSQL use the partial index even with generic prepared plans.
SERVED_COMPLETION = and_(
    REQUEST_TELEMETRY.c.outcome == literal_column("'success'"),
    REQUEST_TELEMETRY.c.model.is_not(None),
)
Index(
    "ix_request_telemetry_analytics_window",
    REQUEST_TELEMETRY.c.tenant_id,
    REQUEST_TELEMETRY.c.completed_at,
    postgresql_where=SERVED_COMPLETION,
)


async def prepare_request_telemetry(
    connection: AsyncConnection, *, schema: str | None = None
) -> None:
    # Multiple gateway workers may see the first request at the same time.
    await connection.execute(
        text("SELECT pg_advisory_xact_lock(hashtext('routelens.request_telemetry'))")
    )
    await connection.run_sync(_prepare_request_telemetry, schema)


def _prepare_request_telemetry(connection: Connection, schema: str | None) -> None:
    REQUEST_TELEMETRY.create(connection, checkfirst=True)
    columns = {
        column["name"]
        for column in inspect(connection).get_columns(
            REQUEST_TELEMETRY.name, schema=schema
        )
    }
    missing = [
        f"ADD COLUMN {name} {sql_type}"
        for name, sql_type in (
            ("router_reason", "TEXT"),
            ("router_latency_ms", "DOUBLE PRECISION"),
            ("cache_similarity", "DOUBLE PRECISION"),
            ("cache_guard_passed", "BOOLEAN"),
        )
        if name not in columns
    ]
    if missing:
        quote = connection.dialect.identifier_preparer.quote
        table = quote(REQUEST_TELEMETRY.name)
        if schema is not None:
            table = f"{quote(schema)}.{table}"
        connection.exec_driver_sql(f"ALTER TABLE {table} {', '.join(missing)}")


class PostgresTelemetryStore:
    def __init__(self, url: URL | str, *, schema: str | None = None) -> None:
        self._schema = schema
        self._engine = create_async_engine(
            url,
            pool_pre_ping=True,
            connect_args={"timeout": 5, "command_timeout": 10},
            hide_parameters=True,
        )
        if schema is not None:
            self._engine.update_execution_options(schema_translate_map={None: schema})
        self._prepared = False

    async def persist(self, record: RequestTelemetry) -> None:
        if not self._prepared:
            async with self._engine.begin() as connection:
                await prepare_request_telemetry(connection, schema=self._schema)
            self._prepared = True

        statement = insert(REQUEST_TELEMETRY).values(asdict(record))
        statement = statement.on_conflict_do_nothing(
            index_elements=[REQUEST_TELEMETRY.c.request_id]
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def close(self) -> None:
        await self._engine.dispose()


class TelemetryReservation:
    def __init__(self, submit: Callable[[RequestTelemetry], None]) -> None:
        self._submit: Callable[[RequestTelemetry], None] | None = submit

    def finalize(self, record: RequestTelemetry) -> None:
        if self._submit is None:
            raise RuntimeError("telemetry reservation already finalized")
        self._submit(record)
        self._submit = None


class TelemetryHandoff:
    """Hold capacity from request admission through successful persistence."""

    def __init__(self, capacity: int, store: TelemetryStore) -> None:
        if capacity <= 0:
            raise ValueError("telemetry capacity must be positive")
        self._capacity = capacity
        self._store = store
        self._queue: asyncio.Queue[RequestTelemetry | None] = asyncio.Queue(
            maxsize=capacity
        )
        self._outstanding = 0
        self._drained = asyncio.Event()
        self._drained.set()
        self._closing = False
        self._worker: asyncio.Task[None] | None = None
        self.overload_count = 0

    async def start(self) -> None:
        if self._worker is not None:
            raise RuntimeError("telemetry handoff already started")
        self._worker = asyncio.create_task(self._write_records())

    def reserve(self) -> TelemetryReservation | None:
        if self._worker is None or self._closing:
            return None
        if self._outstanding >= self._capacity:
            self.overload_count += 1
            return None
        self._outstanding += 1
        self._drained.clear()
        return TelemetryReservation(self._queue.put_nowait)

    async def drain(self) -> None:
        await self._drained.wait()

    async def close(self) -> None:
        if self._worker is None or self._worker.cancelled():
            return
        if not self._closing:
            self._closing = True
            if self._outstanding == 0:
                self._queue.put_nowait(None)
        try:
            await self._worker
        except asyncio.CancelledError:
            if self._outstanding:
                logger.error(
                    "Telemetry shutdown was interrupted with %d unpersisted requests",
                    self._outstanding,
                )
            raise

    async def _write_records(self) -> None:
        while True:
            record = await self._queue.get()
            try:
                if record is None:
                    return
                await self._persist_with_retry(record)
            finally:
                self._queue.task_done()
            self._outstanding -= 1
            if self._outstanding == 0:
                self._drained.set()
                if self._closing:
                    return

    async def _persist_with_retry(self, record: RequestTelemetry) -> None:
        delay = 0.25
        while True:
            try:
                await self._store.persist(record)
                return
            except Exception as error:
                logger.warning(
                    "Telemetry write for %s failed (%s), retrying in %.2f seconds",
                    record.request_id,
                    type(error).__name__,
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 5.0)
