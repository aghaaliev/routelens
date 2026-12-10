"""Tenant-scoped aggregation of persisted completion telemetry and judge scores."""

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, NamedTuple

from fastapi import APIRouter, Query, Request, Response
from pydantic import field_serializer
from sqlalchemy import Integer, and_, func, inspect, literal, select
from sqlalchemy.engine import URL, Connection
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.responses import JSONResponse

from .contracts import (
    APIError,
    APIErrorEnvelope,
    Contract,
    Milliseconds,
    Nonempty,
    NonnegativeInt,
    PositiveInt,
)
from .settings import TenantAuthenticator
from .shadow_worker import SHADOW_EVALUATIONS
from .telemetry import REQUEST_TELEMETRY, SERVED_COMPLETION

logger = logging.getLogger(__name__)
router = APIRouter()
_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


class ParetoModel(Contract):
    model: Nonempty
    p95_latency_ms: Milliseconds
    mean_estimated_cost_usd: Decimal | None
    mean_primary_score: float | None
    completed: PositiveInt
    priced: NonnegativeInt
    judged: NonnegativeInt

    @field_serializer("mean_estimated_cost_usd", when_used="json")
    def serialize_cost(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


class ParetoResponse(Contract):
    start: datetime
    end: datetime
    models: list[ParetoModel]
    frontier: list[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelAggregate:
    model: str
    p95_latency_ms: float
    completed: int
    priced: int
    judged: int
    total_estimated_cost_usd: Decimal | None
    total_primary_score: int | None

    def as_response(self) -> ParetoModel:
        cost = self.total_estimated_cost_usd
        score = self.total_primary_score
        return ParetoModel(
            model=self.model,
            p95_latency_ms=self.p95_latency_ms,
            mean_estimated_cost_usd=cost / self.priced if cost is not None else None,
            mean_primary_score=score / self.judged if score is not None else None,
            completed=self.completed,
            priced=self.priced,
            judged=self.judged,
        )


class _ObjectivePoint(NamedTuple):
    cost: Fraction
    quality: Fraction
    latency: float


def _dominates(candidate: _ObjectivePoint, other: _ObjectivePoint) -> bool:
    return (
        candidate != other
        and candidate.cost <= other.cost
        and candidate.quality >= other.quality
        and candidate.latency <= other.latency
    )


def pareto_frontier(models: Iterable[ModelAggregate]) -> list[str]:
    points: dict[str, _ObjectivePoint] = {}
    for model in models:
        if model.total_estimated_cost_usd is None or model.total_primary_score is None:
            continue
        # Keep both means exact during comparison.
        points[model.model] = _ObjectivePoint(
            cost=Fraction(model.total_estimated_cost_usd) / model.priced,
            quality=Fraction(model.total_primary_score, model.judged),
            latency=model.p95_latency_ms,
        )
    return sorted(
        model
        for model, point in points.items()
        if not any(_dominates(candidate, point) for candidate in points.values())
    )


class PostgresAnalyticsStore:
    def __init__(self, url: URL | str, *, schema: str | None = None) -> None:
        self._schema = schema
        self._engine = create_async_engine(
            url,
            isolation_level="REPEATABLE READ",
            pool_pre_ping=True,
            connect_args={"timeout": 5, "command_timeout": 10},
            hide_parameters=True,
        )
        if schema is not None:
            self._engine.update_execution_options(schema_translate_map={None: schema})

    async def close(self) -> None:
        await self._engine.dispose()

    async def aggregate(
        self, tenant_id: str, start: datetime, end: datetime
    ) -> list[ModelAggregate]:
        telemetry = REQUEST_TELEMETRY
        evaluations = SHADOW_EVALUATIONS

        def tables_exist(connection: Connection) -> tuple[bool, bool]:
            inspector = inspect(connection)
            return (
                inspector.has_table(telemetry.name, schema=self._schema),
                inspector.has_table(evaluations.name, schema=self._schema),
            )

        async with self._engine.connect() as connection:
            # The writers create tables lazily. Shadow evaluation can also be disabled.
            has_telemetry, has_evaluations = await connection.run_sync(tables_exist)
            if not has_telemetry:
                return []
            source = (
                telemetry.outerjoin(
                    evaluations,
                    and_(
                        telemetry.c.request_id == evaluations.c.request_id,
                        telemetry.c.model == evaluations.c.primary_model,
                    ),
                )
                if has_evaluations
                else telemetry
            )
            score = (
                evaluations.c.score_primary
                if has_evaluations
                else literal(None, Integer)
            )
            cost = telemetry.c.estimated_cost_usd
            statement = (
                select(
                    telemetry.c.model,
                    func.percentile_disc(0.95)
                    .within_group(telemetry.c.total_latency_ms)
                    .label("p95_latency_ms"),
                    func.count().label("completed"),
                    func.count(cost).label("priced"),
                    func.count(score).label("judged"),
                    func.sum(cost).label("total_estimated_cost_usd"),
                    func.sum(score).label("total_primary_score"),
                )
                .select_from(source)
                .where(
                    telemetry.c.tenant_id == tenant_id,
                    telemetry.c.completed_at >= start,
                    telemetry.c.completed_at < end,
                    SERVED_COMPLETION,
                )
                .group_by(telemetry.c.model)
            )
            return [
                ModelAggregate(
                    model=row.model,
                    p95_latency_ms=row.p95_latency_ms,
                    completed=row.completed,
                    priced=row.priced,
                    judged=row.judged,
                    total_estimated_cost_usd=row.total_estimated_cost_usd,
                    total_primary_score=row.total_primary_score,
                )
                for row in await connection.execute(statement)
            ]


def _utc_timestamp(value: str | None) -> datetime | None:
    if value is None or _TIMESTAMP.fullmatch(value) is None:
        return None
    try:
        return datetime.fromisoformat(value.upper()).astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def _error(status: int, error: APIError) -> JSONResponse:
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        APIErrorEnvelope(error=error).model_dump(), status_code=status, headers=headers
    )


def _invalid_window(param: str, message: str) -> JSONResponse:
    return _error(
        400,
        APIError(
            type="invalid_request_error",
            code="invalid_request",
            param=param,
            message=message,
        ),
    )


def _unavailable() -> JSONResponse:
    return _error(
        503,
        APIError(
            type="server_error",
            code="provider_unavailable",
            param=None,
            message="Analytics is unavailable.",
        ),
    )


@router.get("/v1/analytics/pareto", response_model=ParetoResponse)
async def analytics_pareto(
    request: Request,
    response: Response,
    start: Annotated[
        str | None, Query(description="Inclusive RFC 3339 timestamp")
    ] = None,
    end: Annotated[
        str | None, Query(description="Exclusive RFC 3339 timestamp")
    ] = None,
) -> ParetoResponse | JSONResponse:
    authenticator: TenantAuthenticator | None = request.app.state.tenant_authenticator
    tenant_id = (
        authenticator.resolve(request.headers.getlist("authorization"))
        if authenticator is not None
        else None
    )
    if tenant_id is None:
        return _error(
            401,
            APIError(
                type="authentication_error",
                code="invalid_api_key",
                param=None,
                message="A valid gateway API key is required.",
            ),
        )

    window_start, window_end = _utc_timestamp(start), _utc_timestamp(end)
    if window_start is None or len(request.query_params.getlist("start")) != 1:
        return _invalid_window("start", "Supply one timezone-aware start timestamp.")
    if window_end is None or len(request.query_params.getlist("end")) != 1:
        return _invalid_window("end", "Supply one timezone-aware end timestamp.")
    if window_end <= window_start:
        return _invalid_window(
            "end", "The end timestamp must be after the start timestamp."
        )

    store: PostgresAnalyticsStore | None = request.app.state.analytics_store
    if store is None:
        return _unavailable()
    try:
        aggregates = await store.aggregate(tenant_id, window_start, window_end)
    except (SQLAlchemyError, TimeoutError, OSError) as error:
        logger.warning("Analytics query failed (%s)", type(error).__name__)
        return _unavailable()

    response.headers["Cache-Control"] = "no-store"
    return ParetoResponse(
        start=window_start,
        end=window_end,
        models=[
            model.as_response()
            for model in sorted(aggregates, key=lambda item: item.model)
        ],
        frontier=pareto_frontier(aggregates),
    )
