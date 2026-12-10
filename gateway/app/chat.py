"""Chat completion admission, HTTP responses and request-level observation."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from time import time
from typing import Literal
from uuid import uuid4

import anyio
from anyio.abc import TaskGroup
from pydantic import ValidationError
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.types import Message, Receive, Scope, Send

from .cache import CompletionCache
from .circuit_breaker import BreakerOutcome, CircuitBreaker
from .contracts import (
    APIError,
    APIErrorEnvelope,
    CacheResult,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionUsage,
    ErrorCode,
    RoutingDecision,
    Tier,
)
from .deadlines import Deadline, DeadlineExceeded
from .pricing import PricingTable, round_total_usd
from .provider import ChatProvider, ProviderError
from .router import ComplexityRouter
from .settings import Settings, TenantAuthenticator
from .shadow_enqueue import ShadowEnqueuer, ShadowTextCapture
from .telemetry import RequestTelemetry, TelemetryHandoff

PUBLIC_MODEL = "routelens-auto"


def _api_error(
    status: int, code: ErrorCode, message: str, param: str | None = None
) -> APIErrorEnvelope:
    error_type: Literal["invalid_request_error", "authentication_error", "server_error"]
    if status == 401:
        error_type = "authentication_error"
    elif status < 500:
        error_type = "invalid_request_error"
    else:
        error_type = "server_error"
    return APIErrorEnvelope(
        error=APIError(message=message, type=error_type, param=param, code=code)
    )


def _invalid_param(exc: ValidationError) -> str | None:
    error = exc.errors(include_url=False, include_context=False, include_input=False)[0]
    loc = error["loc"]
    if loc and loc[0] == "messages" and len(loc) >= 2:
        if error["type"] in {"union_tag_invalid", "union_tag_not_found"}:
            loc = (*loc, "role")
        elif len(loc) >= 3 and loc[2] in {
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
        }:
            loc = (*loc[:2], *loc[3:])
    return ".".join(map(str, loc)) if loc else None


def _sse(payload: str) -> bytes:
    return f"data: {payload}\n\n".encode()


def _chunk_payload(chunk: ChatCompletionChunk, include_usage: bool) -> str:
    payload = chunk.model_dump(mode="json", exclude_none=True)
    if chunk.choices:
        payload["choices"][0]["finish_reason"] = chunk.choices[0].finish_reason
        if include_usage:
            payload["usage"] = None
    return json.dumps(payload, separators=(",", ":"))


def _has_token(chunk: ChatCompletionChunk) -> bool:
    if not chunk.choices:
        return False
    delta = chunk.choices[0].delta
    return bool(delta.content or delta.refusal) or any(
        call.function is not None
        and bool(call.function.name or call.function.arguments)
        for call in delta.tool_calls or ()
    )


@asynccontextmanager
async def _provider_phase(deadline: Deadline) -> AsyncIterator[None]:
    try:
        async with deadline.enforce():
            yield
    except ProviderError:
        deadline.check()
        raise


@dataclass(slots=True)
class _Attempt:
    provider: ChatProvider
    breaker: CircuitBreaker
    generation: int
    usage: CompletionUsage | None = None
    _finished: bool = False

    def finish(self, outcome: BreakerOutcome) -> None:
        if not self._finished:
            self.breaker.record(self.generation, outcome)
            self._finished = True


@dataclass(frozen=True, slots=True)
class ProviderCandidate:
    models: dict[Tier, ChatProvider]
    breaker: CircuitBreaker
    is_fallback: bool


@dataclass(slots=True)
class _Exchange:
    request_id: str
    created: int
    started: float
    tenant_id: str | None = None
    cache_result: CacheResult | None = None
    routing: RoutingDecision | None = None
    attempts: list[_Attempt] = field(default_factory=list)
    fallback_triggered: bool = False
    ttft_ms: float | None = None
    outcome: Literal["success", "error", "client_disconnected"] = "error"
    finished_at: float | None = None
    completed_at: datetime | None = None

    @property
    def completion_id(self) -> str:
        return f"chatcmpl-{self.request_id}"

    @property
    def headers(self) -> dict[str, str]:
        return {"X-Request-ID": self.request_id}

    def elapsed_ms(self, now: float) -> float:
        return (now - self.started) * 1000

    def observe(
        self, attempt: _Attempt, chunk: ChatCompletionChunk, now: float
    ) -> None:
        if self.ttft_ms is None and _has_token(chunk):
            self.ttft_ms = self.elapsed_ms(now)
        if chunk.usage is not None:
            attempt.usage = chunk.usage

    def record(self, now: float, pricing: PricingTable | None) -> RequestTelemetry:
        provider = self.attempts[-1].provider if self.attempts else None
        cache = self.cache_result
        cached_response = (
            cache.cached_response
            if cache is not None and self.outcome == "success"
            else None
        )
        finished_at = self.finished_at if self.finished_at is not None else now
        model = provider.model if provider is not None else None
        if cached_response is not None:
            model = cached_response.model
        usages = [
            attempt.usage for attempt in self.attempts if attempt.usage is not None
        ]
        prompt = completion = None
        cost = Decimal(0) if not self.attempts else None
        if len(usages) == len(self.attempts):
            prompt = sum(usage.prompt_tokens for usage in usages)
            completion = sum(usage.completion_tokens for usage in usages)
            if pricing is not None and self.attempts:
                costs: list[Decimal] = []
                for attempt, usage in zip(self.attempts, usages, strict=True):
                    charge = pricing.unrounded_cost(
                        attempt.provider.name,
                        attempt.provider.model,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                    )
                    if charge is None:
                        break
                    costs.append(charge)
                else:
                    cost = round_total_usd(costs)
        return RequestTelemetry(
            request_id=self.request_id,
            tenant_id=self.tenant_id,
            completed_at=self.completed_at or datetime.now(UTC),
            outcome=self.outcome,
            cache_hit=cached_response is not None,
            cache_similarity=cache.similarity if cache is not None else None,
            cache_guard_passed=cache.guard_passed if cache is not None else None,
            router_score=self.routing.complexity_score if self.routing else None,
            selected_tier=self.routing.selected_tier if self.routing else None,
            router_reason=self.routing.reason if self.routing else None,
            router_latency_ms=self.routing.router_latency_ms if self.routing else None,
            provider=provider.name if provider is not None else None,
            model=model,
            ttft_ms=self.ttft_ms,
            total_latency_ms=self.elapsed_ms(finished_at),
            prompt_tokens=prompt,
            completion_tokens=completion,
            estimated_cost_usd=cost,
            fallback_triggered=self.fallback_triggered,
            pricing_revision=pricing.revision if pricing is not None else None,
        )


@dataclass(frozen=True, slots=True)
class ChatService:
    settings: Settings
    authenticator: TenantAuthenticator
    candidates: tuple[ProviderCandidate, ...]
    router: ComplexityRouter
    telemetry: TelemetryHandoff
    pricing: PricingTable | None
    clock: Callable[[], float]
    cache: CompletionCache | None = None
    shadow: ShadowEnqueuer | None = None


class ChatResponse(Response):
    """Own the ASGI exchange so disconnects and final sends share its lifetime."""

    def __init__(self, request: Request, service: ChatService) -> None:
        super().__init__()
        self._request = request
        self._service = service

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        started = self._service.clock()
        reservation = self._service.telemetry.reserve()
        if reservation is None:
            error = _api_error(503, "gateway_overloaded", "The gateway is at capacity.")
            try:
                await JSONResponse(error.model_dump(), status_code=503)(
                    scope, receive, send
                )
            except OSError:
                return
            return

        exchange = _Exchange(
            request_id=uuid4().hex, created=int(time()), started=started
        )

        async def client_send(message: Message) -> None:
            try:
                await send(message)
            except OSError as exc:
                raise ClientDisconnect() from exc
            if message["type"] == "http.response.body" and not message.get(
                "more_body", False
            ):
                exchange.finished_at = self._service.clock()
                exchange.completed_at = datetime.now(UTC)

        try:
            async with anyio.create_task_group() as tasks:
                try:
                    await self._serve(exchange, tasks, client_send)
                except ClientDisconnect:
                    exchange.outcome = "client_disconnected"
                except asyncio.CancelledError:
                    if exchange.finished_at is None:
                        exchange.outcome = "client_disconnected"
                    raise
                finally:
                    tasks.cancel_scope.cancel()
        finally:
            reservation.finalize(
                exchange.record(self._service.clock(), self._service.pricing)
            )

    async def _watch_disconnect(self, tasks: TaskGroup, exchange: _Exchange) -> None:
        while True:
            if (await self._request.receive())["type"] == "http.disconnect":
                if exchange.finished_at is None:
                    exchange.outcome = "client_disconnected"
                    tasks.cancel_scope.cancel()
                return

    async def _json(self, response: JSONResponse, send: Send) -> None:
        await response(self._request.scope, self._request.receive, send)

    async def _error(
        self, status: int, error: APIErrorEnvelope, exchange: _Exchange, send: Send
    ) -> None:
        await self._json(
            JSONResponse(
                error.model_dump(), status_code=status, headers=exchange.headers
            ),
            send,
        )

    async def _serve(self, exchange: _Exchange, tasks: TaskGroup, send: Send) -> None:
        settings = self._service.settings
        clock = self._service.clock
        exchange.tenant_id = self._service.authenticator.resolve(
            self._request.headers.getlist("authorization")
        )
        if exchange.tenant_id is None:
            error = _api_error(
                401, "invalid_api_key", "A valid gateway API key is required."
            )
            await self._error(401, error, exchange, send)
            return

        try:
            body_deadline = Deadline(
                exchange.started
                + max(settings.request_timeout_ms, settings.first_chunk_timeout_ms)
                / 1000,
                clock,
            )
            async with body_deadline.enforce():
                body = await self._request.body()
                payload = ChatCompletionRequest.model_validate_json(body)
            tasks.start_soon(self._watch_disconnect, tasks, exchange)
            if payload.model != PUBLIC_MODEL:
                error = _api_error(
                    404,
                    "model_not_found",
                    "The requested model does not exist.",
                    "model",
                )
                await self._error(404, error, exchange, send)
                return

            initial_budget = (
                settings.first_chunk_timeout_ms
                if payload.stream
                else settings.request_timeout_ms
            )
            deadline = Deadline(exchange.started + initial_budget / 1000, clock)
            cache = self._service.cache
            cache_context = None
            if cache is not None:
                exchange.cache_result, cache_context = await cache.lookup(
                    payload, exchange.tenant_id, deadline
                )
                if (
                    exchange.cache_result is not None
                    and (cached := exchange.cache_result.cached_response) is not None
                ):
                    cached_completion = cached.model_copy(
                        update={
                            "id": exchange.completion_id,
                            "created": exchange.created,
                            "usage": None,
                        }
                    )
                    await self._send_completion(
                        cached_completion, exchange, deadline, send
                    )
                    return
            async with deadline.enforce():
                exchange.routing = await self._service.router.route(payload)
            completion = await self._try_providers(
                payload, exchange.routing.selected_tier, exchange, deadline, send
            )
            if (
                cache is not None and cache_context is not None and completion is not None
            ):
                await cache.store(cache_context, completion, deadline)
        except ValidationError as exc:
            error = _api_error(
                400,
                "invalid_request",
                "Invalid chat completion request.",
                _invalid_param(exc),
            )
            await self._error(400, error, exchange, send)
        except ProviderError as exc:
            await self._error(
                exc.status_code,
                _api_error(exc.status_code, exc.code, str(exc)),
                exchange,
                send,
            )
        except DeadlineExceeded as exc:
            error = _api_error(504, "provider_timeout", str(exc))
            await self._error(504, error, exchange, send)

    async def _try_providers(
        self,
        payload: ChatCompletionRequest,
        tier: Tier,
        exchange: _Exchange,
        deadline: Deadline,
        send: Send,
    ) -> ChatCompletionResponse | None:
        settings = self._service.settings
        last_error: ProviderError | DeadlineExceeded | None = None
        for candidate in self._service.candidates:
            deadline.check()
            started = self._service.clock()
            generation = candidate.breaker.admit()
            if generation is None:
                continue

            attempt = _Attempt(candidate.models[tier], candidate.breaker, generation)
            exchange.attempts.append(attempt)
            exchange.fallback_triggered = candidate.is_fallback
            phase_ms = (
                settings.provider_first_chunk_timeout_ms
                if payload.stream
                else settings.provider_response_timeout_ms
            )
            phase = deadline.cap_for_provider(started + phase_ms / 1000)
            connect = phase.cap_for_provider(
                started + settings.provider_connect_timeout_ms / 1000
            )
            try:
                if payload.stream:
                    await self._stream(payload, attempt, exchange, phase, connect, send)
                    return None
                return await self._complete(
                    payload, attempt, exchange, deadline, phase, connect, send
                )
            except (ProviderError, DeadlineExceeded) as exc:
                if exc.qualifying:
                    attempt.finish("failure")
                deadline.check()
                if not exc.qualifying:
                    raise
                last_error = exc
            finally:
                attempt.finish("neutral")

        deadline.check()
        if last_error is not None:
            raise last_error
        raise ProviderError(
            503, "provider_unavailable", "The upstream provider is unavailable."
        )

    async def _complete(
        self,
        payload: ChatCompletionRequest,
        attempt: _Attempt,
        exchange: _Exchange,
        deadline: Deadline,
        phase: Deadline,
        connect: Deadline,
        send: Send,
    ) -> ChatCompletionResponse:
        async with _provider_phase(phase):
            completion = await attempt.provider.complete(
                payload,
                completion_id=exchange.completion_id,
                created=exchange.created,
                connect=connect,
            )
            attempt.usage = completion.usage
        attempt.finish("success")
        await self._send_completion(completion, exchange, deadline, send)
        shadow = self._service.shadow
        choice = completion.choices[0]
        message = choice.message
        if (
            shadow is not None
            and choice.finish_reason == "stop"
            and message.content is not None
            and message.refusal is None
            and message.tool_calls is None
            and shadow.samples(attempt.provider.name, attempt.provider.model)
        ):
            shadow.submit(
                exchange.request_id,
                payload,
                primary_provider=attempt.provider.name,
                primary_model=attempt.provider.model,
                primary_answer=message.content,
                usage=attempt.usage,
            )
        return completion

    async def _send_completion(
        self,
        completion: ChatCompletionResponse,
        exchange: _Exchange,
        deadline: Deadline,
        send: Send,
    ) -> None:
        body = completion.model_dump(mode="json", exclude_none=True)
        body["choices"][0]["message"]["content"] = completion.choices[0].message.content
        response = JSONResponse(body, headers=exchange.headers)
        deadline.check()
        await self._json(response, send)
        exchange.outcome = "success"

    async def _stream(
        self,
        payload: ChatCompletionRequest,
        attempt: _Attempt,
        exchange: _Exchange,
        first_deadline: Deadline,
        connect: Deadline,
        send: Send,
    ) -> None:
        settings = self._service.settings
        clock = self._service.clock
        stream_deadline = Deadline(
            exchange.started + settings.stream_timeout_ms / 1000, clock
        )
        include_usage = (
            payload.stream_options is not None and payload.stream_options.include_usage
        )
        upstream = attempt.provider.stream(
            payload,
            completion_id=exchange.completion_id,
            created=exchange.created,
            connect=connect,
        )
        committed = False
        shadow = self._service.shadow
        capture: ShadowTextCapture | None = None

        async def forward(chunk: ChatCompletionChunk) -> None:
            exchange.observe(attempt, chunk, clock())
            if chunk.choices or include_usage:
                async with stream_deadline.enforce():
                    await send(
                        {
                            "type": "http.response.body",
                            "body": _sse(_chunk_payload(chunk, include_usage)),
                            "more_body": True,
                        }
                    )
            if capture is not None and chunk.choices:
                capture.observe(chunk.choices[0])

        try:
            try:
                async with _provider_phase(first_deadline):
                    first = await anext(upstream, None)
                    if first is None or not first.choices:
                        raise ProviderError()
                async with stream_deadline.enforce():
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 200,
                            "headers": [
                                (b"content-type", b"text/event-stream; charset=utf-8"),
                                (b"cache-control", b"no-cache"),
                                (b"x-request-id", exchange.request_id.encode()),
                            ],
                        }
                    )
                    committed = True
                if shadow is not None and shadow.samples(
                    attempt.provider.name, attempt.provider.model
                ):
                    capture = ShadowTextCapture()
                await forward(first)
                while True:
                    idle = stream_deadline.cap_for_provider(
                        clock() + settings.provider_stream_idle_timeout_ms / 1000
                    )
                    async with _provider_phase(idle):
                        chunk = await anext(upstream, None)
                    if chunk is None:
                        attempt.finish("success")
                        break
                    await forward(chunk)
                async with stream_deadline.enforce():
                    await send(
                        {
                            "type": "http.response.body",
                            "body": _sse("[DONE]"),
                            "more_body": False,
                        }
                    )
            finally:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
            exchange.outcome = "success"
            if (
                shadow is not None
                and capture is not None
                and (answer := capture.answer()) is not None
            ):
                shadow.submit(
                    exchange.request_id,
                    payload,
                    primary_provider=attempt.provider.name,
                    primary_model=attempt.provider.model,
                    primary_answer=answer,
                    usage=attempt.usage,
                )
        except (ProviderError, DeadlineExceeded) as exc:
            if not committed:
                raise
            if exc.qualifying:
                attempt.finish("failure")
            if exchange.finished_at is not None:
                return
            remaining = max(0.0, stream_deadline.when - clock())
            if remaining == 0 or isinstance(exc, DeadlineExceeded):
                error = _api_error(
                    504, "provider_timeout", "The chat completion timed out."
                )
            else:
                error = _api_error(502, exc.code, str(exc))
            # An already-expired stream can emit the error if the send needs no wait.
            try:
                async with asyncio.timeout(remaining):
                    await send(
                        {
                            "type": "http.response.body",
                            "body": _sse(error.model_dump_json()),
                            "more_body": False,
                        }
                    )
            except TimeoutError:
                return
