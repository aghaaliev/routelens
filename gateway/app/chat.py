"""Chat completion admission, HTTP responses and request-level observation."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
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

from .contracts import (
    APIError,
    APIErrorEnvelope,
    ChatCompletionChunk,
    ChatCompletionRequest,
    CompletionUsage,
    ErrorCode,
)
from .pricing import PricingTable
from .provider import ChatProvider, ProviderError
from .settings import Settings, TenantAuthenticator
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


@dataclass(slots=True)
class _Exchange:
    request_id: str
    created: int
    started: float
    tenant_id: str | None = None
    provider: ChatProvider | None = None
    usage: CompletionUsage | None = None
    ttft_ms: float | None = None
    outcome: Literal["success", "error", "client_disconnected"] = "error"
    response_finished: bool = False

    @property
    def completion_id(self) -> str:
        return f"chatcmpl-{self.request_id}"

    @property
    def headers(self) -> dict[str, str]:
        return {"X-Request-ID": self.request_id}

    def elapsed_ms(self, now: float) -> float:
        return (now - self.started) * 1000

    def observe(self, chunk: ChatCompletionChunk, now: float) -> None:
        if self.ttft_ms is None and _has_token(chunk):
            self.ttft_ms = self.elapsed_ms(now)
        if chunk.usage is not None:
            self.usage = chunk.usage

    def record(self, now: float, pricing: PricingTable | None) -> RequestTelemetry:
        provider = self.provider.name if self.provider is not None else None
        model = self.provider.model if self.provider is not None else None
        prompt = self.usage.prompt_tokens if self.usage is not None else None
        completion = self.usage.completion_tokens if self.usage is not None else None
        cost = None
        if provider is None:
            prompt, completion, cost = 0, 0, Decimal(0)
        elif pricing is not None and model is not None:
            cost = pricing.estimate_cost(provider, model, prompt, completion)
        return RequestTelemetry(
            request_id=self.request_id,
            tenant_id=self.tenant_id,
            completed_at=datetime.now(UTC),
            outcome=self.outcome,
            cache_hit=False,
            router_score=None,
            selected_tier=None,
            provider=provider,
            model=model,
            ttft_ms=self.ttft_ms,
            total_latency_ms=self.elapsed_ms(now),
            prompt_tokens=prompt,
            completion_tokens=completion,
            estimated_cost_usd=cost,
            fallback_triggered=False,
            pricing_revision=pricing.revision if pricing is not None else None,
        )


@dataclass(frozen=True, slots=True)
class ChatService:
    settings: Settings
    authenticator: TenantAuthenticator
    provider: ChatProvider | None
    telemetry: TelemetryHandoff
    pricing: PricingTable | None
    clock: Callable[[], float]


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
                exchange.response_finished = True

        try:
            async with anyio.create_task_group() as tasks:
                try:
                    await self._serve(exchange, tasks, client_send)
                except ClientDisconnect:
                    exchange.outcome = "client_disconnected"
                except asyncio.CancelledError:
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
                if not exchange.response_finished:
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

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - self._service.clock()
        if remaining <= 0:
            raise TimeoutError
        return remaining

    async def _serve(self, exchange: _Exchange, tasks: TaskGroup, send: Send) -> None:
        settings = self._service.settings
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
            body_deadline = (
                exchange.started
                + max(settings.request_timeout_ms, settings.first_chunk_timeout_ms)
                / 1000
            )
            async with asyncio.timeout(self._remaining(body_deadline)):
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

            provider = self._service.provider
            if provider is None:
                error = _api_error(
                    503, "provider_unavailable", "The upstream provider is unavailable."
                )
                await self._error(503, error, exchange, send)
                return
            if payload.stream:
                await self._stream(payload, provider, exchange, send)
            else:
                await self._complete(payload, provider, exchange, send)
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
        except TimeoutError:
            error = _api_error(
                504, "provider_timeout", "The chat completion timed out."
            )
            await self._error(504, error, exchange, send)

    async def _complete(
        self,
        payload: ChatCompletionRequest,
        provider: ChatProvider,
        exchange: _Exchange,
        send: Send,
    ) -> None:
        settings = self._service.settings
        deadline = min(
            exchange.started + settings.request_timeout_ms / 1000,
            self._service.clock() + settings.provider_response_timeout_ms / 1000,
        )
        async with asyncio.timeout(self._remaining(deadline)):
            exchange.provider = provider
            completion = await provider.complete(
                payload, completion_id=exchange.completion_id, created=exchange.created
            )
            exchange.usage = completion.usage
            body = completion.model_dump(mode="json", exclude_none=True)
            body["choices"][0]["message"]["content"] = completion.choices[
                0
            ].message.content
            response = JSONResponse(body, headers=exchange.headers)
            self._remaining(deadline)
        await self._json(response, send)
        exchange.outcome = "success"

    async def _stream(
        self,
        payload: ChatCompletionRequest,
        provider: ChatProvider,
        exchange: _Exchange,
        send: Send,
    ) -> None:
        settings = self._service.settings
        stream_deadline = exchange.started + settings.stream_timeout_ms / 1000
        frames = self._stream_frames(payload, provider, exchange, stream_deadline)
        committed = False

        async def forward(frame: bytes) -> None:
            await send({"type": "http.response.body", "body": frame, "more_body": True})

        try:
            try:
                first = await anext(frames)
                async with asyncio.timeout(self._remaining(stream_deadline)):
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
                    await forward(first)
                    async for frame in frames:
                        await forward(frame)
                    self._remaining(stream_deadline)
                    await send(
                        {
                            "type": "http.response.body",
                            "body": _sse("[DONE]"),
                            "more_body": False,
                        }
                    )
            finally:
                with anyio.CancelScope(shield=True):
                    await frames.aclose()
            exchange.outcome = "success"
        except (ProviderError, TimeoutError) as exc:
            if not committed:
                raise
            if isinstance(exc, ProviderError):
                error = _api_error(502, exc.code, str(exc))
            else:
                error = _api_error(
                    504, "provider_timeout", "The chat completion timed out."
                )
            await send(
                {
                    "type": "http.response.body",
                    "body": _sse(error.model_dump_json()),
                    "more_body": False,
                }
            )

    async def _stream_frames(
        self,
        payload: ChatCompletionRequest,
        provider: ChatProvider,
        exchange: _Exchange,
        stream_deadline: float,
    ) -> AsyncGenerator[bytes, None]:
        settings = self._service.settings
        first_deadline = min(
            stream_deadline,
            exchange.started + settings.first_chunk_timeout_ms / 1000,
            self._service.clock() + settings.provider_first_chunk_timeout_ms / 1000,
        )
        include_usage = (
            payload.stream_options is not None and payload.stream_options.include_usage
        )
        stream = provider.stream(
            payload, completion_id=exchange.completion_id, created=exchange.created
        )
        try:
            async with asyncio.timeout(self._remaining(first_deadline)):
                exchange.provider = provider
                first = await anext(stream, None)
                self._remaining(first_deadline)
            if first is None or not first.choices:
                raise ProviderError()
            exchange.observe(first, self._service.clock())
            yield _sse(_chunk_payload(first, include_usage))

            while True:
                idle_deadline = min(
                    stream_deadline,
                    self._service.clock()
                    + settings.provider_stream_idle_timeout_ms / 1000,
                )
                async with asyncio.timeout(self._remaining(idle_deadline)):
                    chunk = await anext(stream, None)
                    self._remaining(idle_deadline)
                if chunk is None:
                    return
                exchange.observe(chunk, self._service.clock())
                if chunk.choices or include_usage:
                    yield _sse(_chunk_payload(chunk, include_usage))
        finally:
            with anyio.CancelScope(shield=True):
                await stream.aclose()
