"""Async transport and wire normalization for OpenAI-compatible upstreams."""

from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from re import compile as compile_pattern
from typing import Protocol

import httpx
from anyio import CancelScope
from pydantic import ConfigDict, TypeAdapter, ValidationError

from gateway.app.contracts import (
    AssistantMessage,
    ChatChunkChoice,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatDelta,
    ChoiceIndex,
    CompletionTokensDetails,
    CompletionUsage,
    Contract,
    ErrorCode,
    FinishReason,
    FunctionCallDelta,
    Nonempty,
    NonnegativeInt,
    PromptTokensDetails,
    ToolCallDelta,
    ToolName,
)


class ProviderError(Exception):
    """A provider failure with a safe client-facing message."""

    def __init__(
        self,
        status_code: int = 502,
        code: ErrorCode = "provider_error",
        message: str = "The upstream provider returned an error.",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class ChatProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def complete(
        self, request: ChatCompletionRequest, *, completion_id: str, created: int
    ) -> ChatCompletionResponse: ...

    def stream(
        self, request: ChatCompletionRequest, *, completion_id: str, created: int
    ) -> AsyncGenerator[ChatCompletionChunk, None]: ...


# Providers can return extra metadata such as service tier and token detail counts
# outside the public contract. Only the applicable fields are carried downstream.
class _UpstreamPromptDetails(PromptTokensDetails):
    model_config = ConfigDict(extra="ignore")


class _UpstreamCompletionDetails(CompletionTokensDetails):
    model_config = ConfigDict(extra="ignore")


class _UpstreamUsage(CompletionUsage):
    model_config = ConfigDict(extra="ignore")

    prompt_tokens_details: _UpstreamPromptDetails | None = None
    completion_tokens_details: _UpstreamCompletionDetails | None = None


class _UpstreamMessage(AssistantMessage):
    model_config = ConfigDict(extra="ignore")


class _UpstreamChoice(ChatCompletionChoice):
    model_config = ConfigDict(extra="ignore")

    message: _UpstreamMessage


class _UpstreamFrame(Contract):
    model_config = ConfigDict(extra="ignore")

    usage: _UpstreamUsage | None = None
    system_fingerprint: str | None = None
    error: object | None = None


class _UpstreamCompletion(_UpstreamFrame):
    choices: list[_UpstreamChoice]


class _UpstreamFunctionDelta(Contract):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    arguments: str | None = None


class _UpstreamToolDelta(Contract):
    model_config = ConfigDict(extra="ignore")

    index: NonnegativeInt
    id: Nonempty | None = None
    type: str | None = None
    function: _UpstreamFunctionDelta | None = None


class _UpstreamDelta(Contract):
    model_config = ConfigDict(extra="ignore")

    role: str | None = None
    content: str | None = None
    refusal: str | None = None
    tool_calls: list[_UpstreamToolDelta] | None = None


class _UpstreamChunkChoice(Contract):
    model_config = ConfigDict(extra="ignore")

    index: ChoiceIndex
    delta: _UpstreamDelta
    finish_reason: FinishReason | None


class _UpstreamChunk(_UpstreamFrame):
    choices: list[_UpstreamChunkChoice]


_LINE_END = compile_pattern(rb"[\r\n]")
_TOOL_NAME = TypeAdapter(ToolName)


async def _sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Read UTF-8 SSE lines without treating Unicode separators as wire newlines."""
    pending = bytearray()
    first_line = True
    previous_cr = False
    async for chunk in response.aiter_bytes():
        cursor = 0
        for match in _LINE_END.finditer(chunk):
            line_end = match.start()
            marker = match.group()
            if previous_cr and line_end == cursor and marker == b"\n":
                cursor = match.end()
                previous_cr = False
                continue

            pending.extend(chunk[cursor:line_end])
            line = pending.decode("utf-8-sig" if first_line else "utf-8")
            pending.clear()
            first_line = False
            previous_cr = marker == b"\r"
            cursor = match.end()
            yield line

        if cursor < len(chunk):
            pending.extend(chunk[cursor:])
            previous_cr = False


async def _sse_data(response: httpx.Response) -> AsyncIterator[str]:
    data: list[str] = []
    async for line in _sse_lines(response):
        field, _, value = line.partition(":")
        if field == "data":
            data.append(value.removeprefix(" "))
        elif not line and data:
            payload = "\n".join(data)
            data.clear()
            yield payload


@dataclass
class _StreamToolCall:
    id: str
    name: str = ""


class _StreamNormalizer:
    def __init__(self, *, completion_id: str, created: int, model: str) -> None:
        self._completion_id = completion_id
        self._created = created
        self._model = model
        self._started = False
        self.finished = False
        self._usage_seen = False
        self._tool_calls: list[_StreamToolCall] = []
        self._tool_ids: set[str] = set()

    def _tool_delta(self, delta: _UpstreamToolDelta) -> ToolCallDelta | None:
        # Indexes are assigned in order of their first appearance. Further
        # fragments can be interleaved without changing their identifiers.
        if delta.index > len(self._tool_calls):
            raise ProviderError()
        first_fragment = delta.index == len(self._tool_calls)
        if first_fragment:
            if (
                delta.id is None
                or delta.type != "function"
                or delta.id in self._tool_ids
            ):
                raise ProviderError()
            self._tool_ids.add(delta.id)
            self._tool_calls.append(_StreamToolCall(delta.id))

        call = self._tool_calls[delta.index]
        if delta.id not in (None, call.id) or delta.type not in (None, "function"):
            raise ProviderError()

        function = None
        if delta.function is not None:
            name, arguments = delta.function.name, delta.function.arguments
            if name is not None:
                if len(call.name) + len(name) > 64:
                    raise ProviderError()
                call.name += name
            if name is not None or arguments is not None:
                function = FunctionCallDelta(name=name, arguments=arguments)

        if not first_fragment and function is None:
            return None
        return ToolCallDelta(
            index=delta.index,
            id=delta.id if first_fragment else None,
            type="function" if first_fragment else None,
            function=function,
        )

    def _chunk(
        self,
        frame: _UpstreamChunk,
        choice: ChatChunkChoice | None = None,
        *,
        usage: CompletionUsage | None = None,
    ) -> ChatCompletionChunk:
        return ChatCompletionChunk(
            id=self._completion_id,
            created=self._created,
            model=self._model,
            object="chat.completion.chunk",
            choices=[] if choice is None else [choice],
            usage=usage,
            system_fingerprint=frame.system_fingerprint or None,
        )

    def _choice_frames(
        self, frame: _UpstreamChunk, choice: _UpstreamChunkChoice
    ) -> Iterator[ChatCompletionChunk]:
        delta = choice.delta
        if self.finished or delta.role not in (None, "assistant"):
            raise ProviderError()

        tool_calls = [
            normalized
            for call in delta.tool_calls or []
            if (normalized := self._tool_delta(call)) is not None
        ]
        reason = choice.finish_reason
        if reason == "tool_calls":
            if not self._tool_calls:
                raise ProviderError()
            for call_state in self._tool_calls:
                _TOOL_NAME.validate_python(call_state.name)

        has_delta = (
            delta.content is not None or delta.refusal is not None or bool(tool_calls)
        )
        starts_stream = not self._started and (
            delta.role is not None or has_delta or reason is not None
        )
        if starts_stream or has_delta:
            self._started = True
            yield self._chunk(
                frame,
                ChatChunkChoice(
                    index=0,
                    delta=ChatDelta(
                        role="assistant" if starts_stream else None,
                        content=delta.content,
                        refusal=delta.refusal,
                        tool_calls=tool_calls or None,
                    ),
                    finish_reason=None,
                ),
            )

        if reason is not None:
            self.finished = True
            yield self._chunk(
                frame, ChatChunkChoice(index=0, delta=ChatDelta(), finish_reason=reason)
            )

    def frames(self, frame: _UpstreamChunk) -> Iterator[ChatCompletionChunk]:
        if frame.error is not None or len(frame.choices) > 1:
            raise ProviderError()

        for choice in frame.choices:
            yield from self._choice_frames(frame, choice)

        if frame.usage is not None:
            if (not self.finished and not frame.choices) or self._usage_seen:
                raise ProviderError()
            if self.finished:
                self._usage_seen = True
                yield self._chunk(frame, usage=frame.usage)


def _payload(request: ChatCompletionRequest, model: str) -> dict[str, object]:
    payload: dict[str, object] = request.model_dump(
        mode="json", exclude_none=True, exclude_unset=True, exclude={"messages"}
    )
    messages = []
    for message in request.messages:
        item = message.model_dump(mode="json", exclude_none=True, exclude_unset=True)
        if isinstance(message, AssistantMessage):
            item["content"] = message.content
        messages.append(item)

    payload.update(model=model, messages=messages, stream=request.stream)
    if (legacy_limit := payload.pop("max_tokens", None)) is not None:
        payload["max_completion_tokens"] = legacy_limit
    if request.stream:
        # The gateway prices provider usage regardless of the client's SSE setting.
        payload["stream_options"] = {"include_usage": True}
    return payload


def _check_status(response: httpx.Response) -> None:
    status = response.status_code
    if response.is_success:
        return
    if status in (400, 404, 422):
        raise ProviderError(
            400, "provider_rejected_request", "The upstream rejected the request."
        )
    if status == 408:
        raise ProviderError(504, "provider_timeout", "The upstream provider timed out.")
    if status == 429 or status >= 500:
        raise ProviderError(
            503, "provider_unavailable", "The upstream provider is unavailable."
        )
    raise ProviderError()


class OpenAIProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        name: str,
        model: str,
        base_url: str,
        api_key: str,
    ) -> None:
        self.name = name
        self.model = model
        self._client = client
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key

    @asynccontextmanager
    async def _send(
        self, request: ChatCompletionRequest, *, accept: str
    ) -> AsyncIterator[httpx.Response]:
        try:
            upstream = self._client.build_request(
                "POST",
                self._endpoint,
                headers={"Authorization": f"Bearer {self._api_key}", "Accept": accept},
                json=_payload(request, self.model),
            )
            response = await self._client.send(upstream, stream=True)
            try:
                _check_status(response)
                yield response
            finally:
                with CancelScope(shield=True):
                    await response.aclose()
        except httpx.TimeoutException:
            raise ProviderError(
                504, "provider_timeout", "The upstream provider timed out."
            ) from None
        except (httpx.HTTPError, httpx.InvalidURL, ValidationError, UnicodeError):
            raise ProviderError() from None

    async def complete(
        self, request: ChatCompletionRequest, *, completion_id: str, created: int
    ) -> ChatCompletionResponse:
        async with self._send(request, accept="application/json") as response:
            payload = _UpstreamCompletion.model_validate_json(await response.aread())
            if payload.error is not None:
                raise ProviderError()
            return ChatCompletionResponse(
                id=completion_id,
                created=created,
                model=self.model,
                object="chat.completion",
                choices=list(payload.choices),
                usage=payload.usage,
                system_fingerprint=payload.system_fingerprint or None,
            )

    async def stream(
        self, request: ChatCompletionRequest, *, completion_id: str, created: int
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        normalizer = _StreamNormalizer(
            completion_id=completion_id, created=created, model=self.model
        )
        async with self._send(request, accept="text/event-stream") as response:
            content_type = (
                response.headers.get("content-type", "").partition(";")[0].strip()
            )
            if content_type.lower() != "text/event-stream":
                raise ProviderError()

            async for data in _sse_data(response):
                if data.strip() == "[DONE]":
                    if normalizer.finished:
                        return
                    raise ProviderError()
                for chunk in normalizer.frames(
                    _UpstreamChunk.model_validate_json(data)
                ):
                    yield chunk

            raise ProviderError()
