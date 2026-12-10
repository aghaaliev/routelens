"""Collect eligible output and submit shadow jobs independently of HTTP responses."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from decimal import Decimal
from random import random
from typing import Annotated, Protocol

from pydantic import ConfigDict, Field, field_validator
from redis.typing import EncodableT, FieldT

from .contracts import (
    ChatChunkChoice,
    ChatCompletionRequest,
    CompletionUsage,
    Contract,
    Nonempty,
)
from .deadlines import Deadline
from .pricing import PricingTable

logger = logging.getLogger(__name__)

SHADOW_JOB_FIELD = "job"
_MAX_ANSWER_BYTES = 64 * 1024


def _bounded_utf8(text: str, limit: int) -> bytes | None:
    if len(text) > limit:
        return None
    try:
        encoded = text.encode("utf-8")
    except UnicodeError:
        return None
    return encoded if len(encoded) <= limit else None


class ShadowJob(Contract):
    model_config = ConfigDict(frozen=True)

    request_id: Nonempty
    request_json: Nonempty
    primary_provider: Nonempty
    primary_model: Nonempty
    primary_answer: str
    primary_cost_usd: Annotated[Decimal, Field(ge=0)] | None

    @field_validator("primary_answer")
    @classmethod
    def validate_primary_answer(cls, answer: str) -> str:
        if _bounded_utf8(answer, _MAX_ANSWER_BYTES) is None:
            raise ValueError("primary answer must fit within 64 KiB of UTF-8")
        return answer


class ShadowTextCapture:
    """Collect at most 64 KiB of eligible assistant text from streamed deltas."""

    def __init__(self) -> None:
        self._data: bytearray | None = bytearray()
        self._has_text = False
        self._stopped = False

    def observe(self, choice: ChatChunkChoice) -> None:
        if self._data is None:
            return
        self._stopped = choice.finish_reason == "stop"
        delta = choice.delta
        if delta.refusal is not None or delta.tool_calls is not None:
            self._data = None
        elif delta.content is not None:
            fragment = _bounded_utf8(delta.content, _MAX_ANSWER_BYTES - len(self._data))
            if fragment is None:
                self._data = None
            else:
                self._data.extend(fragment)
                self._has_text = True

    def answer(self) -> str | None:
        if self._stopped and self._has_text and self._data is not None:
            return self._data.decode("utf-8")
        return None


class RedisStreamWriter(Protocol):
    def xadd(
        self, name: str, fields: dict[FieldT, EncodableT], /
    ) -> Awaitable[object]: ...


class ShadowEnqueuer:
    def __init__(
        self,
        redis: RedisStreamWriter,
        *,
        stream: str,
        shadow_provider: str,
        shadow_model: str,
        sample_rate: float,
        timeout_ms: int,
        clock: Callable[[], float],
        pricing: PricingTable | None = None,
    ) -> None:
        self._redis = redis
        self._stream = stream
        self._shadow_pair = (shadow_provider, shadow_model)
        self._sample_rate = sample_rate
        self._timeout_seconds = timeout_ms / 1000
        self._clock = clock
        self._pricing = pricing
        self._tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    def samples(self, provider: str, model: str) -> bool:
        return (
            not self._closed
            and self._sample_rate > 0
            and (provider, model) != self._shadow_pair
            and (self._sample_rate == 1 or random() < self._sample_rate)
        )

    def submit(
        self,
        request_id: str,
        request: ChatCompletionRequest,
        *,
        primary_provider: str,
        primary_model: str,
        primary_answer: str,
        usage: CompletionUsage | None,
    ) -> None:
        if self._closed or len(primary_answer) > _MAX_ANSWER_BYTES:
            return
        deadline = Deadline(self._clock() + self._timeout_seconds, self._clock)
        task = asyncio.create_task(
            self._enqueue(
                deadline,
                request_id,
                request,
                primary_provider=primary_provider,
                primary_model=primary_model,
                primary_answer=primary_answer,
                usage=usage,
            ),
            name="shadow-enqueue",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def close(self) -> None:
        self._closed = True
        await self.drain()

    async def _enqueue(
        self,
        deadline: Deadline,
        request_id: str,
        request: ChatCompletionRequest,
        *,
        primary_provider: str,
        primary_model: str,
        primary_answer: str,
        usage: CompletionUsage | None,
    ) -> None:
        try:
            async with deadline.enforce():
                if _bounded_utf8(primary_answer, _MAX_ANSWER_BYTES) is None:
                    return
                primary_cost = None
                if self._pricing is not None and usage is not None:
                    primary_cost = self._pricing.unrounded_cost(
                        primary_provider,
                        primary_model,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                    )
                job = ShadowJob(
                    request_id=request_id,
                    request_json=request.model_dump_json(exclude_unset=True),
                    primary_provider=primary_provider,
                    primary_model=primary_model,
                    primary_answer=primary_answer,
                    primary_cost_usd=primary_cost,
                )
                payload = job.model_dump_json()
                deadline.check()
                await self._redis.xadd(self._stream, {SHADOW_JOB_FIELD: payload})
        except TimeoutError:
            logger.warning("Shadow enqueue expired for request %s", request_id)
        except Exception as exc:
            logger.warning(
                "Shadow enqueue failed for request %s (%s)",
                request_id,
                type(exc).__name__,
            )
