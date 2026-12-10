"""Monotonic deadlines with provider and gateway timeout attribution."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass


class DeadlineExceeded(TimeoutError):
    def __init__(self, *, qualifying: bool) -> None:
        super().__init__("The chat completion timed out.")
        self.qualifying = qualifying


@dataclass(frozen=True, slots=True)
class Deadline:
    when: float
    clock: Callable[[], float]
    qualifying: bool = False

    def cap_for_provider(self, when: float) -> "Deadline":
        if when <= self.when:
            return Deadline(when, self.clock, qualifying=True)
        return self

    def remaining(self) -> float:
        remaining = self.when - self.clock()
        if remaining <= 0:
            raise DeadlineExceeded(qualifying=self.qualifying)
        return remaining

    def check(self) -> None:
        self.remaining()

    @asynccontextmanager
    async def enforce(self) -> AsyncIterator[asyncio.Timeout]:
        timer = asyncio.timeout(self.remaining())
        try:
            async with timer:
                yield timer
                if timer.when() is not None:
                    self.check()
        except TimeoutError as exc:
            if timer.expired():
                raise DeadlineExceeded(qualifying=self.qualifying) from exc
            raise
