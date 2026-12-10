"""Provider health tracked independently by each gateway worker."""

from collections.abc import Callable
from threading import Lock
from typing import Literal

from .contracts import BreakerSettings, BreakerSnapshot, BreakerState

BreakerOutcome = Literal["success", "failure", "neutral"]


class CircuitBreaker:
    """Admit attempts and account for their outcomes with a generation token."""

    def __init__(self, settings: BreakerSettings, clock: Callable[[], float]) -> None:
        self._failure_threshold = settings.failure_threshold
        self._cooldown_ms = settings.cooldown_ms
        self._clock = clock
        self._lock = Lock()
        self._state: BreakerState = "CLOSED"
        self._consecutive_failures = 0
        self._retry_at_ms: float | None = None
        self._generation = 0

    def admit(self) -> int | None:
        """Return the attempt's generation, or None if the provider must be skipped."""
        with self._lock:
            if self._state == "CLOSED":
                return self._generation
            if self._retry_at_ms is None or self._clock() * 1000 < self._retry_at_ms:
                return None
            self._state = "HALF_OPEN"
            self._retry_at_ms = None
            return self._generation

    def record(self, generation: int, outcome: BreakerOutcome) -> None:
        """Apply one admitted attempt's final outcome in completion order."""
        with self._lock:
            if generation != self._generation or self._state == "OPEN":
                return
            if self._state == "HALF_OPEN":
                if outcome == "success":
                    self._state = "CLOSED"
                    self._consecutive_failures = 0
                    self._generation += 1
                else:
                    self._open()
            elif outcome == "success":
                self._consecutive_failures = 0
            elif outcome == "failure":
                self._consecutive_failures += 1
                if self._consecutive_failures == self._failure_threshold:
                    self._open()

    def _open(self) -> None:
        self._state = "OPEN"
        self._retry_at_ms = self._clock() * 1000 + self._cooldown_ms
        self._generation += 1

    def snapshot(self) -> BreakerSnapshot:
        with self._lock:
            return BreakerSnapshot(
                state=self._state,
                consecutive_failures=self._consecutive_failures,
                retry_at_ms=self._retry_at_ms,
                generation=self._generation,
            )
