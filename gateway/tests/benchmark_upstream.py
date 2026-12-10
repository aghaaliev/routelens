"""RESPX upstream fixture for the local streaming benchmark."""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter_ns

import httpx
import respx

UPSTREAM = "https://benchmark-provider.test/v1"
MODEL = "benchmark-model"
DONE = b"data: [DONE]\n\n"
CONTENT_CHUNKS = 8


def _choice(delta: dict[str, str], finish_reason: str | None = None) -> bytes:
    event = {
        "id": "chatcmpl-benchmark",
        "object": "chat.completion.chunk",
        "created": 1_730_000_000,
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(event)}\n\n".encode()


_FRAMES = (
    _choice({"role": "assistant"}),
    *(_choice({"content": " benchmark"}) for _ in range(CONTENT_CHUNKS)),
    _choice({}, "stop"),
    DONE,
)


@dataclass(slots=True)
class UpstreamTimestamps:
    first_frame_ns: int | None = None
    first_content_ns: int | None = None


class _BenchmarkStream(httpx.AsyncByteStream):
    def __init__(self, timestamps: UpstreamTimestamps) -> None:
        self._timestamps = timestamps

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, frame in enumerate(_FRAMES):
            if index == 0:
                self._timestamps.first_frame_ns = perf_counter_ns()
            elif index == 1:
                self._timestamps.first_content_ns = perf_counter_ns()
            yield frame


@contextmanager
def mock_stream(timestamps: UpstreamTimestamps) -> Iterator[respx.Route]:
    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload["model"] != MODEL or payload["stream"] is not True:
            raise RuntimeError("benchmark sent an unexpected upstream request")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_BenchmarkStream(timestamps),
        )

    with respx.mock(assert_all_mocked=True) as mock:
        yield mock.post(f"{UPSTREAM}/chat/completions").mock(side_effect=respond)
