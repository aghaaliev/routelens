"""Measure RouteLens router, semantic lookup and SSE forwarding on a local machine."""

import argparse
import asyncio
import json
import math
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from itertools import cycle, islice
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns
from uuid import uuid4

import httpx
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
from onnx import TensorProto, helper
from pydantic import HttpUrl, SecretStr
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from starlette.types import Message, Receive, Scope, Send

from gateway.app import create_app
from gateway.app.cache import CompletionCache, _redis_key
from gateway.app.contracts import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    TextMessage,
)
from gateway.app.deadlines import Deadline
from gateway.app.embedding import OnnxEmbedder
from gateway.app.router import DEFAULT_ROUTER_ARTIFACT, ComplexityRouter
from gateway.app.settings import Settings
from gateway.app.telemetry import RequestTelemetry
from gateway.tests.benchmark_upstream import (
    CONTENT_CHUNKS,
    DONE,
    MODEL,
    UPSTREAM,
    UpstreamTimestamps,
    mock_stream,
)

SEED = "describe Alice in 10 words"
HIT = "please describe Alice in 10 words"
MISS = "describe Alice in 11 words"
STREAM_PROMPT = "Summarize the benchmark workload."
CHAT_PATH = "/v1/chat/completions"
ML_ROUTER = Path(__file__).resolve().parents[1] / "ml_router"


def _write_embedding_fixture(path: Path) -> None:
    graph = helper.make_graph(
        [
            helper.make_node(
                "CategoryMapper",
                ["text"],
                ["vector_index"],
                domain="ai.onnx.ml",
                cats_strings=[SEED, HIT, MISS],
                cats_int64s=[0, 0, 0],
                default_int64=1,
            ),
            helper.make_node("Gather", ["vectors", "vector_index"], ["embedding"]),
        ],
        "benchmark-embedding-corpus",
        [helper.make_tensor_value_info("text", TensorProto.STRING, [1])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 2])],
        initializer=[
            helper.make_tensor("vectors", TensorProto.FLOAT, [2, 2], [1, 0, 0, 1])
        ],
    )
    model = helper.make_model(
        graph,
        ir_version=8,
        model_version=1,
        opset_imports=[
            helper.make_opsetid("", 13),
            helper.make_opsetid("ai.onnx.ml", 2),
        ],
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _request(text: str, *, stream: bool = False) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="routelens-auto",
        messages=[TextMessage(role="user", content=text)],
        stream=stream,
        temperature=0.0,
    )


def _deadline() -> Deadline:
    return Deadline(monotonic() + 2, monotonic)


def _elapsed_ms(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000


@dataclass(frozen=True, slots=True)
class RunPlan:
    samples: int
    warmup: int
    redis_url: str
    qdrant_url: str
    report: Path | None

    @property
    def iterations(self) -> int:
        return self.samples + self.warmup


@dataclass(frozen=True, slots=True)
class RouterEvaluation:
    requests: tuple[ChatCompletionRequest, ...]
    accuracy: float
    macro_f1: float
    artifact_sha256: str


def _read_router_evaluation() -> RouterEvaluation:
    metrics = json.loads((ML_ROUTER / "eval_metrics.json").read_text(encoding="utf-8"))
    dataset = (ML_ROUTER / "dataset.jsonl").read_bytes()
    if sha256(dataset).hexdigest() != metrics["dataset_sha256"]:
        raise RuntimeError("benchmark dataset does not match the router evaluation")
    rows = map(json.loads, dataset.splitlines())
    requests = tuple(_request(row["prompt"]) for row in rows if row["split"] == "test")
    if not requests:
        raise RuntimeError("benchmark dataset has no held-out router prompts")
    return RouterEvaluation(
        requests, metrics["accuracy"], metrics["macro_f1"], metrics["artifact_sha256"]
    )


async def _measure_router(
    path: Path, plan: RunPlan, evaluation: RouterEvaluation
) -> list[float]:
    router = await ComplexityRouter.load(path)
    samples: list[float] = []
    try:
        if router.artifact_digest != evaluation.artifact_sha256:
            raise RuntimeError(
                "benchmark router artifact does not match the evaluation"
            )
        for request in islice(cycle(evaluation.requests), plan.iterations):
            start = perf_counter_ns()
            decision = await router.route(request)
            samples.append(_elapsed_ms(start, perf_counter_ns()))
            if decision.reason != "onnx_score":
                raise RuntimeError(
                    f"benchmark router returned a degraded decision: {decision}"
                )
    finally:
        router.close()
    return samples[plan.warmup :]


async def _measure_cache(
    path: Path, plan: RunPlan
) -> tuple[list[float], list[float], str, str]:
    embedder = await OnnxEmbedder.load(path)
    redis = Redis.from_url(plan.redis_url, socket_connect_timeout=2, socket_timeout=2)
    qdrant = AsyncQdrantClient(
        url=plan.qdrant_url, check_compatibility=False, timeout=2
    )
    namespace = f"routelens_benchmark_{uuid4().hex}"
    cache = CompletionCache(
        redis,
        qdrant,
        embedder,
        collection=namespace,
        threshold=0.95,
        ttl_seconds=3600,
        timeout_ms=75,
        policy_revision=namespace,
    )
    hits: list[float] = []
    misses: list[float] = []
    entry_key = None
    try:
        redis_version = str((await redis.info("server"))["redis_version"])
        qdrant_version = (await qdrant.info()).version
        _, context = await cache.lookup(_request(SEED), namespace, _deadline())
        if context is None or context.vector is None:
            raise RuntimeError("benchmark cache could not embed its seed request")
        entry_key = _redis_key(context.entry_id)
        completion = ChatCompletionResponse(
            id="chatcmpl-benchmark-seed",
            created=1,
            model=MODEL,
            object="chat.completion",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=AssistantMessage(
                        role="assistant", content="Seeded local payload"
                    ),
                    finish_reason="stop",
                )
            ],
        )
        await cache.store(context, completion, _deadline())
        scenarios = ((_request(HIT), True, hits), (_request(MISS), False, misses))
        for _ in range(plan.iterations):
            for request, expected_hit, samples in scenarios:
                deadline = _deadline()
                start = perf_counter_ns()
                result, _ = await cache.lookup(request, namespace, deadline)
                samples.append(_elapsed_ms(start, perf_counter_ns()))
                if (
                    result is None
                    or result.hit != expected_hit
                    or result.guard_passed != expected_hit
                    or result.similarity is None
                    or not math.isclose(result.similarity, 1.0, abs_tol=1e-6)
                ):
                    raise RuntimeError(f"unexpected semantic lookup result: {result}")
    finally:
        try:
            if entry_key is not None:
                await redis.delete(entry_key)
                if await qdrant.collection_exists(namespace):
                    await qdrant.delete_collection(namespace)
        finally:
            await cache.close()
            await redis.aclose()
            embedder.close()
    return hits[plan.warmup :], misses[plan.warmup :], redis_version, qdrant_version


class _MemoryTelemetry:
    def __init__(self) -> None:
        self.records: list[RequestTelemetry] = []

    async def persist(self, record: RequestTelemetry) -> None:
        self.records.append(record)


async def _measure_stream(
    path: Path, plan: RunPlan
) -> tuple[list[float], list[float], list[float]]:
    key = token_urlsafe(24)
    # Build isolated settings so a developer's provider credentials are never loaded.
    config = Settings.model_construct(
        gateway_api_key=SecretStr(key),
        primary_base_url=HttpUrl(UPSTREAM),
        primary_api_key=SecretStr(token_urlsafe(24)),
        primary_tier_3_model=MODEL,
        router_model_path=path,
    )
    store = _MemoryTelemetry()
    app = create_app(config, telemetry_store=store)
    events: list[tuple[bytes, int]] = []
    timestamps = UpstreamTimestamps()

    async def observe(scope: Scope, receive: Receive, send: Send) -> None:
        async def observed_send(message: Message) -> None:
            if message["type"] == "http.response.body":
                events.append((message["body"], perf_counter_ns()))
            await send(message)

        await app(scope, receive, observed_send)

    first_content: list[float] = []
    forwarding: list[float] = []
    request_done: list[float] = []
    payload = _request(STREAM_PROMPT, stream=True).model_dump_json(exclude_none=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=observe), base_url="http://gateway.test"
        ) as client,
    ):
        with mock_stream(timestamps) as upstream:
            for _ in range(plan.iterations):
                events.clear()
                timestamps.first_frame_ns = timestamps.first_content_ns = None
                start = perf_counter_ns()
                response = await client.post(
                    CHAT_PATH, content=payload, headers=headers
                )
                response.raise_for_status()
                if (
                    not response.headers["content-type"].startswith("text/event-stream")
                    or len(events) != CONTENT_CHUNKS + 3
                    or b'"content":" benchmark"' not in events[1][0]
                    or events[-1][0] != DONE
                    or timestamps.first_frame_ns is None
                    or timestamps.first_content_ns is None
                ):
                    raise RuntimeError(
                        "benchmark gateway did not forward a complete SSE stream"
                    )
                first_content.append(
                    _elapsed_ms(timestamps.first_content_ns, events[1][1])
                )
                forwarding.append(_elapsed_ms(timestamps.first_frame_ns, events[-1][1]))
                request_done.append(_elapsed_ms(start, events[-1][1]))
            if upstream.call_count != plan.iterations:
                raise RuntimeError(
                    "expected one upstream request per measured exchange"
                )
    if len(store.records) != plan.iterations or any(
        record.outcome != "success" or record.router_reason != "onnx_score"
        for record in store.records
    ):
        raise RuntimeError(
            "benchmark stream telemetry recorded an incomplete request or degraded router"
        )
    return (
        first_content[plan.warmup :],
        forwarding[plan.warmup :],
        request_done[plan.warmup :],
    )


def _percentiles(samples: Sequence[float]) -> str:
    ordered = sorted(samples)
    return " | ".join(
        f"{ordered[math.ceil(len(ordered) * rank / 100) - 1]:.3f}"
        for rank in (50, 95, 99)
    )


def _cpu() -> str:
    try:
        with Path("/proc/cpuinfo").open() as cpuinfo:
            for line in cpuinfo:
                label, _, value = line.partition(":")
                if label.strip() == "model name":
                    return value.strip()
    except OSError:
        return platform.processor() or platform.machine()
    return platform.processor() or platform.machine()


async def _run(plan: RunPlan) -> str:
    evaluation = _read_router_evaluation()
    router_path = DEFAULT_ROUTER_ARTIFACT
    with TemporaryDirectory(prefix="routelens-overhead-") as temporary:
        embedding_path = Path(temporary) / "embedding.onnx"
        _write_embedding_fixture(embedding_path)
        router = await _measure_router(router_path, plan, evaluation)
        hit, miss, redis_version, qdrant_version = await _measure_cache(
            embedding_path, plan
        )
        first, forwarding, request_done = await _measure_stream(router_path, plan)

    metrics = {
        "Semantic cache hit": hit,
        "Semantic cache miss (guard rejection)": miss,
        "SSE first-content forwarding": first,
        "SSE full forwarding": forwarding,
        "Local SSE request to `[DONE]`": request_done,
    }
    rows = "\n".join(
        f"| {label} | {_percentiles(samples)} |" for label, samples in metrics.items()
    )
    measured = datetime.now(UTC).isoformat(timespec="seconds")
    return f"""# RouteLens local overhead benchmark

Measured on {measured} using {platform.system()} {platform.release()} ({platform.machine()}),
{_cpu()}, Python {platform.python_version()}, ONNX Runtime {version("onnxruntime")},
Redis {redis_version}, and Qdrant {qdrant_version}.

## Results

Each latency row uses {plan.samples:,} samples after {plan.warmup:,} warm-up iterations.
The benchmark runs one request at a time, measures wall time with
`perf_counter_ns`, and uses nearest-rank percentiles. Model loading, cache seeding,
and setup are outside the measured intervals.

| Router | Test prompts | Accuracy | Macro-F1 | CPU p50 (ms) | CPU p95 (ms) | CPU p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained ONNX complexity classifier | {len(evaluation.requests)} | {evaluation.accuracy:.6f} | {evaluation.macro_f1:.6f} | {_percentiles(router)} |

The held-out evaluation and latency measurements use the checked-in router artifact with
SHA-256 `{evaluation.artifact_sha256}`. [Per-tier metrics and confusion matrix](../ml_router/eval_metrics.json)

| Operation | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: |
{rows}

## Reproduce

Set up the Compose `.env` as described in the [quickstart](../README.md#quickstart), then run from the repository root.

```bash
docker compose up -d --wait redis qdrant
uv run --locked benchmarks/run_overhead_bench.py --samples {plan.samples} --warmup {plan.warmup} --report docs/BENCHMARK_REPORT.md
```

Use `--redis-url` and `--qdrant-url` for nondefault local ports. The benchmark writes one
temporary cache entry and creates a uniquely named Qdrant collection, then removes both.
The script needs no provider API keys or PostgreSQL connection.

## Measurement boundaries

- **ONNX router inference** times `ComplexityRouter.route` with the CPU execution provider.
  The benchmark cycles through the held-out prompts in dataset order. The measurement includes
  worker dispatch, feature extraction, native inference, and the routing decision.
- **Semantic cache hit and miss** time `CompletionCache.lookup` against live Redis and Qdrant.
  Both requests differ from the indexed prompt and use ONNX embeddings and cosine search.
  The paraphrase passes the guard and reads the Redis payload. Changing `10 words` to `11 words`
  triggers a miss on the same candidate. The benchmark checks the observed similarity and guard
  outcome on every lookup. Cache writes and subsequent provider work are outside these rows.
- **SSE first-content forwarding** measures the interval between the mock transport yielding the
  first content frame and the gateway emitting its corresponding ASGI body message. **SSE full
  forwarding** starts at the upstream role frame and ends at downstream `[DONE]`. Both intervals
  include real parsing, normalization, and SSE serialization. The stream contains an assistant-role
  frame, {CONTENT_CHUNKS} content frames, a `stop` frame, and `[DONE]`.
- **Local SSE request to `[DONE]`** starts at the in-process HTTPX request and ends at the same
  ASGI boundary. It also covers gateway authentication, validation, real ONNX routing, breaker
  admission, provider request setup, and the latency of the RESPX fixture itself.

The cache benchmark uses a small synthetic ONNX embedding fixture. The upstream SSE body is fixed
and has no artificial delay. The gateway and clients run in-process for the streaming measurements,
with telemetry drained to an in-memory store and shadow evaluation disabled. These timings exclude
provider inference and network latency, downstream socket and client backpressure, and persistent
telemetry. Model size, index size, and concurrent workloads can change the distributions.

## Pareto dashboard demo

The seeded dashboard shows four models. The three serving tiers are Pareto-optimal and
`legacy-general-v1` is Dominated, with higher cost, higher p95 latency, and lower mean judge
quality than `tier-2-balanced`. [Dashboard screenshot](assets/dashboard-preview.png)
"""


def _arguments() -> RunPlan:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--redis-url", default="redis://127.0.0.1:6379/0")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--report", type=Path, help="also write Markdown to this path")
    arguments = parser.parse_args()
    if arguments.samples < 1 or arguments.warmup < 0:
        parser.error("--samples must be positive and --warmup must be nonnegative")
    return RunPlan(**vars(arguments))


def main() -> None:
    plan = _arguments()
    ort.disable_telemetry_events()
    report = asyncio.run(_run(plan))
    if plan.report is not None:
        plan.report.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
