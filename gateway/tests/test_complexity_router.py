import asyncio
import json
from math import nextafter
from pathlib import Path
from threading import Event

import httpx
import onnx
import onnxruntime as ort
import pytest
import respx
from conftest import MemoryTelemetryStore
from onnx import TensorProto, helper
from pydantic import HttpUrl, SecretStr

from gateway.app import create_app
from gateway.app.contracts import ChatCompletionRequest, TextMessage, Tier
from gateway.app.router import DEFAULT_ROUTER_ARTIFACT, ComplexityRouter, _OnnxScorer
from gateway.app.settings import Settings

CORPUS: tuple[tuple[str, float, Tier], ...] = (
    ("", 0.0, "tier_1"),
    ("a", nextafter(0.33, 0), "tier_1"),
    ("an", 0.33, "tier_2"),
    ("ask", nextafter(0.33, 1), "tier_2"),
    ("help", nextafter(0.67, 0), "tier_2"),
    ("hello", 0.67, "tier_3"),
    ("detail", nextafter(0.67, 1), "tier_3"),
    ("explain", 1.0, "tier_3"),
)


class FakeClock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def request_for(user_text: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="routelens-auto", messages=[TextMessage(role="user", content=user_text)]
    )


@pytest.mark.asyncio
async def test_bundled_default_router_uses_text_and_embedded_vocabulary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ROUTELENS_ROUTER_MODEL_PATH", raising=False)
    path = Settings(_env_file=None).router_model_path
    assert path == DEFAULT_ROUTER_ARTIFACT
    standalone = tmp_path / "router.onnx"
    standalone.write_bytes(path.read_bytes())
    router = await ComplexityRouter.load(standalone, timeout_ms=1000)
    try:
        for prompt, tier in (
            ("Hello there!", "tier_1"),
            (
                "Derive the time and space complexity of a dynamic program for "
                "scheduling jobs with deadlines and dependencies, prove the recurrence, "
                "and show why a greedy choice fails.",
                "tier_3",
            ),
        ):
            decision = await router.route(request_for(prompt))
            assert decision.reason == "onnx_score"
            assert decision.selected_tier == tier
    finally:
        router.close()


@pytest.fixture
def router_artifact(tmp_path: Path) -> Path:
    # Gather the last user turn's character count, then use it to select a score.
    scores = [score for _, score, _ in CORPUS] + [float("nan"), 1.1]
    graph = helper.make_graph(
        [
            helper.make_node(
                "Gather", ["features", "last_user_index"], ["chars"], axis=1
            ),
            helper.make_node("Cast", ["chars"], ["index"], to=TensorProto.INT64),
            helper.make_node("Gather", ["scores", "index"], ["complexity_score"]),
        ],
        "complexity-boundary-corpus",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("complexity_score", TensorProto.DOUBLE, [1])],
        initializer=[
            helper.make_tensor("last_user_index", TensorProto.INT64, [], [3]),
            helper.make_tensor("scores", TensorProto.DOUBLE, [len(scores)], scores),
        ],
    )
    model = helper.make_model(
        graph,
        ir_version=8,
        model_version=7,
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx.checker.check_model(model)
    path = tmp_path / "complexity-v7.onnx"
    onnx.save(model, path)
    return path


@pytest.mark.asyncio
async def test_real_onnx_scores_and_adjacent_tier_boundaries(
    router_artifact: Path,
) -> None:
    router = await ComplexityRouter.load(router_artifact, timeout_ms=1000)
    try:
        assert router.model_version == 7
        for user_text, score, tier in CORPUS:
            decision = await router.route(request_for(user_text))
            assert decision.complexity_score == score
            assert decision.selected_tier == tier
            assert decision.reason == "onnx_score"
            assert 0 <= decision.router_latency_ms < 1000
    finally:
        router.close()


@pytest.mark.asyncio
async def test_unconfigured_missing_corrupt_or_unversioned_model_degrades(
    tmp_path: Path, router_artifact: Path
) -> None:
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"This is not an ONNX model.")
    unversioned = tmp_path / "unversioned.onnx"
    model = onnx.load(router_artifact)
    model.model_version = 0
    onnx.save(model, unversioned)
    for path in (None, tmp_path / "missing.onnx", corrupt, unversioned):
        router = await ComplexityRouter.load(path)
        try:
            assert router.model_version is None
            decision = await router.route(request_for("an"))
            assert decision.complexity_score == 1.0
            assert decision.selected_tier == "tier_3"
            assert decision.reason == "router_unavailable"
        finally:
            router.close()


@pytest.mark.asyncio
async def test_invalid_onnx_scores_and_inference_errors_degrade(
    router_artifact: Path,
) -> None:
    router = await ComplexityRouter.load(router_artifact, timeout_ms=1000)
    try:
        # Indices eight and nine select invalid scores. Index ten is out of bounds.
        for user_text in ("a" * 8, "a" * 9, "a" * 10):
            decision = await router.route(request_for(user_text))
            assert decision.complexity_score == 1.0
            assert decision.selected_tier == "tier_3"
            assert decision.reason == "router_unavailable"
    finally:
        router.close()


@pytest.mark.asyncio
async def test_router_times_out_at_20_ms_and_retains_bounded_capacity(
    router_artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "time", clock)
    entered = Event()
    release = Event()
    score = _OnnxScorer.__call__

    def gated_score(
        scorer: _OnnxScorer, request: ChatCompletionRequest, options: ort.RunOptions
    ) -> float | None:
        entered.set()
        if not release.wait(timeout=5):
            raise RuntimeError("the router test did not release the worker")
        return score(scorer, request, options)

    monkeypatch.setattr(_OnnxScorer, "__call__", gated_score)
    router = await ComplexityRouter.load(router_artifact, clock=clock)
    request = request_for("an")
    attempts = [asyncio.create_task(router.route(request)) for _ in range(4)]
    all_decided = Event()
    decisions = asyncio.gather(*attempts)
    decisions.add_done_callback(lambda _: all_decided.set())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        overflow = await router.route(request)
        assert overflow.reason == "router_unavailable"
        assert overflow.selected_tier == "tier_3"
        assert overflow.complexity_score == 1.0

        clock.now = 0.020
        assert await asyncio.to_thread(all_decided.wait, 2)
        for decision in await decisions:
            assert decision.reason == "router_timeout"
            assert decision.complexity_score == 1.0
            assert decision.selected_tier == "tier_3"
            assert decision.router_latency_ms == 20.0

        # A timeout cannot free capacity while the underlying executor is still busy.
        assert (await router.route(request)).reason == "router_unavailable"
    finally:
        router.close()
        release.set()


@pytest.mark.asyncio
async def test_fallback_preserves_real_onnx_tier_and_serving_telemetry(
    router_artifact: Path,
    gateway_settings: Settings,
    telemetry_store: MemoryTelemetryStore,
) -> None:
    settings = Settings.model_validate(
        {
            **gateway_settings.model_dump(),
            "router_model_path": router_artifact,
            "router_timeout_ms": 1000,
            "primary_tier_2_model": "primary-mid",
            "fallback_base_url": HttpUrl("https://backup.test/v1"),
            "fallback_api_key": SecretStr("backup-test-key"),
            "fallback_tier_2_model": "backup-mid",
            "fallback_tier_3_model": "backup-high",
        }
    )
    app = create_app(settings, telemetry_store=telemetry_store)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway"
        ) as client,
    ):
        with respx.mock as upstream:
            primary = upstream.post(
                "https://provider.test/v1/chat/completions"
            ).respond(503)
            fallback = upstream.post("https://backup.test/v1/chat/completions").respond(
                json={
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "answer"},
                            "finish_reason": "stop",
                        }
                    ]
                }
            )
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer gateway-test-key"},
                json=request_for("an").model_dump(mode="json", exclude_none=True),
            )

    assert response.status_code == 200
    assert response.json()["model"] == "backup-mid"
    assert primary.call_count == fallback.call_count == 1
    assert json.loads(primary.calls.last.request.content)["model"] == "primary-mid"
    assert json.loads(fallback.calls.last.request.content)["model"] == "backup-mid"
    (record,) = telemetry_store.records
    assert record.router_score == 0.33
    assert record.selected_tier == "tier_2"
    assert record.router_reason == "onnx_score"
    assert record.router_latency_ms is not None
    assert record.provider == "fallback"
    assert record.model == "backup-mid"
    assert record.fallback_triggered is True
