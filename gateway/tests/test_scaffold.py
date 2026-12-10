import json
from decimal import Decimal

import httpx
import pytest
from pydantic import ValidationError

from gateway.app import app
from gateway.app.contracts import (
    APIErrorEnvelope,
    BreakerSettings,
    BreakerSnapshot,
    CacheResult,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    RoutingDecision,
    ShadowEvalRecord,
    TimeoutBudgets,
)

USER_MESSAGE = {"role": "user", "content": "What is the forecast?"}
REQUEST = {"model": "routelens-auto", "messages": [USER_MESSAGE]}
TOOL_CALL = {
    "id": "call_forecast",
    "type": "function",
    "function": {"name": "forecast", "arguments": '{"city":"Baku"}'},
}
FORECAST_TOOL = {
    "type": "function",
    "function": {
        "name": "forecast",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
COMPLETION_METADATA = {
    "id": "chatcmpl-example",
    "created": 1_730_000_000,
    "model": "model-a",
}
USAGE = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}


@pytest.mark.asyncio
async def test_healthz() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_text_request_defaults() -> None:
    request = ChatCompletionRequest.model_validate_json(json.dumps(REQUEST))

    assert request.n == 1
    assert request.stream is False
    assert request.model_dump(mode="json", exclude_unset=True) == REQUEST


def test_stream_request_preserves_tool_history_and_options() -> None:
    payload = {
        **REQUEST,
        "messages": [
            USER_MESSAGE,
            {"role": "assistant", "tool_calls": [TOOL_CALL]},
            {"role": "tool", "content": "Clear skies", "tool_call_id": "call_forecast"},
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [FORECAST_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "forecast"}},
    }
    request = ChatCompletionRequest.model_validate_json(json.dumps(payload))

    assert request.model_dump(mode="json", exclude_unset=True) == payload


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"messages": [{"role": "unknown", "content": ""}]}, id="role"),
        pytest.param({"messages": [{"role": "user", "content": []}]}, id="multimodal"),
        pytest.param({"logprobs": True}, id="unsupported-option"),
        pytest.param({"n": 2}, id="multiple-choices"),
        pytest.param({"stream": "true"}, id="strict-types"),
        pytest.param({"temperature": float("nan")}, id="nonfinite-number"),
        pytest.param({"stream_options": {}}, id="usage-without-stream"),
        pytest.param(
            {"max_tokens": 2, "max_completion_tokens": 3}, id="duplicate-limits"
        ),
        pytest.param({"tool_choice": "required"}, id="choice-without-tools"),
        pytest.param(
            {
                "tools": [FORECAST_TOOL],
                "tool_choice": {"type": "function", "function": {"name": "other_tool"}},
            },
            id="undeclared-tool-choice",
        ),
        pytest.param(
            {"messages": [{"role": "assistant", "tool_calls": [TOOL_CALL]}]},
            id="missing-tool-result",
        ),
        pytest.param(
            {
                "messages": [
                    {"role": "tool", "content": "result", "tool_call_id": "orphan"}
                ]
            },
            id="orphan-tool-result",
        ),
    ],
)
def test_invalid_request_contract(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate_json(json.dumps({**REQUEST, **overrides}))


def test_completion_contract_round_trips_null_tool_content_and_usage() -> None:
    payload = {
        **COMPLETION_METADATA,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [TOOL_CALL],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": USAGE,
    }
    response = ChatCompletionResponse.model_validate_json(json.dumps(payload))

    assert response.model_dump(mode="json", exclude_unset=True) == payload
    invalid_usage = {**USAGE, "total_tokens": 13}
    with pytest.raises(ValidationError, match=r"total_tokens must equal"):
        ChatCompletionResponse.model_validate({**payload, "usage": invalid_usage})


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            {
                "choices": [
                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                ]
            },
            id="role",
        ),
        pytest.param(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [{"index": 0, "function": {"arguments": "}"}}]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            },
            id="tool-fragment",
        ),
        pytest.param(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            id="finish",
        ),
        pytest.param({"choices": [], "usage": USAGE}, id="aggregate-usage"),
    ],
)
def test_stream_chunk_contract_preserves_frame_fields(
    fields: dict[str, object],
) -> None:
    payload = {**COMPLETION_METADATA, "object": "chat.completion.chunk", **fields}
    chunk = ChatCompletionChunk.model_validate_json(json.dumps(payload))

    assert chunk.model_dump(mode="json", exclude_unset=True) == payload


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            {"choices": [{"index": 0, "delta": {"content": "text"}}]},
            id="required-nullable-finish",
        ),
        pytest.param(
            {
                "choices": [
                    {"index": 0, "delta": {"content": "text"}, "finish_reason": "stop"}
                ]
            },
            id="combined-delta-and-finish",
        ),
        pytest.param(
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": USAGE,
            },
            id="combined-choice-and-usage",
        ),
        pytest.param({"choices": []}, id="empty-frame"),
    ],
)
def test_invalid_stream_chunk_contract(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionChunk.model_validate(
            {**COMPLETION_METADATA, "object": "chat.completion.chunk", **fields}
        )


def test_error_envelope_requires_nullable_param() -> None:
    error = {
        "message": "Provider timed out",
        "type": "server_error",
        "code": "provider_timeout",
    }
    assert (
        APIErrorEnvelope.model_validate({"error": {**error, "param": None}}).error.param
        is None
    )

    with pytest.raises(ValidationError, match=r"error\.param"):
        APIErrorEnvelope.model_validate({"error": error})


def test_breaker_settings_and_snapshot() -> None:
    assert BreakerSettings().model_dump() == {
        "failure_threshold": 3,
        "cooldown_ms": 30_000,
    }
    assert BreakerSnapshot().state == "CLOSED"
    assert BreakerSnapshot(state="OPEN", retry_at_ms=30_000).retry_at_ms == 30_000

    with pytest.raises(ValidationError, match="only an open breaker"):
        BreakerSnapshot(state="OPEN")
    with pytest.raises(ValidationError, match="only an open breaker"):
        BreakerSnapshot(state="HALF_OPEN", retry_at_ms=30_000)


def test_timeout_budgets_have_documented_defaults_and_reject_invalid_limits() -> None:
    assert TimeoutBudgets().model_dump() == {
        "request_timeout_ms": 30_000,
        "first_chunk_timeout_ms": 10_000,
        "stream_timeout_ms": 120_000,
        "provider_connect_timeout_ms": 2_000,
        "provider_response_timeout_ms": 12_000,
        "provider_first_chunk_timeout_ms": 8_000,
        "provider_stream_idle_timeout_ms": 15_000,
        "router_timeout_ms": 20,
        "cache_timeout_ms": 75,
        "shadow_enqueue_timeout_ms": 15,
        "shadow_job_timeout_ms": 60_000,
    }
    with pytest.raises(ValidationError, match="first chunk budget"):
        TimeoutBudgets(first_chunk_timeout_ms=10, stream_timeout_ms=9)
    with pytest.raises(ValidationError, match="provider_connect_timeout_ms"):
        TimeoutBudgets(provider_connect_timeout_ms=0)


def test_routing_decision_requires_tier_consistent_with_score() -> None:
    with pytest.raises(ValidationError, match="selected_tier"):
        RoutingDecision(
            complexity_score=0.67,
            selected_tier="tier_2",
            reason="onnx_score",
            router_latency_ms=0,
        )


def test_cache_guard_requires_candidate() -> None:
    with pytest.raises(ValidationError, match="requires a candidate"):
        CacheResult(hit=False, similarity=None, guard_passed=True, cached_response=None)


def test_shadow_record_validates_winner_and_round_trips_decimal_json() -> None:
    payload = {
        "primary_model": "model-a",
        "shadow_model": "model-b",
        "swapped_order": True,
        "judge_winner": "shadow",
        "score_primary": 7,
        "score_shadow": 8,
        "judge_rationale": "The shadow answer is more precise.",
        "cost_delta_usd": "-0.00003000",
    }
    record = ShadowEvalRecord.model_validate_json(json.dumps(payload))

    assert record.cost_delta_usd == Decimal("-0.00003000")
    assert record.model_dump(mode="json") == payload
    with pytest.raises(ValidationError, match="judge_winner must match"):
        ShadowEvalRecord.model_validate_json(
            json.dumps({**payload, "judge_winner": "primary"})
        )
