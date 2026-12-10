import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal, localcontext

import httpx
import pytest
import respx

from gateway.app.deadlines import Deadline, DeadlineExceeded
from gateway.app.pricing import PricingTable
from gateway.app.provider import OpenAIProvider
from gateway.app.settings import Settings
from gateway.app.shadow_enqueue import ShadowJob
from gateway.app.shadow_judge import ShadowEvaluator

SHADOW_URL = "https://shadow.test/v1"
JUDGE_URL = "https://judge.test/v1"
SHADOW_COMPLETIONS = f"{SHADOW_URL}/chat/completions"
JUDGE_COMPLETIONS = f"{JUDGE_URL}/chat/completions"
PRIMARY_ANSWER = 'A first candidate with "quotes" and a newline\n.'
SHADOW_ANSWER = "A different candidate."
HISTORY = [
    {"role": "system", "content": "Answer in plain text."},
    {"role": "user", "content": "Explain EUR €5."},
    {"role": "assistant", "content": "The amount is five euros."},
    {"role": "user", "content": "What currency is that?"},
]
REQUEST = {
    "model": "routelens-auto",
    "messages": HISTORY,
    "stream": True,
    "stream_options": {"include_usage": True},
    "temperature": 0.2,
    "max_tokens": 18,
    "seed": 42,
}


@pytest.fixture
def job() -> ShadowJob:
    return ShadowJob(
        request_id="sample-request",
        request_json=json.dumps(REQUEST),
        primary_provider="primary",
        primary_model="served-model",
        primary_answer=PRIMARY_ANSWER,
        primary_cost_usd=Decimal("0.000030"),
    )


@pytest.fixture
def pricing() -> PricingTable:
    # The worker's prices can change after the original answer was served.
    return _pricing("30.00", "50.00", "2.00", "4.00")


def _pricing(
    primary_prompt: str,
    primary_completion: str,
    shadow_prompt: str,
    shadow_completion: str,
) -> PricingTable:
    return PricingTable.model_validate(
        {
            "revision": "judge-tests",
            "providers": {
                "primary": {
                    "served-model": {
                        "prompt_usd_per_million": primary_prompt,
                        "completion_usd_per_million": primary_completion,
                    }
                },
                "fallback": {
                    "shadow-model": {
                        "prompt_usd_per_million": shadow_prompt,
                        "completion_usd_per_million": shadow_completion,
                    }
                },
                "judge": {
                    "judge-model": {
                        "prompt_usd_per_million": "100",
                        "completion_usd_per_million": "100",
                    }
                },
            },
        }
    )


def _completion(
    content: str, *, usage: tuple[int, int] | None = None, finish_reason: str = "stop"
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": None
            if usage is None
            else {
                "prompt_tokens": usage[0],
                "completion_tokens": usage[1],
                "total_tokens": sum(usage),
            },
        },
    )


def _judgment(scores: tuple[int, int], rationale: str) -> httpx.Response:
    return _completion(
        json.dumps(
            {
                "score_first": scores[0],
                "score_second": scores[1],
                "rationale": rationale,
            }
        ),
        usage=(10_000, 10_000),
    )


@asynccontextmanager
async def _evaluator(
    settings: Settings, pricing: PricingTable | None, *, swapped: bool = False
) -> AsyncIterator[ShadowEvaluator]:
    async with httpx.AsyncClient(timeout=None) as client:
        shadow = OpenAIProvider(
            client,
            name="fallback",
            model="shadow-model",
            base_url=SHADOW_URL,
            api_key="shadow-test",
        )
        judge = OpenAIProvider(
            client,
            name="judge",
            model="judge-model",
            base_url=JUDGE_URL,
            api_key="judge-test",
        )
        yield ShadowEvaluator(
            shadow, judge, pricing, settings, swap_order=lambda: swapped
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "swapped", [False, True], ids=["primary-first", "shadow-first"]
)
@pytest.mark.parametrize(
    (
        "unswapped_scores",
        "swapped_scores",
        "shadow_usage",
        "expected_scores",
        "winner",
        "cost",
    ),
    [
        ((10, 4), (7, 8), (5, 6), (9, 6), "primary", Decimal("0.000004")),
        ((8, 10), (8, 2), (3, 2), (5, 9), "shadow", Decimal("-0.000016")),
        ((10, 0), (10, 0), (5, 5), (5, 5), "tie", Decimal("0.00000000")),
    ],
    ids=[
        "primary-wins-higher-shadow-cost",
        "shadow-wins-lower-shadow-cost",
        "position-bias-tie",
    ],
)
async def test_replay_and_score_each_presentation_by_position(
    gateway_settings: Settings,
    job: ShadowJob,
    pricing: PricingTable,
    swapped: bool,
    unswapped_scores: tuple[int, int],
    swapped_scores: tuple[int, int],
    shadow_usage: tuple[int, int],
    expected_scores: tuple[int, int],
    winner: str,
    cost: Decimal,
) -> None:
    normal = [PRIMARY_ANSWER, SHADOW_ANSWER]
    reversed_answers = [SHADOW_ANSWER, PRIMARY_ANSWER]
    presentations = (
        [reversed_answers, normal] if swapped else [normal, reversed_answers]
    )

    def judge_completion(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "judge-model"
        assert payload["response_format"] == {"type": "json_object"}
        assert [message["role"] for message in payload["messages"]] == [
            "system",
            "user",
        ]
        prompt = json.loads(payload["messages"][1]["content"])
        assert prompt == {"messages": HISTORY, "answers": presentations.pop(0)}
        if prompt["answers"] == reversed_answers:
            return _judgment(swapped_scores, "Shadow text displayed first.")
        return _judgment(unswapped_scores, "Primary text displayed first.")

    with respx.mock(assert_all_called=True) as router:
        shadow = router.post(SHADOW_COMPLETIONS).mock(
            return_value=_completion(SHADOW_ANSWER, usage=shadow_usage)
        )
        judge = router.post(JUDGE_COMPLETIONS).mock(side_effect=judge_completion)
        async with _evaluator(gateway_settings, pricing, swapped=swapped) as evaluator:
            record = await evaluator.evaluate(job, Deadline(10, lambda: 0))

    assert (shadow.call_count, judge.call_count) == (1, 2)
    assert json.loads(shadow.calls.last.request.content) == {
        "model": "shadow-model",
        "messages": HISTORY,
        "stream": False,
        "temperature": 0.2,
        "max_completion_tokens": 18,
        "seed": 42,
    }
    assert record is not None
    assert (record.primary_model, record.shadow_model) == (
        "served-model",
        "shadow-model",
    )
    assert record.swapped_order is swapped
    assert (record.score_primary, record.score_shadow) == expected_scores
    assert record.judge_winner == winner
    assert "Shadow text displayed first." in record.judge_rationale
    assert "Primary text displayed first." in record.judge_rationale
    assert isinstance(record.cost_delta_usd, Decimal)
    assert record.cost_delta_usd == cost
    assert record.model_dump(mode="json")["cost_delta_usd"] == format(cost, ".8f")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_snapshot", "shadow_rate", "expected"),
    [("0.000000005", "0.015", "0.00000001"), ("0.000000015", "0.005", "-0.00000001")],
)
async def test_cost_rounds_once_after_signed_subtraction(
    gateway_settings: Settings,
    job: ShadowJob,
    primary_snapshot: str,
    shadow_rate: str,
    expected: str,
) -> None:
    pricing = _pricing("0", "0", shadow_rate, "0")
    job = job.model_copy(update={"primary_cost_usd": Decimal(primary_snapshot)})
    with respx.mock(assert_all_called=True) as router:
        router.post(SHADOW_COMPLETIONS).mock(
            return_value=_completion(SHADOW_ANSWER, usage=(1, 0))
        )
        router.post(JUDGE_COMPLETIONS).mock(
            side_effect=[
                _judgment((10, 9), "One point difference."),
                _judgment((9, 10), "One point difference."),
            ]
        )
        async with _evaluator(gateway_settings, pricing) as evaluator:
            with localcontext(prec=1):
                record = await evaluator.evaluate(job, Deadline(10, lambda: 0))

    assert record is not None
    assert record.cost_delta_usd == Decimal(expected)
    assert record.model_dump(mode="json")["cost_delta_usd"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_second_judgment",
    [
        {"score_first": 11, "score_second": 3, "rationale": "Too high"},
        {"score_first": -1, "score_second": 3, "rationale": "Too low"},
        {"score_first": "9", "score_second": 3, "rationale": "String score"},
        {"score_first": 9.0, "score_second": 3, "rationale": "Float score"},
        {"score_first": True, "score_second": 3, "rationale": "Boolean score"},
        {"score_first": 9, "rationale": "Missing score"},
        {"score_first": 9, "score_second": 3, "rationale": "  "},
        {"score_primary": 9, "score_shadow": 3, "rationale": "Model role fields"},
    ],
)
async def test_invalid_reversed_judgment_discards_entire_evaluation(
    gateway_settings: Settings,
    job: ShadowJob,
    pricing: PricingTable,
    invalid_second_judgment: dict[str, object],
) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.post(SHADOW_COMPLETIONS).mock(
            return_value=_completion(SHADOW_ANSWER, usage=(5, 6))
        )
        judge = router.post(JUDGE_COMPLETIONS).mock(
            side_effect=[
                _judgment((9, 3), "Score for first presentation."),
                _completion(json.dumps(invalid_second_judgment)),
            ]
        )
        async with _evaluator(gateway_settings, pricing) as evaluator:
            assert await evaluator.evaluate(job, Deadline(10, lambda: 0)) is None

    assert judge.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "finish_reason"),
    [(None, "stop"), ((5, 6), "length")],
    ids=["missing-usage", "unfinished-shadow-answer"],
)
async def test_unusable_shadow_completion_skips_both_judge_calls(
    gateway_settings: Settings,
    job: ShadowJob,
    pricing: PricingTable,
    usage: tuple[int, int] | None,
    finish_reason: str,
) -> None:
    with respx.mock(assert_all_called=False) as router:
        shadow = router.post(SHADOW_COMPLETIONS).mock(
            return_value=_completion(
                SHADOW_ANSWER, usage=usage, finish_reason=finish_reason
            )
        )
        judge = router.post(JUDGE_COMPLETIONS).mock()
        async with _evaluator(gateway_settings, pricing) as evaluator:
            assert await evaluator.evaluate(job, Deadline(10, lambda: 0)) is None

    assert (shadow.call_count, judge.call_count) == (1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", ["pricing", "primary-cost", "shadow-cost"])
async def test_missing_price_skips_replay(
    gateway_settings: Settings, job: ShadowJob, pricing: PricingTable, unavailable: str
) -> None:
    table: PricingTable | None = pricing
    if unavailable == "pricing":
        table = None
    elif unavailable == "primary-cost":
        job = job.model_copy(update={"primary_cost_usd": None})
    else:
        pricing.providers.pop("fallback")

    with respx.mock(assert_all_called=False) as router:
        shadow = router.post(SHADOW_COMPLETIONS).mock()
        judge = router.post(JUDGE_COMPLETIONS).mock()
        async with _evaluator(gateway_settings, table) as evaluator:
            assert await evaluator.evaluate(job, Deadline(10, lambda: 0)) is None

    assert (shadow.call_count, judge.call_count) == (0, 0)


@pytest.mark.asyncio
async def test_reversed_presentation_shares_original_job_deadline(
    gateway_settings: Settings, job: ShadowJob, pricing: PricingTable
) -> None:
    now = 0.0

    async def judge_completion(request: httpx.Request) -> httpx.Response:
        nonlocal now
        # All three completions share a single three-second job budget.
        assert request.extensions["timeout"]["connect"] == pytest.approx(3.0 - now)
        now += 1.0
        return _judgment((8, 3), "Judgment completed.")

    async def shadow_completion(request: httpx.Request) -> httpx.Response:
        nonlocal now
        now += 1.0
        return _completion(SHADOW_ANSWER, usage=(5, 6))

    with respx.mock(assert_all_called=True) as router:
        router.post(SHADOW_COMPLETIONS).mock(side_effect=shadow_completion)
        judge = router.post(JUDGE_COMPLETIONS).mock(side_effect=judge_completion)
        async with _evaluator(gateway_settings, pricing) as evaluator:
            with pytest.raises(DeadlineExceeded):
                await evaluator.evaluate(job, Deadline(3, lambda: now))

    assert judge.call_count == 2
