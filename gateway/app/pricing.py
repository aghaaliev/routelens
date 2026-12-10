"""Load versioned provider rates and estimate charges in USD."""

import json
from collections.abc import Sequence
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal, localcontext
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field

from .contracts import Nonempty

_MILLION = Decimal(1_000_000)
_USD_QUANTUM = Decimal("0.00000001")


class ModelRates(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)

    prompt_usd_per_million: Annotated[Decimal, Field(ge=0)]
    completion_usd_per_million: Annotated[Decimal, Field(ge=0)]


class PricingTable(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    revision: Nonempty
    providers: dict[Nonempty, dict[Nonempty, ModelRates]]

    @classmethod
    def from_file(cls, path: Path) -> Self:
        with path.open(encoding="utf-8") as source:
            return cls.model_validate(json.load(source, parse_float=Decimal))

    def unrounded_cost(
        self,
        provider: str,
        model: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> Decimal | None:
        rates = self.providers.get(provider, {}).get(model)
        if rates is None or prompt_tokens is None or completion_tokens is None:
            return None

        prompt_count, completion_count = (
            Decimal(prompt_tokens),
            Decimal(completion_tokens),
        )
        prompt_rate = rates.prompt_usd_per_million
        completion_rate = rates.completion_usd_per_million
        lowest_exponent = min(
            int(prompt_rate.as_tuple().exponent),
            int(completion_rate.as_tuple().exponent),
        )
        highest_digit = max(
            prompt_count.adjusted() + prompt_rate.adjusted(),
            completion_count.adjusted() + completion_rate.adjusted(),
        )
        # Keep every digit of the two products and allow carries from multiplication and addition.
        precision = highest_digit - lowest_exponent + 3
        with localcontext(Context(prec=precision, Emin=MIN_EMIN, Emax=MAX_EMAX)):
            return (
                prompt_count * prompt_rate + completion_count * completion_rate
            ) / _MILLION

    def estimate_cost(
        self,
        provider: str,
        model: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> Decimal | None:
        cost = self.unrounded_cost(provider, model, prompt_tokens, completion_tokens)
        return None if cost is None else round_usd(cost)


def round_usd(amount: Decimal) -> Decimal:
    precision = max(1, amount.adjusted() + 10)
    with localcontext(Context(prec=precision, Emin=MIN_EMIN, Emax=MAX_EMAX)):
        return amount.quantize(_USD_QUANTUM, rounding=ROUND_HALF_EVEN)


def round_total_usd(amounts: Sequence[Decimal]) -> Decimal:
    lowest_exponent = min(
        (int(amount.as_tuple().exponent) for amount in amounts), default=0
    )
    highest_digit = max((amount.adjusted() for amount in amounts), default=0)
    precision = max(1, highest_digit - lowest_exponent + len(str(len(amounts))) + 1)
    with localcontext(Context(prec=precision, Emin=MIN_EMIN, Emax=MAX_EMAX)):
        return round_usd(sum(amounts, Decimal(0)))
