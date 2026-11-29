"""A spending cap on paid models, checked before every call and fed after it.

Every client calls :meth:`Budget.check` before a call that may be paid, and
:meth:`Budget.record` after every call, local or not, with its tokens. Over the
cap :meth:`~Budget.check` raises :class:`BudgetExceededError`: callers treat it
as any model failure and fall back to their deterministic text.

:class:`MonthlyBudget` is the cap of Limen: a monthly limit in dollars over a
:class:`SpendStore` the application provides (a table, a file). If the spend
cannot be read the call does not start: a cap that opens when its store is down
is no cap.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Protocol

log = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """The cap is reached, or the spend cannot be read."""


class Budget(Protocol):
    """What a chat client asks before and tells after a call."""

    async def check(self, model: str) -> None:
        """Raise :class:`BudgetExceededError` if a call to ``model`` must not start."""
        ...

    async def record(
        self,
        *,
        origin: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        batch: bool = False,
        reference: str | None = None,
    ) -> Decimal:
        """Write the call down and return its cost (zero for a local model)."""
        ...


class NoBudget:
    """No cap and no record: every call goes."""

    async def check(self, model: str) -> None:
        return None

    async def record(
        self,
        *,
        origin: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        batch: bool = False,
        reference: str | None = None,
    ) -> Decimal:
        return Decimal(0)


#: The budget clients use when none is given.
NO_BUDGET = NoBudget()


class SpendStore(Protocol):
    """Where the spend of the month lives."""

    async def month_spend(self) -> Decimal: ...

    async def record(
        self,
        *,
        origin: str,
        reference: str | None,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: Decimal,
    ) -> None: ...


def first_of_next_month(day: date) -> date:
    """The day the monthly cap opens again."""
    return date(day.year + 1, 1, 1) if day.month == 12 else date(day.year, day.month + 1, 1)


#: The cost of a call: ``(model, input_tokens, output_tokens, batch) -> dollars or None``.
CostFn = Callable[[str, int, int, bool], Decimal | None]


class MonthlyBudget:
    """A monthly cap in dollars over a :class:`SpendStore`.

    The spend is read again at most every ``cache_s`` seconds: a briefing makes
    several calls in a row, each worth cents.
    """

    def __init__(
        self,
        store: SpendStore,
        *,
        limit_usd: Decimal | Callable[[], Decimal],
        cost: CostFn,
        cache_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], date] = lambda: datetime.now(UTC).date(),
    ) -> None:
        self._store = store
        self._limit = limit_usd
        self._cost = cost
        self._cache_s = cache_s
        self._clock = clock
        self._today = today
        self._cache: tuple[float, Decimal] | None = None

    @property
    def limit_usd(self) -> Decimal:
        return self._limit() if callable(self._limit) else self._limit

    async def month_spend(self) -> Decimal:
        now = self._clock()
        if self._cache is not None and now - self._cache[0] < self._cache_s:
            return self._cache[1]
        spend = await self._store.month_spend()
        self._cache = (now, spend)
        return spend

    async def exceeded(self) -> bool:
        return await self.month_spend() >= self.limit_usd

    async def check(self, model: str) -> None:
        limit = self.limit_usd
        try:
            spend = await self.month_spend()
        except Exception as exc:
            log.warning(
                "llm.budget_unreadable", extra={"model": model, "error": type(exc).__name__}
            )
            raise BudgetExceededError("the spend of the month cannot be read") from exc
        if spend >= limit:
            reopens = first_of_next_month(self._today())
            log.warning(
                "llm.budget_exceeded",
                extra={"model": model, "spend_usd": str(spend), "limit_usd": str(limit)},
            )
            raise BudgetExceededError(f"monthly cap of {limit} $ reached, until {reopens}")

    async def record(
        self,
        *,
        origin: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        batch: bool = False,
        reference: str | None = None,
    ) -> Decimal:
        """Write the call down; an error here does not lose the answer, already paid."""
        cost = self._cost(model, input_tokens, output_tokens, batch) or Decimal(0)
        try:
            await self._store.record(
                origin=origin,
                reference=reference,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
            )
        except Exception as exc:
            log.warning(
                "llm.spend_not_recorded",
                extra={"model": model, "cost_usd": str(cost), "error": type(exc).__name__},
            )
            return cost
        if self._cache is not None:
            self._cache = (self._cache[0], self._cache[1] + cost)
        return cost


__all__ = [
    "NO_BUDGET",
    "Budget",
    "BudgetExceededError",
    "CostFn",
    "MonthlyBudget",
    "NoBudget",
    "SpendStore",
    "first_of_next_month",
]
