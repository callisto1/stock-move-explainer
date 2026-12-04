"""Token and cost accounting.

Providers call `record_usage` after every model call. A caller that wants to know what a
piece of work cost wraps it in `metering()`. The current meter is held in a context
variable, so parallel investigations in different threads each count only their own calls,
including calls made deep inside, such as a specialist consulted by the agent.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0  # all prompt tokens, cached ones included
    output_tokens: int = 0  # includes reasoning tokens
    cached_input_tokens: int = 0  # prompt tokens read from the provider's cache
    cache_write_tokens: int = 0
    cost_usd: float | None = None  # None when the provider does not report cost
    calls: int = 1

    def __add__(self, other: "Usage") -> "Usage":
        costs = [c for c in (self.cost_usd, other.cost_usd) if c is not None]
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=round(sum(costs), 8) if costs else None,
            calls=self.calls + other.calls,
        )


NO_USAGE = Usage(calls=0)


@dataclass(frozen=True)
class ModelCall:
    """One model call, as reported by the provider."""

    provider: str | None
    model: str | None
    usage: Usage
    at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))


class UsageMeter:
    def __init__(self):
        self._total = NO_USAGE
        self._calls: list[ModelCall] = []
        self._lock = threading.Lock()

    def add(self, call: ModelCall) -> None:
        with self._lock:
            self._total = self._total + call.usage
            self._calls.append(call)

    @property
    def total(self) -> Usage:
        return self._total

    @property
    def calls(self) -> list[ModelCall]:
        with self._lock:
            return list(self._calls)


_current_meter: ContextVar[UsageMeter | None] = ContextVar("usage_meter", default=None)


@contextmanager
def metering() -> Iterator[UsageMeter]:
    meter = UsageMeter()
    token = _current_meter.set(meter)
    try:
        yield meter
    finally:
        _current_meter.reset(token)


def record_usage(usage: Usage, provider: str | None = None, model: str | None = None) -> None:
    meter = _current_meter.get()
    if meter is not None:
        meter.add(ModelCall(provider, model, usage))
