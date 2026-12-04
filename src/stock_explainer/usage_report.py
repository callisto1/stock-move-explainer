"""Usage report: what the call ledger says was spent, plus the provider account's balance."""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from stock_explainer.domain import UsageSummary
from stock_explainer.llm.base import AccountBalance
from stock_explainer.storage import Repository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UsageReport:
    summary: UsageSummary
    balance: AccountBalance | None
    balance_error: str | None


BalanceLookup = Callable[[], AccountBalance]


class UsageService:
    """The balance is cached briefly so a UI can refresh the report freely without
    hitting the provider on every request."""

    def __init__(
        self,
        repository: Repository,
        balance_lookup: BalanceLookup | None,
        ttl_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._repository = repository
        self._balance_lookup = balance_lookup
        self._ttl = ttl_seconds
        self._clock = clock
        self._cached: tuple[float, AccountBalance | None, str | None] | None = None
        self._lock = threading.Lock()

    def report(self) -> UsageReport:
        balance, error = self._balance()
        return UsageReport(self._repository.usage_summary(), balance, error)

    def _balance(self) -> tuple[AccountBalance | None, str | None]:
        if self._balance_lookup is None:
            return None, None
        with self._lock:
            now = self._clock()
            if self._cached and now - self._cached[0] < self._ttl:
                return self._cached[1], self._cached[2]
            try:
                balance, error = self._balance_lookup(), None
            except Exception as failure:  # the report is still useful without it
                logger.warning("Could not read the account balance: %s", failure)
                balance, error = None, str(failure)
            self._cached = (now, balance, error)
            return balance, error
