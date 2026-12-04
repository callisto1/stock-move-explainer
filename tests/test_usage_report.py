import httpx
import pytest

from stock_explainer.llm.openrouter import OPENROUTER_CREDITS_URL, OpenRouterAccount
from stock_explainer.llm.usage import ModelCall, Usage
from stock_explainer.storage import Repository
from stock_explainer.usage_report import AccountBalance, UsageService


def account(handler) -> OpenRouterAccount:
    return OpenRouterAccount(
        "or-key", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_openrouter_balance_is_read_from_the_credits_endpoint():
    seen = {}

    def handler(request):
        seen["url"], seen["auth"] = str(request.url), request.headers["authorization"]
        return httpx.Response(200, json={"data": {"total_credits": 10, "total_usage": 1.575}})

    balance = account(handler).balance()

    assert seen == {"url": OPENROUTER_CREDITS_URL, "auth": "Bearer or-key"}
    assert balance == AccountBalance("openrouter", 10.0, 1.575, pytest.approx(8.425))


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(401, json={"error": {"message": "bad key"}}),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, text="<html>"),
    ],
)
def test_balance_failures_are_errors(reply):
    from stock_explainer.llm import ModelError

    with pytest.raises(ModelError):
        account(lambda request: reply).balance()


def test_usage_report_combines_the_ledger_with_a_cached_balance(tmp_path):
    repo = Repository(tmp_path / "u.db")
    repo.record_model_calls(
        [ModelCall("openrouter", "m", Usage(10, 5, cost_usd=0.5))], kind="chat", ticker=None
    )
    lookups = []

    def balance():
        lookups.append(1)
        return AccountBalance("openrouter", 10.0, 2.0, 8.0)

    clock = {"now": 1000.0}
    service = UsageService(repo, balance, ttl_seconds=60, clock=lambda: clock["now"])

    first = service.report()
    service.report()
    clock["now"] += 61
    service.report()

    assert first.summary.totals.cost_usd == 0.5
    assert first.balance.remaining_usd == 8.0 and first.balance_error is None
    assert len(lookups) == 2  # cached for 60 seconds


def test_usage_report_survives_a_balance_failure(tmp_path):
    from stock_explainer.llm import ModelError

    def broken():
        raise ModelError("OpenRouter is down")

    report = UsageService(Repository(tmp_path / "u.db"), broken).report()

    assert report.balance is None and "down" in report.balance_error
    assert report.summary.totals.calls == 0


def test_without_an_account_lookup_there_is_no_balance(tmp_path):
    report = UsageService(Repository(tmp_path / "u.db"), None).report()

    assert report.balance is None and report.balance_error is None
