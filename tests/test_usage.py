import threading

from stock_explainer.llm.usage import Usage, metering, record_usage


def test_usage_adds_up_tokens_and_known_costs():
    total = Usage(10, 5, 2, 1, 0.01) + Usage(20, 10, 0, 0, None) + Usage(1, 1, 1, 0, 0.02)

    assert (total.input_tokens, total.output_tokens, total.cached_input_tokens) == (31, 16, 3)
    assert total.cost_usd == 0.03
    assert total.calls == 3


def test_cost_stays_unknown_when_no_call_reported_one():
    assert (Usage(1, 1) + Usage(2, 2)).cost_usd is None


def test_metering_collects_calls_recorded_inside_the_block():
    record_usage(Usage(100, 100, cost_usd=1.0))  # outside any meter: ignored

    with metering() as meter:
        record_usage(Usage(10, 5, cost_usd=0.01))
        record_usage(Usage(10, 5, cost_usd=0.02))

    assert meter.total.calls == 2
    assert meter.total.cost_usd == 0.03


def test_meters_in_parallel_threads_do_not_mix():
    results = {}

    def work(name: str, calls: int) -> None:
        with metering() as meter:
            for _ in range(calls):
                record_usage(Usage(1, 1, cost_usd=0.5))
        results[name] = meter.total.calls

    threads = [threading.Thread(target=work, args=(n, c)) for n, c in [("a", 3), ("b", 5)]]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == {"a": 3, "b": 5}


def test_meter_keeps_each_call_with_its_provider_and_model():
    with metering() as meter:
        record_usage(Usage(10, 5, cost_usd=0.01), provider="openrouter", model="anthropic/x")
        record_usage(Usage(20, 5, cost_usd=0.02), provider="openrouter", model="openai/y")

    assert [(c.provider, c.model, c.usage.input_tokens) for c in meter.calls] == [
        ("openrouter", "anthropic/x", 10),
        ("openrouter", "openai/y", 20),
    ]
    assert all(c.at for c in meter.calls)
