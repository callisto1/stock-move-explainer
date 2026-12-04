"""Provider adapters: each translates the neutral interface to its wire format."""

import json

import httpx
import pytest

from stock_explainer.llm import ModelError, StopReason, ToolResult, ToolSpec, build_provider
from stock_explainer.llm.openrouter import OPENROUTER_URL, OpenRouterProvider

SEARCH = ToolSpec(
    "search_news",
    "Search news.",
    {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
)


# --- OpenRouter ------------------------------------------------------------------------


class OpenRouterStub:
    """httpx transport that records requests and replies with scripted payloads."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == OPENROUTER_URL
        self.requests.append({"body": json.loads(request.content), "headers": request.headers})
        status, payload = self.replies.pop(0)
        return httpx.Response(status, json=payload)


def openrouter(stub: OpenRouterStub) -> OpenRouterProvider:
    return OpenRouterProvider(
        "or-key",
        "anthropic/claude-opus-5.5",
        effort="low",
        http_client=httpx.Client(transport=httpx.MockTransport(stub)),
    )


def completion(message: dict, finish_reason: str) -> tuple[int, dict]:
    return 200, {"choices": [{"index": 0, "message": message, "finish_reason": finish_reason}]}


def test_openrouter_tool_loop_round_trip():
    assistant_with_call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "search_news", "arguments": '{"query": "nvda"}'},
            }
        ],
        "reasoning_details": [{"type": "reasoning.encrypted", "data": "xyz"}],
    }
    stub = OpenRouterStub(
        completion(assistant_with_call, "tool_calls"),
        completion({"role": "assistant", "content": "Done."}, "stop"),
    )
    conversation = openrouter(stub).start("Be helpful.", [("user", "Why?")], [SEARCH])

    first = conversation.step()
    conversation.add_tool_results([ToolResult("call_1", "boom", is_error=True)])
    second = conversation.step()

    assert first.stop is StopReason.TOOL_USE
    assert [(c.id, c.name, c.arguments) for c in first.tool_calls] == [
        ("call_1", "search_news", {"query": "nvda"})
    ]
    assert second.stop is StopReason.END and second.text == "Done."

    body = stub.requests[0]["body"]
    assert stub.requests[0]["headers"]["authorization"] == "Bearer or-key"
    assert body["model"] == "anthropic/claude-opus-5.5"
    assert body["reasoning"] == {"effort": "low"}
    assert body["messages"] == [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Why?"},
    ]
    assert body["tools"][0] == {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "Search news.",
            "parameters": SEARCH.parameters,
        },
    }
    replayed = stub.requests[1]["body"]["messages"]
    assert replayed[2] == assistant_with_call  # replayed unchanged, reasoning included
    assert replayed[3] == {"role": "tool", "tool_call_id": "call_1", "content": "ERROR: boom"}


def test_openrouter_tool_calls_with_stop_finish_reason_still_count_as_tool_use():
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "x", "arguments": "not json"}}
        ],
    }
    stub = OpenRouterStub(completion(message, "stop"))

    turn = openrouter(stub).start("s", [("user", "u")], []).step()

    assert turn.stop is StopReason.TOOL_USE
    assert turn.tool_calls[0].arguments == {}


@pytest.mark.parametrize(
    ("finish", "stop"), [("length", StopReason.TRUNCATED), ("content_filter", StopReason.REFUSAL)]
)
def test_openrouter_finish_reasons(finish, stop):
    stub = OpenRouterStub(completion({"role": "assistant", "content": ""}, finish))

    assert openrouter(stub).start("s", [("user", "u")], []).step().stop is stop


def test_openrouter_http_error_is_a_model_error_with_its_message():
    stub = OpenRouterStub((402, {"error": {"code": 402, "message": "Insufficient credits"}}))

    with pytest.raises(ModelError, match="402: Insufficient credits"):
        openrouter(stub).start("s", [("user", "u")], []).step()


def test_openrouter_error_body_with_200_is_a_model_error():
    stub = OpenRouterStub((200, {"error": {"code": 502, "message": "upstream failed"}}))

    with pytest.raises(ModelError, match="upstream failed"):
        openrouter(stub).start("s", [("user", "u")], []).step()


def test_openrouter_complete_json_requests_a_strict_schema():
    stub = OpenRouterStub(completion({"role": "assistant", "content": '{"a": 1}'}, "stop"))
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}

    result = openrouter(stub).complete_json("sys", "user", schema, timeout_seconds=5)

    assert result == {"a": 1}
    body = stub.requests[0]["body"]
    assert body["response_format"]["json_schema"] == {
        "name": "answer",
        "strict": True,
        "schema": schema,
    }
    assert body["provider"] == {"require_parameters": True}


@pytest.mark.parametrize("content", ["not json", "[1, 2]", ""])
def test_openrouter_complete_json_rejects_non_object_answers(content):
    stub = OpenRouterStub(completion({"role": "assistant", "content": content}, "stop"))

    with pytest.raises(ModelError):
        openrouter(stub).complete_json("s", "u", {}, timeout_seconds=5)


def test_openrouter_complete_json_accepts_a_fenced_block():
    stub = OpenRouterStub(
        completion({"role": "assistant", "content": '```json\n{"a": 1}\n```'}, "stop")
    )

    assert openrouter(stub).complete_json("s", "u", {}, timeout_seconds=5) == {"a": 1}


# --- factory ---------------------------------------------------------------------------


def test_openrouter_provider_needs_a_key():
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        build_provider("m", "low", openrouter_api_key=None)


# --- OpenRouter retries ----------------------------------------------------------------


def retrying_openrouter(stub: OpenRouterStub, sleeps: list) -> OpenRouterProvider:
    return OpenRouterProvider(
        "or-key",
        "m",
        http_client=httpx.Client(transport=httpx.MockTransport(stub)),
        sleep=sleeps.append,
    )


IN_FLIGHT = (
    402,
    {
        "error": {
            "code": 402,
            "message": "This request would exceed your available "
            "credits given your current in-flight requests. Retry after ...",
        }
    },
)


@pytest.mark.parametrize(
    "failure",
    [
        IN_FLIGHT,
        (429, {"error": {"code": 429, "message": "Rate limited"}}),
        (502, {"error": {"code": 502, "message": "Provider error"}}),
    ],
)
def test_openrouter_retries_transient_failures(failure):
    sleeps = []
    stub = OpenRouterStub(failure, completion({"role": "assistant", "content": "ok"}, "stop"))

    turn = retrying_openrouter(stub, sleeps).start("s", [("user", "u")], []).step()

    assert turn.text == "ok"
    assert len(stub.requests) == 2 and len(sleeps) == 1


@pytest.mark.parametrize(
    "failure",
    [
        (401, {"error": {"code": 401, "message": "Bad key"}}),
        (402, {"error": {"code": 402, "message": "Insufficient credits"}}),
        (400, {"error": {"code": 400, "message": "Bad request"}}),
    ],
)
def test_openrouter_does_not_retry_permanent_failures(failure):
    sleeps = []
    stub = OpenRouterStub(failure)

    with pytest.raises(ModelError):
        retrying_openrouter(stub, sleeps).start("s", [("user", "u")], []).step()

    assert len(stub.requests) == 1 and sleeps == []


def test_openrouter_gives_up_after_max_attempts_with_backoff():
    sleeps = []
    stub = OpenRouterStub(*[IN_FLIGHT] * 4)

    with pytest.raises(ModelError, match="402"):
        retrying_openrouter(stub, sleeps).start("s", [("user", "u")], []).step()

    assert len(stub.requests) == 4
    assert sleeps == sorted(sleeps) and len(sleeps) == 3


def test_openrouter_honours_retry_after():
    class RetryAfterStub(OpenRouterStub):
        def __call__(self, request):
            response = super().__call__(request)
            if response.status_code == 429:
                response.headers["Retry-After"] = "7"
            return response

    sleeps = []
    stub = RetryAfterStub(
        (429, {"error": {"message": "slow down"}}),
        completion({"role": "assistant", "content": "ok"}, "stop"),
    )

    retrying_openrouter(stub, sleeps).start("s", [("user", "u")], []).step()

    assert sleeps == [7.0]


# --- usage and prompt caching ----------------------------------------------------------


def test_openrouter_records_usage_and_cost_for_each_call():
    from stock_explainer.llm.usage import metering

    reply = completion({"role": "assistant", "content": "ok"}, "stop")
    reply[1]["usage"] = {
        "prompt_tokens": 1200,
        "completion_tokens": 80,
        "cost": 0.0123,
        "prompt_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 0},
    }
    stub = OpenRouterStub(reply)

    with metering() as meter:
        openrouter(stub).start("s", [("user", "u")], []).step()

    total = meter.total
    assert (total.input_tokens, total.output_tokens, total.cached_input_tokens) == (1200, 80, 1000)
    assert total.cost_usd == 0.0123


def test_openrouter_turns_on_prompt_caching_for_claude_models_only():
    claude = OpenRouterStub(completion({"role": "assistant", "content": "ok"}, "stop"))
    openrouter(claude).start("s", [("user", "u")], []).step()
    gpt_stub = OpenRouterStub(completion({"role": "assistant", "content": "ok"}, "stop"))
    gpt = OpenRouterProvider(
        "k", "openai/gpt-6.2-sol", http_client=httpx.Client(transport=httpx.MockTransport(gpt_stub))
    )
    gpt.start("s", [("user", "u")], []).step()

    assert claude.requests[0]["body"]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in gpt_stub.requests[0]["body"]  # OpenAI caches automatically


def test_openrouter_labels_recorded_calls_with_its_model():
    from stock_explainer.llm.usage import metering

    stub = OpenRouterStub(completion({"role": "assistant", "content": "ok"}, "stop"))

    with metering() as meter:
        openrouter(stub).start("s", [("user", "u")], []).step()

    assert [(c.provider, c.model) for c in meter.calls] == [
        ("openrouter", "anthropic/claude-opus-5.5")
    ]


# --- web search ------------------------------------------------------------------------


def test_search_web_uses_the_openrouter_tool_with_tight_limits_and_returns_citations():
    def citation(url, title, content):
        return {
            "type": "url_citation",
            "url_citation": {
                "url": url,
                "title": title,
                "content": content,
                "start_index": 0,
                "end_index": 5,
            },
        }

    message = {
        "role": "assistant",
        "content": "- A\n- B",
        "annotations": [
            citation("https://a", "Nvidia probe", "SEC staff..."),
            citation("https://b", "", None),
            citation("https://a", "Nvidia probe", "duplicate"),
        ],
    }
    stub = OpenRouterStub(completion(message, "stop"))

    results = openrouter(stub).search_web("Nvidia November 20 2026", max_results=4)

    assert [(r.url, r.title, r.snippet) for r in results] == [
        ("https://a", "Nvidia probe", "SEC staff..."),
        ("https://b", "https://b", None),
    ]
    body = stub.requests[0]["body"]
    assert "Nvidia November 20 2026" in body["messages"][0]["content"]
    assert body["tools"] == [
        {
            "type": "openrouter:web_search",
            "parameters": {
                "engine": "exa",
                "max_results": 4,
                "max_total_results": 4,
                "max_characters": 600,
            },
        }
    ]


def test_search_web_without_citations_returns_nothing():
    stub = OpenRouterStub(completion({"role": "assistant", "content": "Nothing found."}, "stop"))

    assert openrouter(stub).search_web("q", max_results=3) == []
