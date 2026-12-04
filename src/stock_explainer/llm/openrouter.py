"""OpenRouter adapter (OpenAI-compatible chat completions), giving access to many models,
including Claude, through one key."""

import json
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from stock_explainer.llm.base import (
    AccountBalance,
    AssistantTurn,
    ModelError,
    StopReason,
    ToolCall,
    ToolResult,
    ToolSpec,
    WebSearchResult,
)
from stock_explainer.llm.usage import Usage, record_usage

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
APP_TITLE = "Stock Move Explainer"
# Per-step output cap. OpenRouter reserves credit for every in-flight request based on
# this, so a lower cap lets parallel agents run on a small balance.
MAX_OUTPUT_TOKENS = 8000
MAX_ATTEMPTS = 4
WEB_SNIPPET_CHARACTERS = 600
BACKOFF_BASE_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 30.0
RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 524, 529}

_STOP_REASONS = {
    "stop": StopReason.END,
    "tool_calls": StopReason.TOOL_USE,
    "length": StopReason.TRUNCATED,
    "content_filter": StopReason.REFUSAL,
}
_SCHEMA_NAME = re.compile(r"[^a-zA-Z0-9_-]")


def _tool_definition(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    }


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}  # the tool handler reports missing arguments back to the model
    return value if isinstance(value, dict) else {}


class OpenRouterConversation:
    def __init__(self, provider: "OpenRouterProvider", messages, tools):
        self._provider = provider
        self._messages: list[dict[str, Any]] = messages
        self._tools = tools

    def step(self) -> AssistantTurn:
        body: dict[str, Any] = {"messages": self._messages}
        if self._tools:
            body["tools"] = self._tools
        choice = self._provider.post(body)["choices"][0]
        message = choice["message"]
        # Replay the assistant message unchanged (it may carry reasoning_details).
        self._messages.append(message)
        finish_reason = choice.get("finish_reason")
        if finish_reason == "error":
            raise ModelError("The model provider returned an error")
        tool_calls = [
            ToolCall(
                call["id"],
                call["function"]["name"],
                _parse_arguments(call["function"].get("arguments")),
            )
            for call in message.get("tool_calls") or []
        ]
        stop = _STOP_REASONS.get(finish_reason, StopReason.END)
        if tool_calls and stop is StopReason.END:
            stop = StopReason.TOOL_USE  # some providers report "stop" alongside tool calls
        return AssistantTurn(stop=stop, text=message.get("content") or "", tool_calls=tool_calls)

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for result in results:
            content = f"ERROR: {result.content}" if result.is_error else result.content
            self._messages.append(
                {"role": "tool", "tool_call_id": result.call_id, "content": content}
            )

    def add_user_message(self, text: str) -> None:
        self._messages.append({"role": "user", "content": text})


class OpenRouterProvider:
    name = "openrouter"

    def __init__(
        self,
        api_key: str,
        model: str,
        effort: str = "medium",
        http_client: httpx.Client | None = None,
        timeout_seconds: float = 300.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._api_key = api_key
        self.model = model
        self._effort = effort
        self._http = http_client or httpx.Client(timeout=timeout_seconds)
        self._sleep = sleep

    def start(self, system, messages, tools) -> OpenRouterConversation:
        history = [{"role": "system", "content": system}] + [
            {"role": role, "content": text} for role, text in messages
        ]
        return OpenRouterConversation(self, history, [_tool_definition(t) for t in tools])

    def post(self, body: dict[str, Any], timeout_seconds: float | None = None) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "reasoning": {"effort": self._effort},
            **body,
        }
        if self.model.startswith("anthropic/"):
            # Automatic prompt caching: OpenRouter moves the cache breakpoint forward as the
            # conversation grows, so each agent turn re-reads earlier turns at ~10% of the
            # input price. OpenAI models cache automatically without this.
            payload["cache_control"] = {"type": "ephemeral"}
        response = self._post_with_retries(payload, timeout_seconds)
        try:
            data = response.json()
        except ValueError as error:
            raise ModelError("OpenRouter returned a response that is not JSON") from error
        if not isinstance(data, dict):
            raise ModelError("OpenRouter returned an unexpected response")
        if "error" in data:  # errors can also arrive with a 200
            error = data["error"]
            message = error.get("message", error) if isinstance(error, dict) else error
            raise ModelError(f"OpenRouter error: {message}")
        if not data.get("choices"):
            raise ModelError("OpenRouter returned no choices")
        record_usage(_usage(data.get("usage")), provider=self.name, model=self.model)
        return data

    def _post_with_retries(
        self, payload: dict[str, Any], timeout_seconds: float | None
    ) -> httpx.Response:
        """Retries transient failures (rate limits, provider errors, and credit held by
        other in-flight requests) with exponential backoff, honouring Retry-After."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._http.post(
                    OPENROUTER_URL,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "X-OpenRouter-Title": APP_TITLE,
                    },
                    **({"timeout": timeout_seconds} if timeout_seconds else {}),
                )
            except httpx.HTTPError as error:
                if attempt == MAX_ATTEMPTS:
                    raise ModelError(f"Could not reach OpenRouter: {error}") from error
                self._sleep(_backoff(attempt, None))
                continue
            if response.status_code == 200:
                return response
            message = _error_message(response)
            if attempt == MAX_ATTEMPTS or not _is_transient(response.status_code, message):
                raise ModelError(f"OpenRouter returned HTTP {response.status_code}: {message}")
            self._sleep(_backoff(attempt, response.headers.get("Retry-After")))
        raise AssertionError("unreachable")

    def search_web(self, query: str, max_results: int) -> list[WebSearchResult]:
        """One web search through OpenRouter's built-in web search tool, returning the cited
        pages. Limits keep it cheap (about a cent): one search, Exa results, short snippets;
        without them a model searches repeatedly and reads whole pages."""
        data = self.post(
            {
                "max_tokens": 1500,
                "reasoning": {"effort": "low"},
                "messages": [
                    {
                        "role": "user",
                        "content": f"Search the web once for: {query}\n"
                        "Then list each result's title. Do not search more than once.",
                    }
                ],
                "tools": [
                    {
                        "type": "openrouter:web_search",
                        "parameters": {
                            "engine": "exa",
                            "max_results": max_results,
                            "max_total_results": max_results,
                            "max_characters": WEB_SNIPPET_CHARACTERS,
                        },
                    }
                ],
            }
        )
        results: dict[str, WebSearchResult] = {}
        for annotation in data["choices"][0]["message"].get("annotations") or []:
            citation = annotation.get("url_citation") or {}
            url = citation.get("url")
            if annotation.get("type") == "url_citation" and url and url not in results:
                results[url] = WebSearchResult(
                    url=url,
                    title=citation.get("title") or url,
                    snippet=citation.get("content") or None,
                )
        return list(results.values())

    def complete_json(self, system, user, schema, timeout_seconds) -> dict[str, Any]:
        data = self.post(
            {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
                # Route only to providers that honour the response format.
                "provider": {"require_parameters": True},
            },
            timeout_seconds=timeout_seconds,
        )
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ModelError("The model's answer was cut off")
        return _parse_json(choice["message"].get("content"))


def _usage(raw: Any) -> Usage:
    if not isinstance(raw, dict):
        return Usage()
    details = raw.get("prompt_tokens_details") or {}
    cost = raw.get("cost")
    return Usage(
        input_tokens=int(raw.get("prompt_tokens") or 0),
        output_tokens=int(raw.get("completion_tokens") or 0),
        cached_input_tokens=int(details.get("cached_tokens") or 0),
        cache_write_tokens=int(details.get("cache_write_tokens") or 0),
        cost_usd=float(cost) if isinstance(cost, int | float) else None,
    )


def _is_transient(status_code: int, message: str) -> bool:
    if status_code in RETRYABLE_STATUSES:
        return True
    # 402 usually means "out of credits" (permanent), but OpenRouter also returns it when
    # credit is only held by other requests still in flight.
    return status_code == 402 and "in-flight" in message


def _backoff(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(float(retry_after), MAX_BACKOFF_SECONDS)
        except ValueError:
            pass
    return min(BACKOFF_BASE_SECONDS * 2 ** (attempt - 1), MAX_BACKOFF_SECONDS)


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return response.text[:200]


def _parse_json(text: str | None) -> dict[str, Any]:
    if not text:
        raise ModelError("The model returned no text")
    text = text.strip()
    if text.startswith("```"):  # tolerate a fenced block from models without strict JSON
        text = text.strip("`").removeprefix("json").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ModelError("The model returned invalid JSON") from error
    if not isinstance(value, dict):
        raise ModelError("The model returned JSON that is not an object")
    return value


OPENROUTER_CREDITS_URL = "https://openrouter.ai/api/v1/credits"


class OpenRouterAccount:
    """Reads the account's credit balance (bought and spent so far, in dollars)."""

    def __init__(self, api_key: str, http_client: httpx.Client | None = None):
        self._api_key = api_key
        self._http = http_client or httpx.Client(timeout=15.0)

    def balance(self) -> AccountBalance:
        try:
            response = self._http.get(
                OPENROUTER_CREDITS_URL, headers={"Authorization": f"Bearer {self._api_key}"}
            )
        except httpx.HTTPError as error:
            raise ModelError(f"Could not reach OpenRouter: {error}") from error
        if response.status_code != 200:
            raise ModelError(
                f"OpenRouter returned HTTP {response.status_code}: {_error_message(response)}"
            )
        try:
            data = response.json()["data"]
            total, used = float(data["total_credits"]), float(data["total_usage"])
        except (ValueError, KeyError, TypeError) as error:
            raise ModelError("OpenRouter returned an unexpected credits response") from error
        return AccountBalance("openrouter", total, used, round(total - used, 6))
