"""In-memory stand-ins for external services (price data, Claude, search APIs)."""

from datetime import date
from types import SimpleNamespace

from stock_explainer.domain import (
    Category,
    CompanyProfile,
    EvidenceItem,
    Explanation,
    MoveContext,
    PriceBar,
    PrimaryDriver,
    RankedEvidence,
)


class FakePriceProvider:
    def __init__(self):
        self._bars: dict[str, list[PriceBar]] = {}
        self._profiles: dict[str, CompanyProfile] = {}
        self.calls: list[tuple[str, date, date]] = []
        self.profile_calls: list[str] = []

    def add(self, ticker: str, bars: list[PriceBar], profile: CompanyProfile | None = None):
        self._bars[ticker] = sorted(bars, key=lambda b: b.date)
        if profile:
            self._profiles[ticker] = profile

    def fetch_daily_bars(self, ticker: str, start: date, end: date) -> list[PriceBar]:
        self.calls.append((ticker, start, end))
        return [b for b in self._bars.get(ticker, []) if start <= b.date <= end]

    def fetch_profile(self, ticker: str) -> CompanyProfile | None:
        self.profile_calls.append(ticker)
        if ticker in self._profiles:
            return self._profiles[ticker]
        if ticker in self._bars:
            return CompanyProfile(ticker, ticker, None, None)
        return None


class FakeModelClient:
    """Stands in for a specialist model; returns a canned JSON answer."""

    name = "fake"
    model = "fake-specialist"
    supports_server_tools = False

    def __init__(self, answer: dict, error: Exception | None = None):
        self._answer = answer
        self._error = error
        self.prompts: list[dict] = []

    def complete_json(self, system: str, user: str, schema: dict, timeout_seconds: float) -> dict:
        self.prompts.append({"system": system, "user": user})
        if self._error:
            raise self._error
        return self._answer


# --- Anthropic Messages API stand-in ---------------------------------------------------


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def tool_use(name: str, tool_input: dict, id: str = "toolu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=id)


def server_tool_result(tool_name: str, results: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(type=f"{tool_name}_tool_result", content=results)


def response(stop_reason: str, *content) -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, content=list(content))


class FakeAnthropic:
    """Replays scripted responses and records each request's arguments."""

    def __init__(self, responses: list):
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.beta = self
        self.messages = self

    def queue(self, *responses) -> None:
        self._responses.extend(responses)

    def with_options(self, **kwargs):
        return self

    def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self._responses:
            raise AssertionError("FakeAnthropic ran out of scripted responses")
        return self._responses.pop(0)


class FakeExplainer:
    """Stands in for the orchestrator agent."""

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.explanation = Explanation("Earnings beat.", PrimaryDriver.COMPANY, [], ["fake"])
        self.contexts: list[MoveContext] = []

    def explain(self, context: MoveContext) -> Explanation:
        self.contexts.append(context)
        if self.error:
            raise self.error
        return self.explanation

    @staticmethod
    def ranked(item: EvidenceItem, rank: int = 1, score: float = 0.9) -> RankedEvidence:
        return RankedEvidence(rank, score, Category.COMPANY, "why", item)


# --- Provider-neutral model stand-in ---------------------------------------------------


class FakeConversation:
    def __init__(self, provider: "FakeProvider", system, messages, tools, server_tools):
        self.provider = provider
        self.system = system
        self.messages: list = list(messages)
        self.tools = tools
        self.server_tools = server_tools

    def step(self):
        self.provider.snapshots.append(list(self.messages))
        if not self.provider.turns:
            raise AssertionError("FakeProvider ran out of scripted turns")
        turn = self.provider.turns.pop(0)
        self.messages.append(("assistant", turn))
        return turn

    def add_tool_results(self, results):
        self.messages.append(("tool_results", results))

    def add_user_message(self, text):
        self.messages.append(("user", text))


class FakeProvider:
    """Replays scripted AssistantTurns; records each conversation and what it saw per step."""

    name = "fake"
    model = "fake-model"

    def __init__(self, turns=(), supports_server_tools: bool = False):
        self.turns = list(turns)
        self.supports_server_tools = supports_server_tools
        self.conversations: list[FakeConversation] = []
        self.snapshots: list[list] = []

    def queue(self, *turns) -> None:
        self.turns.extend(turns)

    def start(self, system, messages, tools, server_tools=None):
        conversation = FakeConversation(self, system, messages, tools, server_tools or [])
        self.conversations.append(conversation)
        return conversation

    def complete_json(self, system, user, schema, timeout_seconds):
        raise NotImplementedError
