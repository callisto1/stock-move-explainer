"""The orchestrator agent: investigates one move with the enabled signal sources and
submits structured findings, which are then ranked in code."""

import json
import logging
from typing import Any

from stock_explainer.domain import EvidenceItem, Explanation, MoveContext
from stock_explainer.explainer.ledger import EvidenceLedger, rank_findings
from stock_explainer.explainer.prompts import SUBMIT_FINDINGS_TOOL, SYSTEM_PROMPT, move_brief
from stock_explainer.llm import ModelProvider, StopReason, ToolCall, ToolResult
from stock_explainer.signals.base import AgentTool, SignalSource

logger = logging.getLogger(__name__)

NUDGE = (
    "You have not called submit_findings yet. Call it now with your best explanation; "
    "use primary_driver 'unclear' if the evidence is thin."
)
TOOL_RESULT_EXCERPT_CHARS = 600


class ExplanationError(Exception):
    pass


class ExplainerAgent:
    def __init__(self, provider: ModelProvider, max_turns: int, sources: list[SignalSource]):
        self._provider = provider
        self._max_turns = max_turns
        self._sources = sources

    @property
    def sources(self) -> list[SignalSource]:
        return list(self._sources)

    def explain(self, context: MoveContext) -> Explanation:
        ledger = EvidenceLedger()
        consulted: list[str] = []

        pushed: list[tuple[str, EvidenceItem]] = []
        for source in self._sources:
            try:
                items = source.collect(context)
            except Exception:
                logger.warning("Signal source %s failed to collect", source.name, exc_info=True)
                continue
            if items:
                _note(consulted, source.name)
                pushed.extend(zip(ledger.register(items), items, strict=True))

        tools = self._available_tools(context)
        conversation = self._provider.start(
            system=SYSTEM_PROMPT,
            messages=[("user", move_brief(context, pushed, list(tools)))],
            tools=[tool.spec for _, tool in tools.values() if tool.spec] + [SUBMIT_FINDINGS_TOOL],
            server_tools=[
                tool.server_definition for _, tool in tools.values() if tool.server_definition
            ],
        )

        for _ in range(self._max_turns):
            turn = conversation.step()
            if turn.stop is StopReason.REFUSAL:
                raise ExplanationError("The model declined to investigate this move")
            self._register_server_results(turn.server_tool_results, tools, ledger, consulted)

            submission = next(
                (c for c in turn.tool_calls if c.name == SUBMIT_FINDINGS_TOOL.name), None
            )
            if submission is not None:
                problem = _submission_problem(submission.arguments)
                if problem is None:
                    return rank_findings(submission.arguments, ledger, consulted)
                # A truncated or malformed submission must not be stored as an answer.
                conversation.add_tool_results(
                    [ToolResult(submission.id, problem, is_error=True)]
                    + [
                        ToolResult(c.id, "Not run: submit_findings was invalid.", is_error=True)
                        for c in turn.tool_calls
                        if c is not submission
                    ]
                )
                continue
            if turn.stop is StopReason.PAUSED:
                continue  # a provider-run tool is still working
            if not turn.tool_calls:
                conversation.add_user_message(NUDGE)
                continue
            conversation.add_tool_results(
                [self._run_tool(call, tools, ledger, consulted) for call in turn.tool_calls]
            )

        raise ExplanationError(f"The agent did not submit findings within {self._max_turns} turns")

    def _available_tools(self, context: MoveContext) -> dict[str, tuple[str, AgentTool]]:
        tools: dict[str, tuple[str, AgentTool]] = {}
        for source in self._sources:
            for tool in source.tools(context):
                if tool.server_definition and not self._provider.supports_server_tools:
                    logger.warning(
                        "Provider %s cannot run %s; skipping", self._provider.name, tool.name
                    )
                    continue
                tools[tool.name] = (source.name, tool)
        return tools

    @staticmethod
    def _register_server_results(
        results: list[tuple[str, Any]],
        tools: dict[str, tuple[str, AgentTool]],
        ledger: EvidenceLedger,
        consulted: list[str],
    ) -> None:
        for tool_name, block in results:
            source_name, tool = tools.get(tool_name, (None, None))
            if tool is None or tool.parse_server_result is None:
                continue
            items = tool.parse_server_result(block)
            if items:
                ledger.register(items)
                _note(consulted, source_name)

    @staticmethod
    def _run_tool(
        call: ToolCall,
        tools: dict[str, tuple[str, AgentTool]],
        ledger: EvidenceLedger,
        consulted: list[str],
    ) -> ToolResult:
        entry = tools.get(call.name)
        if entry is None or entry[1].handler is None:
            return ToolResult(call.id, f"Unknown tool '{call.name}'", is_error=True)
        source_name, tool = entry
        try:
            items = tool.handler(call.arguments)
        except Exception as error:
            logger.warning("Tool %s failed", call.name, exc_info=True)
            return ToolResult(call.id, f"{type(error).__name__}: {error}", is_error=True)
        _note(consulted, source_name)
        ids = ledger.register(items)
        return ToolResult(
            call.id, _format_evidence(list(zip(ids, items, strict=True))) or "No results."
        )


def _submission_problem(arguments: Any) -> str | None:
    if not isinstance(arguments, dict):
        return "submit_findings arguments must be a JSON object. Call it again."
    if not str(arguments.get("summary") or "").strip():
        return "submit_findings needs a non-empty summary. Call it again, keeping it short."
    if not isinstance(arguments.get("evidence"), list):
        return "submit_findings needs an evidence list (it may be empty)."
    return None


def _note(consulted: list[str], source_name: str) -> None:
    if source_name not in consulted:
        consulted.append(source_name)


def _format_evidence(entries: list[tuple[str, EvidenceItem]]) -> str:
    return "\n\n".join(
        json.dumps(
            {
                "id": evidence_id,
                "type": item.source_type.value,
                "source": item.source_name,
                "title": item.title,
                "published": item.published_at,
                "url": item.uri,
                "excerpt": (item.excerpt or "")[:TOOL_RESULT_EXCERPT_CHARS] or None,
            },
            ensure_ascii=False,
        )
        for evidence_id, item in entries
    )
