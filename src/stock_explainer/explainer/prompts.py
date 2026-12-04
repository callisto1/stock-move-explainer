"""Prompt and tool schema for the orchestrator agent."""

import json
from datetime import timedelta

from stock_explainer.domain import EvidenceItem, MoveContext
from stock_explainer.llm import ToolSpec

SPECIALIST_TOOL_PREFIX = "consult_"

# Kept free of per-request data so it stays identical across calls (prompt-cache friendly).
SYSTEM_PROMPT = """\
You are an equity analyst explaining why a stock made a large one-day move.

Investigate three kinds of cause, in this order, using the tools you have:
1. Company: earnings, guidance, product launches, deals, lawsuits, management changes, \
analyst rating changes.
2. Industry: moves by competitors, suppliers or customers; sector-wide news.
3. Macro and political: interest-rate decisions, economic data, regulation, trade policy, \
geopolitics.

Guidance:
- Focus on news published on the move date and the one or two days before it. News released \
after the close shows up in the next day's move.
- The market and sector comparison tells you a lot: a stock that moved with its sector or \
the whole market points to an industry or macro cause; a stock that moved alone points to \
the company.
- Run several specific searches rather than one broad one.
- Specialist tools give informed opinions, not facts. Never rank a specialist's opinion \
above a primary source that says the same thing.
- Only cite evidence you were actually given: use its id (E1, E2, ...) or, for web search \
results, the exact URL.
- relevance_score is 0 to 1: how much this evidence explains the size and direction of the \
move. Include evidence that rules a cause out only if it helps the reader.
- If nothing convincing turns up, say so and use primary_driver "unclear". Do not guess.

When you are done, call submit_findings exactly once. Its summary is 2 to 4 plain \
sentences a reader can trust without opening the sources."""

SUBMIT_FINDINGS_TOOL = ToolSpec(
    name="submit_findings",
    description="Submit your explanation of the move. Call this exactly once, at the end.",
    parameters={
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "2 to 4 sentences explaining the move."},
            "primary_driver": {
                "type": "string",
                "enum": ["company", "industry", "macro", "unclear"],
            },
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "ref": {
                            "type": "string",
                            "description": "Evidence id (e.g. E3) or a web search result's URL.",
                        },
                        "category": {"type": "string", "enum": ["company", "industry", "macro"]},
                        "relevance_score": {"type": "number", "description": "0 to 1."},
                        "rationale": {
                            "type": "string",
                            "description": "One sentence: why this evidence matters for the move.",
                        },
                    },
                    "required": ["ref", "category", "relevance_score", "rationale"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["summary", "primary_driver", "evidence"],
        "additionalProperties": False,
    },
)


def move_brief(
    context: MoveContext, pushed: list[tuple[str, EvidenceItem]], tool_names: list[str]
) -> str:
    facts = {
        "ticker": context.company.ticker,
        "company": context.company.name,
        "sector": context.company.sector,
        "industry": context.company.industry,
        "date": context.move.date.isoformat(),
        "previous_close": round(context.move.previous_close, 2),
        "close": round(context.move.close, 2),
        "pct_change": round(context.move.pct_change, 2),
    }
    lines = ["Explain this move:", json.dumps(facts, indent=2)]
    if pushed:
        lines.append("\nEvidence already gathered:")
        lines.extend(
            f"- {evidence_id} [{item.source_type.value}, {item.source_name}] {item.title}: "
            f"{item.excerpt or ''}"
            for evidence_id, item in pushed
        )
    available = ", ".join(tool_names) if tool_names else "none"
    lines.append(f"\nResearch tools available: {available}.")
    search_from = (context.move.date - timedelta(days=3)).isoformat()
    search_to = (context.move.date + timedelta(days=1)).isoformat()
    lines.append(f"Suggested news date range: {search_from} to {search_to}.")
    specialists = [name for name in tool_names if name.startswith(SPECIALIST_TOOL_PREFIX)]
    if specialists:
        lines.append(
            "Specialist models cover this company: after your own searches, ask each of "
            f"them ({', '.join(specialists)}) one specific question about this move, and weigh "
            "their view against what the sources say."
        )
    return "\n".join(lines)
