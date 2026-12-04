"""Searchable signal: specialist models the orchestrator can consult.

A specialist is any model behind the `ModelProvider` interface with its own system
prompt (for example a model fine-tuned on one market). It returns an *assessment*, stored
as `model_analysis` evidence so a reader can always tell a model's opinion from a primary
source.

Safeguards:
* Specialists cannot call tools, the orchestrator or each other (depth is one).
* URLs a specialist cites are kept as metadata on its assessment, never promoted to news
  evidence, because they were not retrieved and may be wrong.
* A failing specialist raises; the agent loop reports it as a tool error and carries on.
"""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from stock_explainer.domain import EvidenceItem, MoveContext, SourceType
from stock_explainer.llm import ModelProvider, ToolSpec
from stock_explainer.signals.base import AgentTool, SignalSource

SPECIALIST_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "assessment": {"type": "string"},
        "likely_drivers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": ["company", "industry", "macro"]},
                    "claim": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["category", "claim", "confidence"],
                "additionalProperties": False,
            },
        },
        "cited_sources": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "url": {"type": "string"}},
                "required": ["title", "url"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["assessment", "likely_drivers", "cited_sources"],
    "additionalProperties": False,
}

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


class SpecialistConfigError(Exception):
    pass


@dataclass(frozen=True)
class SpecialistConfig:
    name: str
    description: str
    system_prompt: str
    provider: str | None = None  # None: same provider as the orchestrator
    model: str | None = None  # None: same model as the orchestrator
    sectors: list[str] = field(default_factory=list)
    tickers: list[str] = field(default_factory=list)

    def applies_to(self, context: MoveContext) -> bool:
        if not self.sectors and not self.tickers:
            return True
        return context.company.ticker in self.tickers or context.company.sector in self.sectors


class SpecialistSource(SignalSource):
    def __init__(self, config: SpecialistConfig, client: ModelProvider, timeout_seconds: float):
        self.config = config
        self.name = f"specialist:{config.name}"
        self._client = client
        self._timeout_seconds = timeout_seconds

    def tools(self, context: MoveContext) -> list[AgentTool]:
        if not self.config.applies_to(context):
            return []
        return [
            AgentTool(
                spec=ToolSpec(
                    name=f"consult_{self.config.name}",
                    description=(
                        f"Ask a specialist model for its assessment. {self.config.description} "
                        "Its answer is an informed opinion, not a primary source."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": "What you want the specialist's view on.",
                            }
                        },
                        "required": ["question"],
                        "additionalProperties": False,
                    },
                ),
                handler=lambda tool_input: self.consult(context, tool_input),
            )
        ]

    def consult(self, context: MoveContext, tool_input: dict[str, Any]) -> list[EvidenceItem]:
        question = str(tool_input.get("question", "")).strip()
        answer = self._client.complete_json(
            system=self.config.system_prompt,
            user=_specialist_prompt(context, question),
            schema=SPECIALIST_OUTPUT_SCHEMA,
            timeout_seconds=self._timeout_seconds,
        )
        drivers = answer.get("likely_drivers", [])
        excerpt = answer.get("assessment", "")
        if drivers:
            excerpt += " Likely drivers: " + "; ".join(
                f"[{d['category']}, {d['confidence']:.2f}] {d['claim']}" for d in drivers
            )
        ticker, day = context.company.ticker, context.move.date.isoformat()
        question_hash = hashlib.sha256(question.encode()).hexdigest()[:8]
        return [
            EvidenceItem(
                source_type=SourceType.MODEL_ANALYSIS,
                source_name=self.config.name,
                uri=f"specialist://{self.config.name}/{ticker}/{day}/{question_hash}",
                title=f"{self.config.name} assessment of {ticker} on {day}",
                published_at=None,
                excerpt=excerpt,
                metadata={
                    "question": question,
                    "model": self._client.model,
                    "likely_drivers": drivers,
                    "unverified_cited_sources": answer.get("cited_sources", []),
                },
            )
        ]


def _specialist_prompt(context: MoveContext, question: str) -> str:
    facts = {
        "ticker": context.company.ticker,
        "company": context.company.name,
        "sector": context.company.sector,
        "industry": context.company.industry,
        "date": context.move.date.isoformat(),
        "pct_change": round(context.move.pct_change, 2),
        "market_pct_change": context.market_pct_change,
        "sector_etf": context.sector_etf,
        "sector_pct_change": context.sector_pct_change,
    }
    return (
        f"Move under investigation:\n{json.dumps(facts, indent=2)}\n\n"
        f"Question from the lead analyst: {question}\n\n"
        "Give your assessment. Only cite sources you are confident exist; "
        "say plainly when you are unsure."
    )


def load_specialist_configs(path: Path) -> list[SpecialistConfig]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text()) or []
    if not isinstance(raw, list):
        raise SpecialistConfigError(f"{path}: expected a list of specialists")
    configs = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise SpecialistConfigError(f"{path}: each specialist must be a mapping")
        name = entry.get("name", "")
        if not _NAME_PATTERN.match(name):
            raise SpecialistConfigError(f"{path}: invalid specialist name {name!r}")
        prompt = entry.get("system_prompt")
        prompt_file = entry.get("system_prompt_file")
        if prompt_file:
            prompt = (path.parent / prompt_file).read_text()
        if not prompt or not entry.get("description"):
            raise SpecialistConfigError(f"{path}: {name} needs a description and a system prompt")
        applies_to = entry.get("applies_to") or {}
        configs.append(
            SpecialistConfig(
                name=name,
                description=entry["description"],
                system_prompt=prompt,
                provider=entry.get("provider"),
                model=entry.get("model"),
                sectors=list(applies_to.get("sectors", [])),
                tickers=[t.upper() for t in applies_to.get("tickers", [])],
            )
        )
    return configs


ProviderFactory = Callable[[str | None, str | None], ModelProvider]


def build_specialist_sources(
    path: Path, timeout_seconds: float, make_provider: ProviderFactory
) -> list[SpecialistSource]:
    """`make_provider(provider, model)` builds a model provider; None means "same as the
    orchestrator"."""
    return [
        SpecialistSource(config, make_provider(config.provider, config.model), timeout_seconds)
        for config in load_specialist_configs(path)
    ]
