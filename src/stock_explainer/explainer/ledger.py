"""Tracks every piece of evidence the agent has seen in one investigation, and turns the
agent's raw findings into a ranked explanation that only cites evidence it really saw."""

import logging
from typing import Any

from stock_explainer.domain import (
    Category,
    EvidenceItem,
    Explanation,
    PrimaryDriver,
    RankedEvidence,
)

logger = logging.getLogger(__name__)

MAX_RANKED_EVIDENCE = 10


class EvidenceLedger:
    def __init__(self):
        self._by_id: dict[str, EvidenceItem] = {}
        self._id_by_uri: dict[str, str] = {}

    def register(self, items: list[EvidenceItem]) -> list[str]:
        """Assigns short ids (E1, E2, ...) the agent can cite. Re-registering a URI returns
        its existing id."""
        ids = []
        for item in items:
            evidence_id = self._id_by_uri.get(item.uri)
            if evidence_id is None:
                evidence_id = f"E{len(self._by_id) + 1}"
                self._by_id[evidence_id] = item
                self._id_by_uri[item.uri] = evidence_id
            ids.append(evidence_id)
        return ids

    def resolve(self, ref: str) -> EvidenceItem | None:
        """Finds evidence by id or by exact URI. Anything else was not seen, so it is
        rejected: this is what stops the agent citing made-up articles."""
        ref = ref.strip()
        if ref.upper() in self._by_id:
            return self._by_id[ref.upper()]
        evidence_id = self._id_by_uri.get(ref)
        return self._by_id[evidence_id] if evidence_id else None

    def __len__(self) -> int:
        return len(self._by_id)


def rank_findings(
    findings: dict[str, Any], ledger: EvidenceLedger, sources_consulted: list[str]
) -> Explanation:
    """Validates the agent's findings and ranks evidence by relevance score.

    Ranking is done here rather than trusted from the model's list order. Unknown
    references and invalid categories are dropped; duplicates keep their best score.
    """
    best: dict[str, tuple[float, int, Category, str, EvidenceItem]] = {}
    for position, entry in enumerate(findings.get("evidence") or []):
        if not isinstance(entry, dict):
            continue
        item = ledger.resolve(str(entry.get("ref", "")))
        if item is None:
            logger.info("Dropping evidence with unknown ref %r", entry.get("ref"))
            continue
        try:
            category = Category(entry.get("category"))
        except ValueError:
            logger.info("Dropping evidence with invalid category %r", entry.get("category"))
            continue
        score = _clamp_score(entry.get("relevance_score"))
        rationale = str(entry.get("rationale") or "").strip()
        current = best.get(item.uri)
        if current is None or score > current[0]:
            best[item.uri] = (score, position, category, rationale, item)

    ordered = sorted(best.values(), key=lambda value: (-value[0], value[1]))
    ranked = [
        RankedEvidence(rank, score, category, rationale, item)
        for rank, (score, _, category, rationale, item) in enumerate(
            ordered[:MAX_RANKED_EVIDENCE], start=1
        )
    ]
    try:
        primary_driver = PrimaryDriver(findings.get("primary_driver"))
    except ValueError:
        primary_driver = PrimaryDriver.UNCLEAR
    if not ranked:
        primary_driver = PrimaryDriver.UNCLEAR

    return Explanation(
        summary=str(findings.get("summary") or "").strip() or "No explanation was found.",
        primary_driver=primary_driver,
        evidence=ranked,
        sources_consulted=sources_consulted,
    )


def _clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(min(max(score, 0.0), 1.0), 3)
