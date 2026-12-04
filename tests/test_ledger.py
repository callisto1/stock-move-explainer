from stock_explainer.domain import Category, EvidenceItem, PrimaryDriver, SourceType
from stock_explainer.explainer.ledger import MAX_RANKED_EVIDENCE, EvidenceLedger, rank_findings


def item(uri: str) -> EvidenceItem:
    return EvidenceItem(SourceType.NEWS, "exa", uri, f"title {uri}")


def ledger_with(*uris: str) -> EvidenceLedger:
    ledger = EvidenceLedger()
    ledger.register([item(u) for u in uris])
    return ledger


def finding(ref: str, score: float, category: str = "company") -> dict:
    return {"ref": ref, "relevance_score": score, "category": category, "rationale": "r"}


def test_register_assigns_stable_ids_and_dedupes_by_uri():
    ledger = EvidenceLedger()

    assert ledger.register([item("a"), item("b")]) == ["E1", "E2"]
    assert ledger.register([item("b"), item("c")]) == ["E2", "E3"]
    assert len(ledger) == 3


def test_resolve_by_id_or_uri_and_rejects_unseen():
    ledger = ledger_with("https://a")

    assert ledger.resolve("E1").uri == "https://a"
    assert ledger.resolve(" https://a ").uri == "https://a"
    assert ledger.resolve("E9") is None
    assert ledger.resolve("https://made-up") is None


def test_evidence_is_ranked_by_score_not_by_list_order():
    ledger = ledger_with("a", "b", "c")
    findings = {
        "summary": "s",
        "primary_driver": "company",
        "evidence": [finding("E1", 0.2), finding("E2", 0.9), finding("E3", 0.5, "macro")],
    }

    explanation = rank_findings(findings, ledger, ["exa"])

    assert [(e.rank, e.item.uri) for e in explanation.evidence] == [(1, "b"), (2, "c"), (3, "a")]
    assert explanation.evidence[1].category is Category.MACRO


def test_equal_scores_keep_the_agents_order():
    ledger = ledger_with("a", "b")
    findings = {
        "summary": "s",
        "primary_driver": "macro",
        "evidence": [finding("E2", 0.5), finding("E1", 0.5)],
    }

    explanation = rank_findings(findings, ledger, [])

    assert [e.item.uri for e in explanation.evidence] == ["b", "a"]


def test_unknown_refs_and_bad_categories_are_dropped():
    ledger = ledger_with("a")
    findings = {
        "summary": "s",
        "primary_driver": "company",
        "evidence": [
            finding("https://hallucinated", 0.9),
            finding("E1", 0.8, "astrology"),
            finding("E1", 0.4),
        ],
    }

    explanation = rank_findings(findings, ledger, [])

    assert [(e.item.uri, e.relevance_score) for e in explanation.evidence] == [("a", 0.4)]


def test_duplicate_citations_keep_the_best_score():
    ledger = ledger_with("a")
    findings = {
        "summary": "s",
        "primary_driver": "company",
        "evidence": [finding("E1", 0.3), finding("a", 0.7)],
    }

    [only] = rank_findings(findings, ledger, []).evidence

    assert only.relevance_score == 0.7


def test_scores_are_clamped_to_zero_one():
    ledger = ledger_with("a", "b")
    findings = {
        "summary": "s",
        "primary_driver": "company",
        "evidence": [finding("E1", 7), finding("E2", -1)],
    }

    scores = [e.relevance_score for e in rank_findings(findings, ledger, []).evidence]

    assert scores == [1.0, 0.0]


def test_no_surviving_evidence_means_driver_is_unclear():
    findings = {"summary": "", "primary_driver": "company", "evidence": []}

    explanation = rank_findings(findings, EvidenceLedger(), [])

    assert explanation.primary_driver is PrimaryDriver.UNCLEAR
    assert explanation.summary == "No explanation was found."


def test_ranked_evidence_is_capped():
    uris = [f"u{i}" for i in range(MAX_RANKED_EVIDENCE + 5)]
    ledger = ledger_with(*uris)
    findings = {
        "summary": "s",
        "primary_driver": "company",
        "evidence": [finding(f"E{i + 1}", 0.5) for i in range(len(uris))],
    }

    assert len(rank_findings(findings, ledger, []).evidence) == MAX_RANKED_EVIDENCE
