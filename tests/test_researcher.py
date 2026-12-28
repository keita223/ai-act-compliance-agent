"""Tests for the researcher: base table (no LLM) and merge with search results."""

import json

import pytest
from fakes import PROVIDER_A, FakeClient, factory_for

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.classifier import Classification
from ai_act_agent.references import build_reference_texts
from ai_act_agent.researcher import base_references, research


def make_classification(level: str, transparency: bool = False) -> Classification:
    # The checks are not used by the researcher, only the decision.
    return Classification(
        risk_level=level,
        transparency_obligations=transparency,
        checks=None,
        attempts=[],
    )


@pytest.fixture(scope="module")
def texts():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    return build_reference_texts(chunks)


# --- Base table ---------------------------------------------------------------


def test_high_risk_provider_vs_deployer() -> None:
    provider = base_references(make_classification("high_risk"), "provider")
    deployer = base_references(make_classification("high_risk"), "deployer")

    assert "Article 9" in provider and "Article 26" not in provider
    assert "Article 26" in deployer and "Article 9" not in deployer


def test_both_roles_is_the_union_without_duplicates() -> None:
    both = base_references(make_classification("high_risk"), "both")

    assert {"Article 9", "Article 16", "Article 26", "Article 4"} <= set(both)
    assert len(both) == len(set(both))


def test_transparency_adds_article_50_to_high_risk() -> None:
    refs = base_references(make_classification("high_risk", transparency=True), "both")
    assert "Article 50" in refs


def test_article_50_not_duplicated_for_limited_risk() -> None:
    refs = base_references(
        make_classification("limited_risk", transparency=True), "both"
    )
    assert refs.count("Article 50") == 1


@pytest.mark.parametrize("level", ["out_of_scope", "needs_more_information"])
def test_no_base_when_out_of_scope_or_unknown(level: str) -> None:
    assert base_references(make_classification(level), "both") == []


def test_every_base_reference_exists_in_the_text(texts) -> None:
    for level in ["high_risk", "prohibited", "limited_risk", "minimal_risk"]:
        for ref in base_references(make_classification(level, True), "both"):
            assert ref in texts, ref


# --- research(): merge base + search --------------------------------------------


def hit(reference: str, score: float) -> dict:
    return {
        "id": reference,
        "reference": reference,
        "text": f"text of {reference}",
        "score": score,
    }


def test_research_merges_base_and_search(texts, monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    clients = {"a": FakeClient('{"queries": ["q1", "q2"]}')}
    results = {
        "Ranks CVs.": [hit("Article 73(1)", 0.80)],  # the description itself
        "q1": [hit("Article 26(7)", 0.9), hit("Article 86(1)", 0.8)],
        "q2": [hit("Article 86(1)", 0.85), hit("Article 73(1)", 0.7)],
    }

    out = research(
        "Ranks CVs.",
        make_classification("high_risk"),
        "deployer",
        texts,
        search_fn=lambda query: results[query],
        providers=[PROVIDER_A],
        client_factory=factory_for(clients),
    )

    refs = [o.reference for o in out.obligations]
    sources = [o.source for o in out.obligations]
    assert out.queries == ["Ranks CVs.", "q1", "q2"]  # description kept as a query
    assert refs[:3] == ["Article 25", "Article 26", "Article 4"]  # base first
    assert sources[:3] == ["base"] * 3
    assert "Article 26(7)" not in refs  # covered by the whole Article 26
    # Article 73(1): rank 1 + rank 2 -> best fused score; Article 86(1):
    # rank 2 + rank 1 -> same votes, but seen later.
    assert refs[3:] == ["Article 73(1)", "Article 86(1)"]
    assert refs.count("Article 86(1)") == 1  # found twice, kept once
    assert len(out.attempts) == 1


def test_research_skips_classification_criteria(texts, monkeypatch) -> None:
    # Annex III lists use cases (used by the classifier): it imposes no duty.
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    clients = {"a": FakeClient('{"queries": ["q1"]}')}
    results = {
        "Ranks CVs.": [hit("Annex III, point 4", 0.9), hit("Article 3(52)", 0.8)],
        "q1": [hit("Article 86(1)", 0.85)],
    }

    out = research(
        "Ranks CVs.",
        make_classification("high_risk"),
        "deployer",
        texts,
        search_fn=lambda query: results[query],
        providers=[PROVIDER_A],
        client_factory=factory_for(clients),
    )

    found = [o.reference for o in out.obligations if o.source == "search"]
    assert found == ["Article 86(1)"]


def test_no_llm_call_when_more_information_is_needed(texts, monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    clients = {"a": FakeClient('{"queries": ["q"]}')}

    out = research(
        "An AI for HR.",
        make_classification("needs_more_information"),
        "both",
        texts,
        search_fn=lambda query: pytest.fail("search should not run"),
        providers=[PROVIDER_A],
        client_factory=factory_for(clients),
    )

    assert out.obligations == []
    assert clients["a"].calls == []
