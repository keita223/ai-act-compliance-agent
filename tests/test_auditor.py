"""Tests for the auditor: batching, the evidence rule, and the LLM loop."""

import json

import pytest
from fakes import PROVIDER_A, FakeClient, factory_for

from ai_act_agent.auditor import (
    NOT_ASSESSED,
    BatchAssessment,
    ObligationAssessment,
    audit,
    enforce_evidence,
    make_batches,
)
from ai_act_agent.classifier import Classification
from ai_act_agent.researcher import Obligation, Research

FACTS = "We rank CVs automatically.\nEvery shortlist is reviewed by a recruiter."


def assessment(**changes) -> ObligationAssessment:
    values = {
        "reference": "Article 14",
        "applicability": "applies",
        "applicability_quote": None,
        "status": "met",
        "evidence_quote": "Every shortlist is reviewed by a recruiter",
        "requirement": "Human oversight.",
        "reasoning": "-",
        "question": None,
    }
    return ObligationAssessment(**{**values, **changes})


# --- make_batches ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("items", "size", "expected"),
    [
        ([], 6, []),
        ([1, 2, 3, 4], 2, [[1, 2], [3, 4]]),
        ([1, 2, 3, 4, 5], 2, [[1, 2], [3, 4], [5]]),
        ([1, 2], 6, [[1, 2]]),
    ],
)
def test_make_batches(items, size, expected) -> None:
    assert make_batches(items, size) == expected


# --- enforce_evidence -------------------------------------------------------------


def test_real_quote_is_kept_even_with_other_case_and_spaces() -> None:
    checked = enforce_evidence(
        assessment(evidence_quote="every  shortlist is REVIEWED by a recruiter"), FACTS
    )
    assert checked.status == "met"


def test_invented_quote_becomes_unknown() -> None:
    checked = enforce_evidence(
        assessment(evidence_quote="A human approves each decision"), FACTS
    )
    assert checked.status == "unknown"
    assert checked.evidence_quote is None
    assert checked.question  # a question to ask instead


def test_gap_without_quote_becomes_unknown() -> None:
    checked = enforce_evidence(assessment(status="gap", evidence_quote=None), FACTS)
    assert checked.status == "unknown"


def test_unknown_is_left_unchanged() -> None:
    original = assessment(status="unknown", evidence_quote=None, question="Logs?")
    assert enforce_evidence(original, FACTS) == original


def test_not_applicable_has_no_status() -> None:
    checked = enforce_evidence(
        assessment(applicability="not_applicable", status="gap"), FACTS
    )
    assert checked.status is None


# --- audit() ----------------------------------------------------------------------


def make_research(count: int) -> Research:
    obligations = [
        Obligation(f"Article {n}", "base", f"text of article {n}", None)
        for n in range(1, count + 1)
    ]
    return Research(obligations=obligations, queries=[], attempts=[])


def batch_answer(references: list[str]) -> str:
    """JSON the fake LLM returns: 'unknown' for each reference given."""
    items = [
        assessment(reference=ref, status="unknown", evidence_quote=None)
        for ref in references
    ]
    return BatchAssessment(assessments=items).model_dump_json()


CLASSIFICATION = Classification("high_risk", False, None, [])


def test_audit_calls_once_per_batch_and_keeps_order(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    research = make_research(8)
    first = [f"Article {n}" for n in range(1, 7)]
    # Second batch: the model answers in another order.
    clients = {
        "a": FakeClient(batch_answer(first), batch_answer(["Article 8", "Article 7"]))
    }

    result = audit(
        FACTS,
        CLASSIFICATION,
        research,
        "provider",
        batch_size=6,
        providers=[PROVIDER_A],
        client_factory=factory_for(clients),
    )

    assert len(clients["a"].calls) == 2  # 8 obligations, batches of 6
    assert [a.reference for a in result.assessments] == [
        o.reference for o in research.obligations
    ]
    second_prompt = clients["a"].calls[1]["messages"][1]["content"]
    assert "### Article 7" in second_prompt and "### Article 1\n" not in second_prompt


def test_forgotten_and_invented_references(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    research = make_research(3)
    # The model forgets Article 2 and invents Article 99.
    clients = {"a": FakeClient(batch_answer(["Article 1", "Article 3", "Article 99"]))}

    result = audit(
        FACTS,
        CLASSIFICATION,
        research,
        "provider",
        providers=[PROVIDER_A],
        client_factory=factory_for(clients),
    )

    refs = [a.reference for a in result.assessments]
    assert refs == ["Article 1", "Article 2", "Article 3"]  # no Article 99
    assert result.assessments[1].requirement == NOT_ASSESSED
    assert result.assessments[1].status == "unknown"


def test_measures_are_sent_and_used_as_evidence(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    answer = BatchAssessment(
        assessments=[
            assessment(reference="Article 1", evidence_quote="logs kept 1 year")
        ]
    )
    clients = {"a": FakeClient(answer.model_dump_json())}

    result = audit(
        "We rank CVs.",
        CLASSIFICATION,
        make_research(1),
        "provider",
        measures="All logs kept 1 year.",
        providers=[PROVIDER_A],
        client_factory=factory_for(clients),
    )

    assert result.assessments[0].status == "met"  # quote found in the measures
    sent = json.dumps(clients["a"].calls[0]["messages"])
    assert "All logs kept 1 year." in sent


def test_paragraph_assessments_belong_to_their_article(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    research = Research(
        obligations=[
            Obligation("Article 26", "base", "text of article 26", None),
            Obligation("Article 4", "base", "text of article 4", None),
        ],
        queries=[],
        attempts=[],
    )
    answer = BatchAssessment(
        assessments=[
            assessment(reference="Article 4", status="unknown", evidence_quote=None),
            assessment(reference="Article 26(2)"),  # met, quote in FACTS
            assessment(
                reference="Article 26(11)", status="unknown", evidence_quote=None
            ),
        ]
    )
    clients = {"a": FakeClient(answer.model_dump_json())}

    result = audit(
        FACTS,
        CLASSIFICATION,
        research,
        "deployer",
        providers=[PROVIDER_A],
        client_factory=factory_for(clients),
    )

    refs = [a.reference for a in result.assessments]
    assert refs == ["Article 26(2)", "Article 26(11)", "Article 4"]  # research order


@pytest.mark.parametrize("written", ["null", "None", "not_applicable", "N/A", ""])
def test_status_written_as_text_means_no_status(written) -> None:
    parsed = ObligationAssessment.model_validate(
        {**assessment(applicability="not_applicable").model_dump(), "status": written}
    )
    assert parsed.status is None
