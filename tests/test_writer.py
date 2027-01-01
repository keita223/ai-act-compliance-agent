"""Tests for the writer: sorting, the reference guard, degradation, Markdown."""

import json

import pytest
from fakes import PROVIDER_A, FakeClient, factory_for, status_error

from ai_act_agent.auditor import Audit, ObligationAssessment
from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.classifier import TEXT_VERSION, Classification
from ai_act_agent.disclaimer import LEGAL_DISCLAIMER
from ai_act_agent.references import build_reference_texts
from ai_act_agent.writer import (
    GENERIC_ACTION,
    GENERIC_SUMMARY,
    NO_GAP_SUMMARY,
    NONE,
    Recommendation,
    WriterOutput,
    escape_cell,
    keep_valid_recommendations,
    render_markdown,
    split_assessments,
    write_report,
)

# The real consolidated Act: the writer checks legal quotes against it.
TEXTS = build_reference_texts(json.loads(CHUNKS_FILE.read_text(encoding="utf-8")))
CLASSIFICATION = Classification("high_risk", False, None, [])


def assessment(reference: str, **changes) -> ObligationAssessment:
    values = {
        "reference": reference,
        "applicability": "applies",
        "applicability_quote": None,
        "status": "unknown",
        "evidence_quote": None,
        "requirement": f"What {reference} requires.",
        "reasoning": "-",
        "question": None,
    }
    return ObligationAssessment(**{**values, **changes})


GAP = assessment(
    "Article 26(11)",
    status="gap",
    evidence_quote="Candidates are not told that an AI tool is used.",
)
MET = assessment(
    "Article 26(2)",
    status="met",
    evidence_quote="Recruiters review every shortlist.",
)
UNKNOWN = assessment("Article 26(6)", question="Are logs kept for six months?")
EXCLUDED = assessment(
    "Article 17",
    applicability="not_applicable",
    # A real sentence of Article 17(1), so the citation guardrail keeps it.
    applicability_quote="Providers of high-risk AI systems shall put a quality "
    "management system in place",
    status=None,
    reasoning="The user is a deployer.",
)


def make_audit(*assessments: ObligationAssessment) -> Audit:
    return Audit(assessments=list(assessments), attempts=[])


def answer(*recommendations: tuple[str, str], summary: str = "Two gaps.") -> str:
    output = WriterOutput(
        summary=summary,
        recommendations=[
            Recommendation(reference=r, action=a) for r, a in recommendations
        ],
    )
    return output.model_dump_json()


# --- split_assessments ------------------------------------------------------------


def test_split_keeps_order_and_all_keys() -> None:
    second_gap = assessment("Article 26(1)", status="gap", evidence_quote="x")
    groups = split_assessments([GAP, MET, UNKNOWN, EXCLUDED, second_gap])

    assert [a.reference for a in groups["gap"]] == ["Article 26(11)", "Article 26(1)"]
    assert groups["met"] == [MET]
    assert groups["unknown"] == [UNKNOWN]
    assert groups["not_applicable"] == [EXCLUDED]


def test_split_empty_audit_has_every_key() -> None:
    assert split_assessments([]) == {
        "gap": [],
        "unknown": [],
        "met": [],
        "not_applicable": [],
    }


def test_applicability_decides_before_status() -> None:
    # A built-by-hand inconsistency: not applicable, yet "gap".
    odd = assessment("Article 27", applicability="not_applicable", status="gap")
    groups = split_assessments([odd])
    assert groups["not_applicable"] == [odd]
    assert groups["gap"] == []


def test_uncertain_applicability_goes_to_questions() -> None:
    uncertain = assessment("Article 27(1)", applicability="uncertain", status=None)
    assert split_assessments([uncertain])["unknown"] == [uncertain]


# --- keep_valid_recommendations ---------------------------------------------------


def test_guard_drops_invented_duplicate_and_empty_actions() -> None:
    output = WriterOutput.model_validate_json(
        answer(
            ("Article 26(11)", "Tell candidates."),
            ("Article 29", "Invented article."),
            ("Article 26(11)", "Second action, ignored."),
            ("Article 26(1)", "   "),
        )
    )
    kept = keep_valid_recommendations(output, ["Article 26(11)", "Article 26(1)"])
    assert kept == {"Article 26(11)": "Tell candidates."}


# --- write_report -----------------------------------------------------------------


def run(monkeypatch, client: FakeClient, audit: Audit):
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    return write_report(
        "We rank CVs.",
        CLASSIFICATION,
        audit,
        "deployer",
        TEXTS,
        providers=[PROVIDER_A],
        client_factory=factory_for({"a": client}),
    )


def test_report_uses_llm_actions_and_code_facts(monkeypatch) -> None:
    client = FakeClient(answer(("Article 26(11)", "Add a notice to the job ad.")))
    writing = run(monkeypatch, client, make_audit(GAP, MET, UNKNOWN, EXCLUDED))
    report = writing.report

    assert len(client.calls) == 1
    assert report.risk_level == "high_risk" and report.role == "deployer"
    assert report.summary == "Two gaps."
    [action] = report.actions
    assert action.action == "Add a notice to the job ad."
    assert action.action_source == "llm"
    assert action.evidence_quote == GAP.evidence_quote  # copied by code
    assert report.covered[0].evidence_quote == MET.evidence_quote
    assert report.questions[0].question == "Are logs kept for six months?"
    assert report.not_applicable[0].condition_quote == EXCLUDED.applicability_quote
    assert report.disclaimer == LEGAL_DISCLAIMER and report.text_version == TEXT_VERSION


def test_gap_without_valid_recommendation_gets_generic_action(monkeypatch) -> None:
    client = FakeClient(answer(("Article 29", "Invented.")))
    report = run(monkeypatch, client, make_audit(GAP)).report

    assert report.actions[0].action == GENERIC_ACTION
    assert report.actions[0].action_source == "generic"


def test_no_gap_means_no_llm_call(monkeypatch) -> None:
    client = FakeClient(AssertionError("the LLM must not be called"))
    writing = run(monkeypatch, client, make_audit(MET, UNKNOWN))

    assert client.calls == []
    assert writing.attempts == []
    assert writing.report.summary == NO_GAP_SUMMARY


@pytest.mark.parametrize("failure", [status_error(429), "this is not JSON"])
def test_llm_failure_still_gives_a_full_report(monkeypatch, failure) -> None:
    report = run(monkeypatch, FakeClient(failure), make_audit(GAP, MET)).report

    assert report.summary == GENERIC_SUMMARY
    assert report.actions[0].action == GENERIC_ACTION
    assert report.covered[0].reference == "Article 26(2)"


def test_unknown_without_question_gets_a_default_one(monkeypatch) -> None:
    report = run(
        monkeypatch,
        FakeClient("{}"),
        make_audit(UNKNOWN.model_copy(update={"question": None})),
    ).report
    assert "Article 26(6)" in report.questions[0].question


# --- Markdown ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a | b", "a \\| b"),
        ("line one\nline two", "line one line two"),
        (None, "—"),
        ("", "—"),
    ],
)
def test_escape_cell(text, expected) -> None:
    assert escape_cell(text) == expected


def test_markdown_has_sections_disclaimer_and_escaped_quotes(monkeypatch) -> None:
    gap = GAP.model_copy(update={"evidence_quote": "Score | rank only"})
    client = FakeClient(answer(("Article 26(11)", "Inform candidates.")))
    markdown = render_markdown(
        run(monkeypatch, client, make_audit(gap, EXCLUDED)).report
    )

    titles = [
        "## Summary",
        "## Action plan",
        "## Questions to clarify",
        "## Already covered",
        "## Not applicable",
    ]
    positions = [markdown.index(title) for title in titles]
    assert positions == sorted(positions)
    assert "Score \\| rank only" in markdown
    assert LEGAL_DISCLAIMER in markdown and TEXT_VERSION in markdown
    assert f"## Questions to clarify\n\n{NONE}" in markdown
    assert "**Risk level:** high risk" in markdown
    assert "1 gap(s) to close, 0 question(s)" in markdown


# --- classifier questions (short path of the pipeline) ----------------------------


def test_classifier_questions_come_first(monkeypatch) -> None:
    from test_classifier import make_checks

    checks = make_checks(annex_iii_use_case="uncertain").model_copy(
        update={"missing_information": ["Is it used for hiring?", "  "]}
    )
    unclear = Classification("needs_more_information", False, checks, [])
    client = FakeClient(AssertionError("no gap, no call"))
    monkeypatch.setenv("TEST_KEY_A", "key-a")

    report = write_report(
        "A tool.",
        unclear,
        make_audit(UNKNOWN),
        "deployer",
        TEXTS,
        providers=[PROVIDER_A],
        client_factory=factory_for({"a": client}),
    ).report

    assert [q.reference for q in report.questions] == [
        "Classification",
        "Article 26(6)",
    ]
    assert report.questions[0].question == "Is it used for hiring?"  # blank dropped


# --- citation guardrail -----------------------------------------------------------


def test_unverified_condition_quote_is_removed(monkeypatch) -> None:
    rewritten = EXCLUDED.model_copy(
        update={"applicability_quote": "Providers must always have a quality system."}
    )
    client = FakeClient(AssertionError("no gap, no call"))
    report = run(monkeypatch, client, make_audit(rewritten)).report

    assert report.not_applicable[0].condition_quote is None


def test_condition_from_paragraph_1_of_the_same_article_is_kept(monkeypatch) -> None:
    paragraph_3 = EXCLUDED.model_copy(update={"reference": "Article 17(3)"})
    report = run(monkeypatch, FakeClient("{}"), make_audit(paragraph_3)).report

    assert report.not_applicable[0].condition_quote == EXCLUDED.applicability_quote


def test_action_citing_an_invented_article_becomes_generic(monkeypatch) -> None:
    client = FakeClient(
        answer(("Article 26(11)", "Inform candidates, as required by Article 999."))
    )
    report = run(monkeypatch, client, make_audit(GAP)).report

    assert report.actions[0].action == GENERIC_ACTION
    assert report.actions[0].action_source == "generic"


def test_action_citing_real_articles_is_kept(monkeypatch) -> None:
    action = (
        "Inform candidates (Article 26(11)); see also Article 35 of "
        "Regulation (EU) 2016/679."
    )
    report = run(
        monkeypatch, FakeClient(answer(("Article 26(11)", action))), make_audit(GAP)
    ).report

    assert report.actions[0].action == action


def test_summary_citing_an_invented_article_becomes_generic(monkeypatch) -> None:
    client = FakeClient(
        answer(("Article 26(11)", "Inform candidates."), summary="See Article 29a.")
    )
    report = run(monkeypatch, client, make_audit(GAP)).report

    assert report.summary == GENERIC_SUMMARY
