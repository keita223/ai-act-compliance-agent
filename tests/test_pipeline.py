"""Tests for the LangGraph pipeline: routing, state, usage per node.

The node functions (classify, research, audit, write_report) are tested in
their own files. Here they are replaced by spies: we test the orchestration.
"""

import pytest

from ai_act_agent import pipeline
from ai_act_agent.auditor import Audit
from ai_act_agent.classifier import Classification
from ai_act_agent.llm import LLMResponse
from ai_act_agent.researcher import Research
from ai_act_agent.writer import Report, Writing

DESCRIPTION = "We rank CVs."


def call(input_tokens: int = 100, output_tokens: int = 10) -> LLMResponse:
    return LLMResponse("{}", "a", "model-a", input_tokens, output_tokens, 1.5)


def fake_writing(classification: Classification) -> Writing:
    report = Report(
        risk_level=classification.risk_level,
        transparency_obligations=False,
        role="deployer",
        summary="-",
        actions=[],
        questions=[],
        covered=[],
        not_applicable=[],
    )
    return Writing(report=report, attempts=[call(400, 80)])


@pytest.fixture
def spies(monkeypatch):
    """Replace the 4 node functions; record which ones ran and with what."""
    ran: dict[str, dict] = {}
    level = {"value": "high_risk"}

    def fake_classify(description, texts, **options):
        ran["classify"] = {"description": description, "options": options}
        return Classification(level["value"], False, None, [call()])

    def fake_research(description, classification, role, texts, search_fn, **kw):
        ran["research"] = {"role": role, "search_fn": search_fn}
        return Research(obligations=[], queries=[description], attempts=[call()])

    def fake_audit(description, classification, research, role, measures="", **kw):
        ran["audit"] = {"measures": measures}
        return Audit(assessments=[], attempts=[call(), call()])

    def fake_write(description, classification, audit, role, texts, **options):
        ran["write"] = {"audit": audit}
        return fake_writing(classification)

    monkeypatch.setattr(pipeline, "classify", fake_classify)
    monkeypatch.setattr(pipeline, "research", fake_research)
    monkeypatch.setattr(pipeline, "audit", fake_audit)
    monkeypatch.setattr(pipeline, "write_report", fake_write)
    return ran, level


def search_fn(query: str) -> list:
    return []


def run(measures: str | None = None) -> dict:
    graph = pipeline.build_graph({}, search_fn, providers=["pinned"])
    inputs = {"description": DESCRIPTION, "role": "deployer"}
    if measures is not None:
        inputs["measures"] = measures
    return graph.invoke(inputs)


def test_in_scope_goes_through_the_four_nodes(spies) -> None:
    ran, _ = spies
    state = run(measures="Recruiters review shortlists.")

    assert list(ran) == ["classify", "research", "audit", "write"]  # in order
    assert ran["audit"]["measures"] == "Recruiters review shortlists."
    assert ran["research"]["search_fn"] is search_fn  # captured, not in the state
    assert ran["classify"]["options"] == {"providers": ["pinned"]}
    assert state["writing"].report.risk_level == "high_risk"
    assert state["description"] == DESCRIPTION  # inputs are kept


@pytest.mark.parametrize("level", ["out_of_scope", "needs_more_information"])
def test_short_path_skips_research_and_audit(spies, level) -> None:
    ran, risk = spies
    risk["value"] = level
    state = run()

    assert list(ran) == ["classify", "write"]
    assert "research" not in state and "audit" not in state
    assert ran["write"]["audit"] == Audit(assessments=[], attempts=[])


def test_missing_measures_default_to_empty_text(spies) -> None:
    ran, _ = spies
    run()
    assert ran["audit"]["measures"] == ""


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        ("out_of_scope", "write"),
        ("needs_more_information", "write"),
        ("prohibited", "research"),
        ("high_risk", "research"),
        ("limited_risk", "research"),
        ("minimal_risk", "research"),
    ],
)
def test_route_after_classification(level, expected) -> None:
    state = {"classification": Classification(level, False, None, [])}
    assert pipeline.route_after_classification(state) == expected


def test_llm_usage_per_node(spies) -> None:
    usage = pipeline.llm_usage(run())

    assert list(usage) == ["classify", "research", "audit", "write"]
    assert usage["audit"] == {
        "calls": 2,
        "input_tokens": 200,
        "output_tokens": 20,
        "latency_s": 3.0,
    }
    assert usage["write"]["input_tokens"] == 400


def test_llm_usage_lists_only_nodes_that_ran(spies) -> None:
    _, risk = spies
    risk["value"] = "out_of_scope"
    assert list(pipeline.llm_usage(run())) == ["classify", "write"]


def test_missing_tokens_count_as_zero() -> None:
    no_tokens = LLMResponse("{}", "a", "m", None, None, 0.5)
    classification = Classification("high_risk", False, None, [no_tokens])
    usage = pipeline.llm_usage({"classification": classification})
    assert usage["classify"]["input_tokens"] == 0
