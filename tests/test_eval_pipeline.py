"""Tests for the pipeline evaluation: run with resume, and the metrics."""

import pytest

from ai_act_agent import eval_pipeline
from ai_act_agent.auditor import Audit
from ai_act_agent.classifier import Classification
from ai_act_agent.eval_cases import EvalCase
from ai_act_agent.eval_pipeline import (
    classification_metrics,
    compare_runs,
    is_under_classified,
    record_from_state,
    run_cases,
    wilson_interval,
)
from ai_act_agent.llm import LLMResponse
from ai_act_agent.researcher import Obligation, Research
from ai_act_agent.writer import Report, Writing


def make_case(case_id: str, level: str = "high_risk", **changes) -> EvalCase:
    values = {
        "id": case_id,
        "split": "test",
        "language": "en",
        "role": "deployer",
        "description": "Our company ranks job applicants with an AI tool.",
        "expected_risk_level": level,
        "expected_transparency": False,
        "justification": "-",
    }
    return EvalCase(**{**values, **changes})


def call(provider: str = "gemini") -> LLMResponse:
    return LLMResponse("{}", provider, "m", 10, 5, 1.0)


def state(level: str = "high_risk", short: bool = False) -> dict:
    classification = Classification(level, False, None, [call()])
    report = Report(
        risk_level=level,
        transparency_obligations=False,
        role="deployer",
        summary="-",
        actions=[],
        questions=[],
        covered=[],
        not_applicable=[],
    )
    result = {
        "description": "x",
        "role": "deployer",
        "classification": classification,
        "writing": Writing(report=report, attempts=[call("groq")]),
    }
    if not short:
        result["research"] = Research(
            [Obligation("Article 26", "base", "text", None)], [], [call()]
        )
        result["audit"] = Audit(assessments=[], attempts=[call()])
    return result


def ok(level: str, transparency: bool = False) -> dict:
    return {"status": "ok", "risk_level": level, "transparency": transparency}


# --- record_from_state ------------------------------------------------------------


def test_record_long_path() -> None:
    record = record_from_state(state())
    assert record["status"] == "ok"
    assert record["risk_level"] == "high_risk"
    assert record["obligations"] == ["Article 26"]
    assert record["providers"] == ["gemini", "groq"]
    assert list(record["usage"]) == ["classify", "research", "audit", "write"]
    assert record["report"]["risk_level"] == "high_risk"


def test_record_short_path() -> None:
    record = record_from_state(state("out_of_scope", short=True))
    assert record["obligations"] == [] and record["assessments"] == []


# --- run_cases --------------------------------------------------------------------


def test_run_skips_done_cases_retries_errors_and_saves_each_time() -> None:
    cases = [make_case("a"), make_case("b"), make_case("c")]
    results = {"a": ok("high_risk"), "b": {"status": "error", "error": "503"}}
    invoked: list[str] = []
    saves: list[int] = []

    def invoke(inputs: dict) -> dict:
        invoked.append(inputs["description"])
        return state()

    run_cases(cases, invoke, results, lambda r: saves.append(len(r)), pause_s=0)

    assert len(invoked) == 2  # "a" was already ok
    assert results["b"]["status"] == "ok"
    assert len(saves) == 2  # after every case that ran


def test_exception_is_recorded_and_the_run_goes_on() -> None:
    cases = [make_case("a"), make_case("b")]
    outcomes = iter([RuntimeError("quota exceeded"), state()])

    def invoke(inputs: dict) -> dict:
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    results = run_cases(cases, invoke, {}, lambda r: None, pause_s=0)

    assert results["a"]["status"] == "error"
    assert results["a"]["error"] == "RuntimeError: quota exceeded"
    assert results["b"]["status"] == "ok"


def test_inputs_come_from_the_case() -> None:
    received: list[dict] = []
    case = make_case("a", measures="We keep logs.", role="provider")

    def invoke(inputs: dict) -> dict:
        received.append(inputs)
        return state()

    run_cases([case], invoke, {}, lambda r: None, pause_s=0)
    assert received == [
        {
            "description": case.description,
            "role": "provider",
            "measures": "We keep logs.",
        }
    ]


def test_pause_only_between_cases_that_run(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(eval_pipeline.time, "sleep", sleeps.append)
    cases = [make_case("a"), make_case("b"), make_case("c")]

    run_cases(cases, lambda i: state(), {"a": ok("high_risk")}, lambda r: None, 2.0)

    assert sleeps == [2.0]  # b runs, pause, c runs


# --- wilson_interval and is_under_classified --------------------------------------


def test_wilson_interval() -> None:
    low, high = wilson_interval(17, 20)
    assert low == pytest.approx(0.640, abs=0.005)
    assert high == pytest.approx(0.948, abs=0.005)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(20, 20)[1] == 1.0


@pytest.mark.parametrize(
    ("expected", "predicted", "serious"),
    [
        ("high_risk", "minimal_risk", True),
        ("prohibited", "high_risk", True),
        ("high_risk", "out_of_scope", True),
        ("minimal_risk", "high_risk", False),
        ("high_risk", "high_risk", False),
        ("high_risk", "needs_more_information", False),
        ("needs_more_information", "minimal_risk", False),
    ],
)
def test_is_under_classified(expected, predicted, serious) -> None:
    assert is_under_classified(expected, predicted) is serious


# --- classification_metrics -------------------------------------------------------


def test_metrics_on_a_small_set() -> None:
    cases = [
        make_case("a", "high_risk"),
        make_case("b", "high_risk"),
        make_case("c", "minimal_risk"),
        make_case("d", "minimal_risk", expected_transparency=False),
        make_case("e", "limited_risk", expected_transparency=True),
        make_case("f", "prohibited"),
    ]
    results = {
        "a": ok("high_risk"),
        "b": ok("minimal_risk"),  # serious error
        "c": ok("minimal_risk"),
        "d": ok("needs_more_information"),  # abstention
        "e": ok("limited_risk", transparency=True),
        "f": {"status": "error", "error": "503"},  # excluded
    }

    metrics = classification_metrics(cases, results)

    assert metrics["n"] == 5
    assert metrics["errors"] == ["f"]
    assert metrics["accuracy"]["correct"] == 3 and metrics["accuracy"]["n"] == 5
    assert metrics["abstentions"] == {"count": 1, "ids": ["d"]}
    assert metrics["under_classified"] == {"count": 1, "ids": ["b"]}
    assert metrics["transparency"]["correct"] == 5
    assert metrics["per_class"]["high_risk"] == {
        "support": 2,
        "recall": 0.5,
        "precision": 1.0,
    }
    assert metrics["per_class"]["minimal_risk"]["precision"] == 0.5  # b and c
    assert metrics["per_class"]["needs_more_information"]["recall"] is None
    assert metrics["confusion"]["high_risk -> minimal_risk"] == 1


def test_metrics_with_nothing_scored() -> None:
    metrics = classification_metrics([make_case("a")], {})
    assert metrics["n"] == 0 and metrics["errors"] == ["a"]
    assert metrics["accuracy"]["rate"] is None


# --- compare_runs -----------------------------------------------------------------


def test_compare_runs_verdicts() -> None:
    cases = [
        make_case("a", "prohibited"),
        make_case("b", "high_risk"),
        make_case("c", "minimal_risk"),
        make_case("d", "high_risk"),
        make_case("e", "high_risk"),
    ]
    before = {
        "a": ok("high_risk"),
        "b": ok("high_risk"),
        "c": ok("limited_risk"),
        "d": ok("high_risk"),
        "e": {"status": "error", "error": "503"},
    }
    after = {
        "a": ok("prohibited"),  # fixed
        "b": ok("needs_more_information"),  # broken
        "c": ok("high_risk"),  # wrong -> wrong
        "d": ok("high_risk"),  # unchanged: not listed
        "e": ok("minimal_risk"),  # not scored before: not listed
    }

    changes = compare_runs(cases, before, after)

    assert [(c["id"], c["verdict"]) for c in changes] == [
        ("a", "fixed"),
        ("b", "broken"),
        ("c", "changed"),
    ]
