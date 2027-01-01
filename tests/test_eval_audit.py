"""Tests for the audit evaluation and the run-to-run variance."""

import pytest

from ai_act_agent.eval_audit import (
    audit_metrics,
    belongs_to,
    find_assessment,
    variance,
)
from ai_act_agent.eval_cases import EvalCase


def make_case(case_id: str = "a", level: str = "high_risk", **changes) -> EvalCase:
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


def assessed(reference: str, applicability: str = "applies", status=None) -> dict:
    return {"reference": reference, "applicability": applicability, "status": status}


def record(level="high_risk", obligations=(), assessments=()) -> dict:
    return {
        "status": "ok",
        "risk_level": level,
        "obligations": list(obligations),
        "assessments": list(assessments),
    }


# --- belongs_to / find_assessment -------------------------------------------------


@pytest.mark.parametrize(
    ("found", "expected", "result"),
    [
        ("Article 26(11)", "Article 26", True),
        ("Article 26", "Article 26", True),
        ("Annex III, point 4", "Annex III", True),
        ("Article 26", "Article 26(11)", False),
        ("Article 26(1)", "Article 2", False),  # "Article 2" is not a prefix here
        ("Annex III", "Annex II", False),
    ],
)
def test_belongs_to(found, expected, result) -> None:
    assert belongs_to(found, expected) is result


def test_find_assessment_prefers_the_exact_paragraph() -> None:
    items = [
        assessed("Article 26", status="unknown"),
        assessed("Article 26(11)", status="gap"),
    ]
    assert find_assessment("Article 26(11)", items)["status"] == "gap"
    assert find_assessment("Article 26(7)", items)["status"] == "unknown"  # article
    assert find_assessment("Article 27(1)", items) is None


# --- audit_metrics ----------------------------------------------------------------


def test_must_find_counts_paragraphs_of_the_article() -> None:
    case = make_case(must_find=["Article 26", "Article 27"])
    metrics = audit_metrics([case], {"a": record(obligations=["Article 26(11)"])})
    assert metrics["must_find"] == {
        "found": 1,
        "expected": 2,
        "missing": [["a", "Article 27"]],
    }


def test_must_not_apply_violation_on_a_paragraph() -> None:
    case = make_case(must_not_apply=["Article 27", "Article 25"])
    results = {
        "a": record(
            assessments=[
                assessed("Article 27(1)", "not_applicable"),
                assessed("Article 27(2)", "applies", "unknown"),
                assessed("Article 25(1)", "uncertain", "unknown"),
            ]
        )
    }
    metrics = audit_metrics([case], results)["must_not_apply"]
    assert metrics["checked"] == 2
    assert metrics["violations"] == [["a", "Article 27"]]
    assert metrics["uncertain"] == [["a", "Article 25"]]


def test_status_buckets() -> None:
    case = make_case(
        measures="-",
        expected_status={
            "Article 26(11)": "gap",
            "Article 26(7)": "met",
            "Article 26(6)": "met",
            "Article 26(2)": "gap",
            "Article 27(1)": "gap",
        },
    )
    results = {
        "a": record(
            assessments=[
                assessed("Article 26(11)", status="met"),  # worst error
                assessed("Article 26(7)", status="gap"),  # false alarm
                assessed("Article 26(6)", status="met"),  # right
                assessed("Article 26(2)", status="unknown"),  # prudence
            ]
        )
    }
    statuses = audit_metrics([case], results)["statuses"]
    assert statuses["n"] == 5 and statuses["correct"] == 1
    assert statuses["gap_as_met"] == [["a", "Article 26(11)"]]
    assert statuses["met_as_gap"] == [["a", "Article 26(7)"]]
    assert statuses["unknown"] == [["a", "Article 26(2)"]]
    assert statuses["not_assessed"] == [["a", "Article 27(1)"]]


def test_cases_with_an_error_are_skipped() -> None:
    case = make_case(must_find=["Article 26"])
    metrics = audit_metrics([case], {"a": {"status": "error", "error": "503"}})
    assert metrics["must_find"]["expected"] == 0


# --- variance ---------------------------------------------------------------------


def test_variance() -> None:
    cases = [make_case("a"), make_case("b"), make_case("c")]
    runs = [
        {"a": record("high_risk"), "b": record("high_risk"), "c": record("high_risk")},
        {"a": record("high_risk"), "b": record("minimal_risk"), "c": record()},
        {"a": record("high_risk"), "b": record("high_risk"), "c": {"status": "error"}},
    ]
    spread = variance(cases, runs)

    assert spread["n"] == 2  # "c" failed in one run
    assert spread["stable"] == ["a"]
    assert spread["unstable"] == {"b": ["high_risk", "minimal_risk", "high_risk"]}
    assert spread["accuracy_per_run"] == [1.0, 0.5, 1.0]
    assert spread["mean"] == pytest.approx(2.5 / 3)
    assert (spread["min"], spread["max"]) == (0.5, 1.0)


def test_variance_with_no_common_case() -> None:
    spread = variance([make_case("a")], [{}, {}])
    assert spread["n"] == 0 and spread["mean"] is None
