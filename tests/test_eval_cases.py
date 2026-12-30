"""Tests for the annotated evaluation cases: loading and consistency rules."""

import json

import pytest
from pydantic import ValidationError

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.eval_cases import EvalCase, check_case, load_cases
from ai_act_agent.references import build_reference_texts


@pytest.fixture(scope="module")
def texts():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    return build_reference_texts(chunks)


def raw_case(**changes) -> dict:
    values = {
        "id": "x01",
        "split": "test",
        "language": "en",
        "role": "deployer",
        "description": "Our company ranks job applicants with an AI tool.",
        "measures": "",
        "expected_risk_level": "high_risk",
        "expected_transparency": False,
        "must_find": ["Article 26"],
        "must_not_apply": [],
        "expected_status": {},
        "justification": "Annex III, point 4(a).",
        "tags": [],
    }
    return {**values, **changes}


def write(tmp_path, items: list[dict]):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


# --- load_cases -------------------------------------------------------------------


def test_real_file_loads_with_both_splits() -> None:
    assert len(load_cases()) == 28
    assert len(load_cases(split="dev")) == 8
    assert len(load_cases(split="test")) == 20


def test_duplicated_ids_are_refused(tmp_path) -> None:
    path = write(tmp_path, [raw_case(), raw_case()])
    with pytest.raises(ValueError, match="x01"):
        load_cases(path)


def test_unknown_risk_level_is_refused(tmp_path) -> None:
    path = write(tmp_path, [raw_case(expected_risk_level="high")])
    with pytest.raises(ValidationError):
        load_cases(path)


def test_split_filter(tmp_path) -> None:
    path = write(tmp_path, [raw_case(), raw_case(id="x02", split="dev")])
    assert [case.id for case in load_cases(path, split="dev")] == ["x02"]


# --- check_case -------------------------------------------------------------------


def test_valid_case_has_no_problem(texts) -> None:
    assert check_case(EvalCase(**raw_case()), texts) == []


def test_unknown_reference(texts) -> None:
    case = EvalCase(**raw_case(must_find=["Article 26", "Article 999"]))
    assert check_case(case, texts) == ["unknown reference: Article 999"]


def test_not_a_reference_at_all(texts) -> None:
    case = EvalCase(**raw_case(must_not_apply=["the GDPR"]))
    assert check_case(case, texts) == ["unknown reference: the GDPR"]


def test_status_needs_measures(texts) -> None:
    case = EvalCase(**raw_case(expected_status={"Article 26(7)": "gap"}))
    assert check_case(case, texts) == ["expected_status without measures"]


def test_contradictory_lists(texts) -> None:
    case = EvalCase(**raw_case(must_not_apply=["Article 26"]))
    assert check_case(case, texts) == ["in must_find and must_not_apply: Article 26"]


@pytest.mark.parametrize(
    "level", ["out_of_scope", "prohibited", "needs_more_information"]
)
def test_no_transparency_on_top_of_these_levels(texts, level) -> None:
    case = EvalCase(
        **raw_case(expected_risk_level=level, expected_transparency=True, must_find=[])
    )
    assert check_case(case, texts) == [
        f"expected_transparency must be False for {level}"
    ]


def test_real_file_has_no_problem(texts) -> None:
    problems = {case.id: check_case(case, texts) for case in load_cases()}
    assert {case_id: p for case_id, p in problems.items() if p} == {}
