"""Tests for the classifier: decision rules (no LLM) and the LLM call (fake client)."""

import json

import pytest
from fakes import PROVIDER_A, FakeClient, factory_for

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.classifier import (
    CORE_REFERENCES,
    TEXT_VERSION,
    Check,
    ClassificationChecks,
    build_legal_context,
    classify,
    decide_risk_level,
)
from ai_act_agent.references import build_reference_texts

CHECK_NAMES = [
    "out_of_scope",
    "prohibited",
    "annex_i_high_risk",
    "annex_iii_use_case",
    "derogation_6_3",
    "profiling",
    "transparency",
]


def make_checks(**answers: str) -> ClassificationChecks:
    """Checklist with "no" everywhere, except the answers given."""
    checks = {
        name: Check(
            applies=answers.get(name, "no"), reference=None, quote=None, reasoning="-"
        )
        for name in CHECK_NAMES
    }
    return ClassificationChecks(**checks, missing_information=[])


@pytest.fixture(scope="module")
def texts():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    return build_reference_texts(chunks)


# --- Part A: decision rules -----------------------------------------------------


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        # rule 1-3: scope and prohibited practices come first
        ({"out_of_scope": "yes", "prohibited": "yes"}, "out_of_scope"),
        ({"prohibited": "yes", "annex_iii_use_case": "yes"}, "prohibited"),
        ({"out_of_scope": "uncertain"}, "needs_more_information"),
        ({"prohibited": "uncertain"}, "needs_more_information"),
        # rule 4: Annex I
        ({"annex_i_high_risk": "yes"}, "high_risk"),
        # rule 5: Annex III and the Article 6(3) derogation
        ({"annex_iii_use_case": "yes"}, "high_risk"),
        (
            {"annex_iii_use_case": "yes", "derogation_6_3": "yes"},
            "minimal_risk",
        ),
        (
            {"annex_iii_use_case": "yes", "derogation_6_3": "yes", "profiling": "yes"},
            "high_risk",
        ),
        (
            {"annex_iii_use_case": "yes", "derogation_6_3": "uncertain"},
            "needs_more_information",
        ),
        (
            {
                "annex_iii_use_case": "yes",
                "derogation_6_3": "yes",
                "profiling": "uncertain",
            },
            "needs_more_information",
        ),
        (
            {
                "annex_iii_use_case": "yes",
                "derogation_6_3": "yes",
                "transparency": "yes",
            },
            "limited_risk",
        ),
        (
            {"annex_iii_use_case": "yes", "profiling": "uncertain"},
            "high_risk",  # no derogation: profiling does not matter
        ),
        # rule 6: high-risk cannot be ruled out
        ({"annex_i_high_risk": "uncertain"}, "needs_more_information"),
        ({"annex_iii_use_case": "uncertain"}, "needs_more_information"),
        # rules 7-8
        ({"transparency": "yes"}, "limited_risk"),
        ({}, "minimal_risk"),
    ],
)
def test_decide_risk_level(answers: dict[str, str], expected: str) -> None:
    level, _ = decide_risk_level(make_checks(**answers))
    assert level == expected


def test_high_risk_and_transparency_add_up() -> None:
    # Article 50(6): transparency obligations do not replace Chapter III ones.
    level, transparency = decide_risk_level(
        make_checks(annex_iii_use_case="yes", transparency="yes")
    )
    assert (level, transparency) == ("high_risk", True)


@pytest.mark.parametrize("answers", [{"prohibited": "yes"}, {"out_of_scope": "yes"}])
def test_no_transparency_flag_when_prohibited_or_out_of_scope(answers) -> None:
    _, transparency = decide_risk_level(make_checks(transparency="yes", **answers))
    assert transparency is False


# --- Part B: legal context and LLM call -------------------------------------------


def test_legal_context_has_every_core_reference_and_the_version(texts) -> None:
    context = build_legal_context(texts)

    assert TEXT_VERSION in context
    for reference in CORE_REFERENCES:
        assert f"### {reference} —" in context
    assert "creditworthiness" in context  # a word from Annex III, point 5(b)


def test_classify_sends_the_context_and_decides_in_code(texts, monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    llm_answer = make_checks(annex_iii_use_case="yes", transparency="yes")
    clients = {"a": FakeClient(llm_answer.model_dump_json())}

    result = classify(
        "Ranks job applicants' CVs.",
        texts,
        providers=[PROVIDER_A],
        client_factory=factory_for(clients),
    )

    assert result.risk_level == "high_risk"
    assert result.transparency_obligations is True
    assert len(result.attempts) == 1
    user_sent = clients["a"].calls[0]["messages"][1]["content"]
    assert "### Annex III —" in user_sent
    assert TEXT_VERSION in user_sent
    assert user_sent.endswith("Ranks job applicants' CVs.")


def test_classify_asks_for_enough_tokens(monkeypatch) -> None:
    """The checklist can exceed 2,048 tokens (measured): a larger limit is sent."""
    import ai_act_agent.classifier as classifier

    seen: dict = {}

    def fake_call(system, user, schema, **options):
        seen.update(options)
        raise RuntimeError("stop here")

    monkeypatch.setattr(classifier, "call_llm_json", fake_call)
    monkeypatch.setattr(classifier, "build_legal_context", lambda texts: "law")
    with pytest.raises(RuntimeError):
        classifier.classify("A tool.", {}, providers=["x"])
    assert seen["max_tokens"] == classifier.CLASSIFY_MAX_TOKENS == 4096


def test_reasoning_comes_before_the_answer_in_the_schema() -> None:
    """The model writes fields in schema order: reason first, answer last."""
    fields = list(Check.model_json_schema()["properties"])
    assert fields.index("reasoning") < fields.index("applies")
    assert fields[-1] == "applies"
