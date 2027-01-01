"""Tests for the citation guardrail, against the real consolidated text."""

import json

import pytest

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.citations import (
    ParsedReference,
    best_similarity,
    check_quote,
    check_reference,
    cites_only_real_references,
    normalize_text,
    parse_reference,
    quote_in_text,
    references_in_text,
)
from ai_act_agent.eval_citations import collect_citations, measure
from ai_act_agent.references import build_reference_texts


@pytest.fixture(scope="module")
def texts():
    return build_reference_texts(json.loads(CHUNKS_FILE.read_text(encoding="utf-8")))


# Real sentences of the consolidated text.
ART_26_11 = (
    "deployers of high-risk AI systems referred to in Annex III that make "
    "decisions or assist in making decisions related to natural persons shall "
    "inform the natural persons"
)
ART_17_1 = "Providers of high-risk AI systems shall put a quality management system"


# --- parse_reference / check_reference --------------------------------------------


@pytest.mark.parametrize(
    ("raw", "anchor", "subpoints"),
    [
        ("Article 5(1), point (c)", "Article 5(1)", ("(c)",)),
        ("Article 5(1)(h)(iii)", "Article 5(1)", ("(h)", "(iii)")),
        ("Annex III, point 5, point (a)", "Annex III, point 5", ("(a)",)),
        ("Annex III, point 4(a)", "Annex III, point 4", ("(a)",)),
        ("Article 6(3), second subparagraph", "Article 6(3)", ()),
        ("art. 6 (2)", "Article 6(2)", ()),
        ("Annex VIII, Section C, point 5", "Annex VIII, Section C, point 5", ()),
        ("Article 4a(1)", "Article 4a(1)", ()),
    ],
)
def test_parse_reference(raw, anchor, subpoints) -> None:
    assert parse_reference(raw) == ParsedReference(anchor, subpoints)


@pytest.mark.parametrize(
    ("raw", "status"),
    [
        ("Article 5(1), point (ba)", "exists"),  # added by the 2026 amendment
        ("Annex III, point 1(c)", "exists"),
        ("Article 6(1) and Annex I, Section A, point 4", "exists"),
        # Article 3 has points, not paragraphs: "(49)" is a sub-point.
        ("Article 3(49)(c)", "exists"),
        ("Article 3(99)", "bad_subpoint"),
        # Article 5 has paragraphs: "(9)" is a missing paragraph.
        ("Article 5(9)", "unknown"),
        # Only the points of a section are indexed, the section itself exists.
        ("Annex I, Section A", "exists"),
        ("Annex I, Section Z", "unknown"),
        ("Article 5(1), point (z)", "bad_subpoint"),
        ("Article 999", "unknown"),
        ("Article 5(9)", "unknown"),
        ("Article 6(1) and Article 999", "unknown"),
        ("Article 35 of Regulation (EU) 2016/679", "external"),
    ],
)
def test_check_reference(texts, raw, status) -> None:
    assert check_reference(raw, texts) == status


# --- quotes -----------------------------------------------------------------------


def test_normalize_text() -> None:
    assert normalize_text("  Workers’ \n RIGHTS ") == "workers' rights"


def test_quote_with_ellipses_in_order() -> None:
    text = "The cat sat on the warm mat. Later it slept near the fire."
    assert quote_in_text("The cat sat [...] it slept near the fire", text)
    assert quote_in_text("the cat sat on (...) slept near the fire", text)
    assert not quote_in_text("it slept near the fire ... The cat sat on", text)


def test_editorial_brackets_are_not_quoted_words() -> None:
    text = "The following practices are prohibited: (a) the first one; (b) more."
    assert quote_in_text(
        "The following practices are prohibited: [list of points]", text
    )


def test_short_pieces_prove_nothing() -> None:
    assert not quote_in_text("deployers", "deployers shall do things")


@pytest.mark.parametrize(
    ("quote", "reference", "status"),
    [
        (ART_26_11, "Article 26(11)", "faithful"),
        (ART_26_11.replace("’", "'"), "Article 26", "faithful"),  # whole article
        (ART_17_1, "Article 17(3)", "wrong_paragraph"),  # paragraph 1 quoted for 3
        (ART_26_11, "Article 27(1)", "misattributed"),  # real, but from Art. 26
        (
            "Deployers shall always tell people about AI.",
            "Article 26(11)",
            "unfaithful",
        ),
        ("deployers", "Article 26(11)", "too_short"),
        (ART_26_11, "Article 999", "unchecked"),
    ],
)
def test_check_quote(texts, quote, reference, status) -> None:
    assert check_quote(quote, reference, texts) == status


def test_best_similarity_is_a_diagnostic() -> None:
    text = "deployers shall inform the natural persons concerned"
    assert best_similarity("deployers shall inform the natural persons", text) == 1.0
    assert best_similarity("something completely different", text) < 0.6


# --- free text --------------------------------------------------------------------


def test_references_in_text_skip_other_laws() -> None:
    text = (
        "See Article 26(11) and Article 35 of Regulation (EU) 2016/679, "
        "and Annex III, point 4(a)."
    )
    assert references_in_text(text) == ["Article 26(11)", "Annex III, point 4(a)"]


def test_cites_only_real_references(texts) -> None:
    assert cites_only_real_references("Under Article 26(11), inform them.", texts)
    assert cites_only_real_references("No reference at all.", texts)
    assert not cites_only_real_references("As Article 29a requires.", texts)


# --- measure (eval_citations) -----------------------------------------------------


def record() -> dict:
    return {
        "status": "ok",
        "checks": {
            "prohibited": {"reference": "Article 999", "quote": None, "reasoning": ""},
            "transparency": {
                "reference": "Article 26(11)",
                "quote": ART_26_11,
                "reasoning": "Like Article 4a(1).",
            },
            "missing_information": [],
        },
        "assessments": [
            {
                "reference": "Article 27(1)",
                "applicability_quote": ART_26_11,
                "requirement": "-",
                "reasoning": "See Article 50(9).",
                "question": None,
            }
        ],
        "report": {"summary": "Two points.", "actions": [{"action": "Do it."}]},
    }


def test_collect_citations() -> None:
    citations = collect_citations(record())
    assert citations["references"] == ["Article 999", "Article 26(11)", "Article 27(1)"]
    assert [source for source, _, _ in citations["quotes"]] == ["classifier", "audit"]
    assert "See Article 50(9)." in citations["free_text"]


def test_measure_counts_each_family(texts) -> None:
    numbers = measure({"a": record(), "b": {"status": "error"}}, texts)
    assert numbers["references"] == {"exists": 2, "unknown": 1}
    assert numbers["quotes"]["classifier"] == {"faithful": 1}
    assert numbers["quotes"]["audit"] == {"misattributed": 1}
    assert numbers["free_text"] == {"exists": 1, "unknown": 1}  # 4a(1), 50(9)
    assert numbers["examples"]["reference unknown"][0]["reference"] == "Article 999"
