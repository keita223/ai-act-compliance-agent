"""Tests for the exact reference lookup (base of the citation guardrail)."""

import json

import pytest

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.references import (
    build_reference_texts,
    get_reference_text,
    normalize_reference_input,
)


@pytest.fixture(scope="module")
def chunks() -> list:
    return json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def texts(chunks) -> dict:
    return build_reference_texts(chunks)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Article 6(2)", "Article 6(2)"),
        ("article 6(2)", "Article 6(2)"),
        ("art. 6 (2)", "Article 6(2)"),
        ("  Article   6  ", "Article 6"),
        ("ARTICLE 4a", "Article 4a"),
        ("Article 6(1A)", "Article 6(1a)"),
        ("annexe iii point 4", "Annex III, point 4"),
        ("Annex III, point 4", "Annex III, point 4"),
        ("annex xi, section 2, point 1", "Annex XI, Section 2, point 1"),
        ("Annex VIII section a", "Annex VIII, Section A"),
    ],
)
def test_normalize_accepts_variations_of_form(raw: str, expected: str) -> None:
    assert normalize_reference_input(raw) == expected


def test_normalize_never_changes_numbers() -> None:
    assert normalize_reference_input("Article 50(9)") == "Article 50(9)"


def test_paragraph_parts_are_joined_without_headers(texts) -> None:
    article_3 = texts["Article 3"]  # 12 parts in the chunks
    assert article_3["title"] == "Definitions"
    assert article_3["text"].startswith("For the purposes of this Regulation")
    assert "Article 3 — Definitions" not in article_3["text"]


def test_whole_article_lists_its_paragraphs_in_order(texts) -> None:
    article_6 = texts["Article 6"]["text"]
    assert article_6.startswith("Article 6(1)\n")
    assert article_6.index("Article 6(2)\n") < article_6.index("Article 6(3)\n")


def test_whole_annex_lists_its_points(texts) -> None:
    annex_3 = texts["Annex III"]["text"]
    assert "Annex III, point 4\nEmployment" in annex_3


def test_unknown_reference_raises_key_error(texts) -> None:
    with pytest.raises(KeyError):
        get_reference_text("Article 999", texts)
    with pytest.raises(KeyError):
        get_reference_text("Article 50(9)", texts)


def test_every_reference_found_by_search_can_be_checked(chunks, texts) -> None:
    """search_ai_act returns chunk references: get_article must know them all."""
    for chunk in chunks:
        assert get_reference_text(chunk["reference"], texts)


def test_every_article_and_annex_exists_as_a_whole(texts) -> None:
    articles = {ref for ref in texts if ref.startswith("Article") and "(" not in ref}
    annexes = {ref for ref in texts if ref.startswith("Annex") and "," not in ref}
    assert len(articles) == 119
    assert len(annexes) == 14
