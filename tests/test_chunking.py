"""Tests for splitting the AI Act into chunks."""

import json
from pathlib import Path

from ai_act_agent.chunking import (
    MAX_WORDS,
    annex_chunk_id,
    annex_reference,
    article_chunk_id,
    article_reference,
    build_chunks,
    make_annex_chunks,
    make_article_chunks,
    split_long_text,
)
from ai_act_agent.parse import Annex, Article

ARTICLES_FILE = Path("data/processed/ai_act_articles.json")
ANNEXES_FILE = Path("data/processed/ai_act_annexes.json")

SAMPLE_ARTICLE: Article = {
    "number": "50",
    "title": "Transparency obligations",
    "version": "2026-07-27",
    "paragraphs": [
        {"number": "1", "text": "First rule."},
        {"number": "2", "text": "Second rule."},
    ],
}


def test_article_reference_with_paragraph() -> None:
    assert article_reference("6", "2") == "Article 6(2)"


def test_article_reference_without_paragraph() -> None:
    assert article_reference("3", None) == "Article 3"


def test_article_chunk_id_with_and_without_paragraph() -> None:
    assert article_chunk_id("6", "2") == "art_6_par_2"
    assert article_chunk_id("3", None) == "art_3"


def test_make_article_chunks_one_chunk_per_paragraph() -> None:
    chunks = make_article_chunks(SAMPLE_ARTICLE)

    assert len(chunks) == 2
    assert chunks[0] == {
        "id": "art_50_par_1",
        "reference": "Article 50(1)",
        "text": "Article 50(1) — Transparency obligations\nFirst rule.",
        "version": "2026-07-27",
    }
    assert chunks[1]["id"] == "art_50_par_2"


def test_every_real_paragraph_gives_at_least_one_chunk() -> None:
    articles = json.loads(ARTICLES_FILE.read_text(encoding="utf-8"))
    chunks = [chunk for article in articles for chunk in make_article_chunks(article)]
    paragraph_count = sum(len(article["paragraphs"]) for article in articles)

    assert len(chunks) >= paragraph_count


def test_split_long_text_keeps_short_text_whole() -> None:
    assert split_long_text("One rule. Another rule.", max_words=10) == [
        "One rule. Another rule."
    ]


def test_split_long_text_cuts_between_sentences() -> None:
    text = "One two three. Four five six; seven eight nine."

    parts = split_long_text(text, max_words=6)

    assert parts == ["One two three. Four five six;", "seven eight nine."]


def test_split_long_text_cuts_a_very_long_sentence() -> None:
    parts = split_long_text("a b c d e f g", max_words=3)

    assert parts == ["a b c", "d e f", "g"]


def test_long_paragraph_gives_numbered_parts_with_same_reference() -> None:
    article: Article = {
        "number": "3",
        "title": "Definitions",
        "version": "2026-07-27",
        "paragraphs": [{"number": None, "text": "word. " * (MAX_WORDS + 1)}],
    }

    chunks = make_article_chunks(article)

    assert [chunk["id"] for chunk in chunks] == ["art_3_part_1", "art_3_part_2"]
    assert all(chunk["reference"] == "Article 3" for chunk in chunks)
    header = "Article 3 — Definitions\n"
    assert all(chunk["text"].startswith(header) for chunk in chunks)


def test_annex_reference_and_id() -> None:
    section = "Section 2 — Additional information"

    assert annex_reference("III", None, "4") == "Annex III, point 4"
    assert annex_reference("XI", section, "1") == "Annex XI, Section 2, point 1"
    assert annex_chunk_id("III", None, "4") == "anx_III_pt_4"
    assert annex_chunk_id("XI", section, "1") == "anx_XI_sec_2_pt_1"
    assert annex_chunk_id("II", None, None) == "anx_II"


def test_make_annex_chunks_without_title() -> None:
    annex: Annex = {
        "number": "XIV",
        "title": None,
        "version": "2026-07-27",
        "points": [{"section": None, "number": "1", "text": "Codes."}],
    }

    chunks = make_annex_chunks(annex)

    assert chunks[0]["text"] == "Annex XIV, point 1\nCodes."


def test_all_real_chunks_are_unique_and_short_enough() -> None:
    articles = json.loads(ARTICLES_FILE.read_text(encoding="utf-8"))
    annexes = json.loads(ANNEXES_FILE.read_text(encoding="utf-8"))

    chunks = build_chunks(articles, annexes)
    ids = [chunk["id"] for chunk in chunks]
    bodies = [chunk["text"].split("\n", 1)[1] for chunk in chunks]

    assert len(ids) == len(set(ids))
    assert all(len(body.split()) <= MAX_WORDS for body in bodies)
    assert "anx_III_pt_4" in ids
