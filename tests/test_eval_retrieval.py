"""Tests for the retrieval evaluation helpers (pure functions, no model)."""

import json

import pytest

from ai_act_agent.chunking import CHUNKS_FILE, Chunk
from ai_act_agent.eval_retrieval import (
    QUESTIONS_FILE,
    first_hit_rank,
    hit_at_k,
    make_fixed_chunks,
    mean_reciprocal_rank,
    normalize_reference,
)

# Rank of the first correct result for 4 questions (example of the lesson)
RANKS = [1, 3, None, 2]


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("Article 5(1)", "Article 5"),
        ("Article 6(1a)", "Article 6"),
        ("Article 3", "Article 3"),
        ("Annex III, point 4", "Annex III, point 4"),
        ("Annex XI, Section 2, point 1", "Annex XI, Section 2, point 1"),
    ],
)
def test_normalize_reference(reference: str, expected: str) -> None:
    assert normalize_reference(reference) == expected


def test_first_hit_rank_is_one_based() -> None:
    assert first_hit_rank([["Article 3"], ["Article 5"]], ["Article 5"]) == 2


def test_first_hit_rank_returns_none_without_match() -> None:
    assert first_hit_rank([["Article 3"], ["Article 4"]], ["Article 5"]) is None


def test_first_hit_rank_accepts_any_reference_of_a_window() -> None:
    retrieved = [["Article 2"], ["Article 4", "Article 5"]]
    assert first_hit_rank(retrieved, ["Article 5", "Article 50"]) == 2


def test_hit_at_k_counts_questions_without_hit() -> None:
    assert hit_at_k(RANKS, 1) == 0.25
    assert hit_at_k(RANKS, 3) == 0.75


def test_mean_reciprocal_rank() -> None:
    assert mean_reciprocal_rank(RANKS) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)


def make_chunk(reference: str, body: str) -> Chunk:
    return {
        "id": reference,
        "reference": reference,
        "text": f"{reference} — Title\n{body}",
        "version": "test",
    }


def test_make_fixed_chunks_ignores_structure_and_keeps_references() -> None:
    chunks = [
        make_chunk("Article 1(1)", "a b c"),
        make_chunk("Article 1(2)", "d e"),
        make_chunk("Article 2", "f g h i"),
    ]
    windows = make_fixed_chunks(chunks, size=4, step=3)

    # 9 words, windows start at 0, 3, 6: the last one reaches the end.
    assert [window["text"] for window in windows] == ["a b c d", "d e f g", "g h i"]
    # The header is not part of the text, references are article level.
    assert windows[0]["references"] == ["Article 1"]
    assert windows[1]["references"] == ["Article 1", "Article 2"]


def test_every_expected_reference_exists_in_the_chunks() -> None:
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    known = {normalize_reference(chunk["reference"]) for chunk in chunks}
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    for question in questions:
        for reference in question["expected"]:
            assert reference in known, f"{question['id']}: unknown {reference!r}"
