"""Tests for parsing the consolidated AI Act HTML."""

from pathlib import Path

import pytest

from ai_act_agent.parse import (
    Annex,
    Article,
    clean_text,
    parse_annexes,
    parse_articles,
)

CONSOLIDATED_FILE = Path("data/raw/ai_act_consolidated_2026-07-27.html")


@pytest.fixture(scope="module")
def articles() -> list[Article]:
    """Parse the real consolidated text once for all tests of this file."""
    return parse_articles(CONSOLIDATED_FILE.read_bytes())


def test_clean_text_collapses_whitespace() -> None:
    assert clean_text("  Article \n  5 ") == "Article 5"


def test_finds_all_119_articles(articles: list[Article]) -> None:
    assert len(articles) == 119


def test_articles_are_in_text_order(articles: list[Article]) -> None:
    assert articles[0]["number"] == "1"
    assert articles[-1]["number"] == "113"


def test_keeps_article_numbers_with_a_letter(
    articles: list[Article],
) -> None:
    numbers = {article["number"] for article in articles}
    assert {"4a", "60a", "75a"} <= numbers


def test_article_5_title(articles: list[Article]) -> None:
    by_number = {article["number"]: article for article in articles}
    assert by_number["5"]["title"] == "Prohibited AI practices"


def test_titles_have_no_modification_markers(
    articles: list[Article],
) -> None:
    assert all("▼" not in article["title"] for article in articles)


def test_every_article_has_the_text_version(
    articles: list[Article],
) -> None:
    assert all(article["version"] == "2026-07-27" for article in articles)


def test_article_5_paragraph_numbers(articles: list[Article]) -> None:
    by_number = {article["number"]: article for article in articles}
    numbers = [p["number"] for p in by_number["5"]["paragraphs"]]
    assert numbers[:4] == ["1", "1a", "1b", "2"]


def test_article_6_paragraph_2_refers_to_annex_iii(articles: list[Article]) -> None:
    by_number = {article["number"]: article for article in articles}
    paragraphs = {p["number"]: p["text"] for p in by_number["6"]["paragraphs"]}
    assert "Annex III shall be considered to be high-risk" in paragraphs["2"]


def test_paragraph_text_does_not_repeat_its_number(articles: list[Article]) -> None:
    by_number = {article["number"]: article for article in articles}
    first = by_number["5"]["paragraphs"][0]
    assert first["text"].startswith("The following AI practices shall be prohibited")


def test_unnumbered_article_has_one_paragraph(articles: list[Article]) -> None:
    by_number = {article["number"]: article for article in articles}
    paragraphs = by_number["3"]["paragraphs"]
    assert len(paragraphs) == 1
    assert paragraphs[0]["number"] is None


def test_paragraphs_are_not_empty_and_unique(articles: list[Article]) -> None:
    for article in articles:
        numbers = [p["number"] for p in article["paragraphs"]]
        assert article["paragraphs"], f"Article {article['number']} is empty"
        assert all(p["text"] for p in article["paragraphs"])
        assert len(numbers) == len(set(numbers))


def test_paragraph_texts_have_no_modification_markers(
    articles: list[Article],
) -> None:
    for article in articles:
        assert all("▼" not in p["text"] for p in article["paragraphs"])


@pytest.fixture(scope="module")
def annexes() -> list[Annex]:
    """Parse the annexes of the real consolidated text once."""
    return parse_annexes(CONSOLIDATED_FILE.read_bytes())


def test_finds_all_14_annexes_in_order(annexes: list[Annex]) -> None:
    expected = ["I", "II", "III", "IV", "V", "VI", "VII"]
    expected += ["VIII", "IX", "X", "XI", "XII", "XIII", "XIV"]
    assert [annex["number"] for annex in annexes] == expected


def test_annex_iii_lists_the_8_high_risk_areas(annexes: list[Annex]) -> None:
    by_number = {annex["number"]: annex for annex in annexes}
    points = {p["number"]: p["text"] for p in by_number["III"]["points"]}
    assert [n for n in points if n is not None] == [str(i) for i in range(1, 9)]
    assert points["1"].startswith("Biometrics")
    assert points["4"].startswith("Employment")


def test_annex_i_reflects_the_2026_amendment(annexes: list[Annex]) -> None:
    by_number = {annex["number"]: annex for annex in annexes}
    numbers = [p["number"] for p in by_number["I"]["points"]]
    # Section A, point 1 was deleted and point 21 added by Regulation (EU) 2026/1744
    assert "1" not in numbers
    assert "21" in numbers


def test_annex_point_numbers_are_unique_within_a_section(
    annexes: list[Annex],
) -> None:
    for annex in annexes:
        keys = [(p["section"], p["number"]) for p in annex["points"]]
        assert len(keys) == len(set(keys)), f"Annex {annex['number']}"


def test_annex_points_are_not_empty_and_have_no_markers(
    annexes: list[Annex],
) -> None:
    for annex in annexes:
        assert annex["points"], f"Annex {annex['number']} is empty"
        for point in annex["points"]:
            assert point["text"]
            assert "▼" not in point["text"]
