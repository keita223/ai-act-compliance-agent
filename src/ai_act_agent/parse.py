"""Parse the consolidated AI Act HTML into structured articles."""

import json
import re
from pathlib import Path
from typing import TypedDict

from bs4 import BeautifulSoup, Tag

TEXT_VERSION = "2026-07-27"
RAW_FILE = Path("data/raw/ai_act_consolidated_2026-07-27.html")
OUTPUT_FILE = Path("data/processed/ai_act_articles.json")

# Matches article ids such as "art_5" or "art_4a", but not "art_5.tit_1"
ARTICLE_ID = re.compile(r"^art_\d+[a-z]?$")

# Matches paragraph numbers such as "1." or "1a.", but not quoted ones like "‘12."
# (those belong to text quoted from another regulation)
PARAGRAPH_NUMBER = re.compile(r"^(\d+[a-z]?)\.$")

# Blocks holding the article heading and title, not its content
HEADING_CLASSES = {"title-article-norm", "eli-title"}


class Paragraph(TypedDict):
    """One paragraph of an article. number is None for unnumbered text."""

    number: str | None
    text: str


class Article(TypedDict):
    """One article of the AI Act."""

    number: str
    title: str
    version: str
    paragraphs: list[Paragraph]


def clean_text(text: str) -> str:
    """Replace every run of whitespace with one space and strip both ends.

    Example: "  Article \n  5 " -> "Article 5"
    """
    return re.sub(r"\s+", " ", text).strip()


def remove_modification_markers(soup: BeautifulSoup) -> None:
    """Delete every element with the class "modref" (markers like ▼M1)."""
    for marker in soup.find_all(class_="modref"):
        marker.decompose()


def paragraph_number(block: Tag) -> str | None:
    """Return the number of the paragraph that starts with this block, if any.

    A paragraph starts with <div class="norm"><span class="no-parag">1a. </span>.
    """
    if block.name != "div" or block.get("class") != ["norm"]:
        return None
    number_span = block.find("span", class_="no-parag", recursive=False)
    if number_span is None:
        return None
    match = PARAGRAPH_NUMBER.match(clean_text(number_span.get_text()))
    return match.group(1) if match else None


def parse_paragraphs(article: Tag) -> list[Paragraph]:
    """Split an article into its paragraphs, in the order of the text.

    Blocks that follow a numbered paragraph (sub-paragraphs, lists) are added
    to it. Text before the first numbered paragraph, or in articles without
    numbered paragraphs (e.g. Article 3), goes into a paragraph numbered None.
    """
    paragraphs: list[Paragraph] = []
    for block in article.find_all(recursive=False):
        if HEADING_CLASSES & set(block.get("class", [])):
            continue
        text = clean_text(block.get_text(" "))
        if not text:
            continue

        number = paragraph_number(block)
        if number is not None:
            text = text.removeprefix(f"{number}.").strip()
            paragraphs.append({"number": number, "text": text})
        elif paragraphs:
            paragraphs[-1]["text"] += " " + text
        else:
            paragraphs.append({"number": None, "text": text})
    return paragraphs


def parse_article(article: Tag) -> Article:
    """Return the article's number, title, text version and paragraphs.

    Example: {"number": "5", "title": "Prohibited AI practices",
              "version": "2026-07-27", "paragraphs": [...]}
    """
    heading = article.find("p", class_="title-article-norm")
    title = article.find("p", class_="stitle-article-norm")

    heading_text = clean_text(heading.get_text(" "))
    number = heading_text.removeprefix("Article ").strip()

    return {
        "number": number,
        "title": clean_text(title.get_text(" ")),
        "version": TEXT_VERSION,
        "paragraphs": parse_paragraphs(article),
    }


def parse_articles(html: bytes) -> list[Article]:
    """Return one dictionary per article, in the order of the text."""
    soup = BeautifulSoup(html, "html.parser")
    remove_modification_markers(soup)
    articles = soup.find_all("div", id=ARTICLE_ID)
    return [parse_article(article) for article in articles]


def main() -> None:
    """Parse the consolidated text and write the articles to a JSON file."""
    articles = parse_articles(RAW_FILE.read_bytes())
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(articles, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(articles)} articles to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
