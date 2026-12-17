"""Parse the consolidated AI Act HTML into structured articles."""

import json
import re
from pathlib import Path
from typing import TypedDict

from bs4 import BeautifulSoup, Tag

from ai_act_agent.paths import PROCESSED_DIR, RAW_DIR

TEXT_VERSION = "2026-07-27"
RAW_FILE = RAW_DIR / "ai_act_consolidated_2026-07-27.html"
OUTPUT_FILE = PROCESSED_DIR / "ai_act_articles.json"
ANNEXES_OUTPUT_FILE = PROCESSED_DIR / "ai_act_annexes.json"

# Matches article ids such as "art_5" or "art_4a", but not "art_5.tit_1"
ARTICLE_ID = re.compile(r"^art_\d+[a-z]?$")

# Matches annex ids such as "anx_III"
ANNEX_ID = re.compile(r"^anx_[IVX]+$")

# Matches the number at the start of an annex point, e.g. "4." in "4. Employment"
POINT_NUMBER = re.compile(r"^(\d+)\.(?:\s|$)")

# Annex blocks holding the annex number and title, not its content
ANNEX_HEADING_CLASSES = {"title-annex-1", "title-annex-2"}

# Section headings inside an annex, e.g. "Section A — ..." or "1. Introduction"
SECTION_HEADING_CLASS = "title-gr-seq-level-1"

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


class AnnexPoint(TypedDict):
    """One point of an annex, e.g. Annex III, point 4.

    section is the heading of the section the point belongs to (e.g.
    "Section B ..."), or None. number is None for unnumbered text.
    """

    section: str | None
    number: str | None
    text: str


class Annex(TypedDict):
    """One annex of the AI Act. title is None if the annex has no title."""

    number: str
    title: str | None
    version: str
    points: list[AnnexPoint]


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


def point_number(block: Tag) -> str | None:
    """Return the number of the top-level annex point that starts with this block.

    Numbered points appear either as a list item whose first column holds "4."
    or as a block whose text starts with "4. ". Sub-points such as "3.1." or
    "(a)" do not start a new point.
    """
    first_column = block.find("div", class_="grid-list-column-1", recursive=False)
    if first_column is not None:
        text = clean_text(first_column.get_text(" "))
    else:
        text = clean_text(block.get_text(" "))
    match = POINT_NUMBER.match(text)
    return match.group(1) if match else None


def parse_annex_points(annex: Tag) -> list[AnnexPoint]:
    """Split an annex into its points, in the order of the text.

    Works like parse_paragraphs: a numbered block starts a new point and the
    following blocks are added to it. An unnumbered section heading starts a
    new section; the points that follow carry its heading.
    """
    points: list[AnnexPoint] = []
    section: str | None = None
    previous_was_heading = False

    for block in annex.find_all(recursive=False):
        classes = set(block.get("class", []))
        if classes & ANNEX_HEADING_CLASSES:
            continue
        text = clean_text(block.get_text(" "))
        if not text:
            continue

        number = point_number(block)
        is_heading = SECTION_HEADING_CLASS in classes

        if is_heading and number is None:
            # Consecutive headings ("Section 1" + its subtitle) form one section
            section = f"{section} — {text}" if previous_was_heading else text
            previous_was_heading = True
            continue
        previous_was_heading = False

        if number is not None:
            text = text.removeprefix(f"{number}.").strip()
            points.append({"section": section, "number": number, "text": text})
        elif points and points[-1]["section"] == section:
            points[-1]["text"] += " " + text
        else:
            points.append({"section": section, "number": None, "text": text})
    return points


def parse_annex(annex: Tag) -> Annex:
    """Return the annex's number, title, text version and points."""
    headings = annex.find_all("p", class_=list(ANNEX_HEADING_CLASSES))
    number = clean_text(headings[0].get_text(" ")).removeprefix("ANNEX ").strip()
    # The title is the heading after "ANNEX III", whatever its class
    title = clean_text(headings[1].get_text(" ")) if len(headings) > 1 else None

    return {
        "number": number,
        "title": title,
        "version": TEXT_VERSION,
        "points": parse_annex_points(annex),
    }


def parse_annexes(html: bytes) -> list[Annex]:
    """Return one dictionary per annex, in the order of the text."""
    soup = BeautifulSoup(html, "html.parser")
    remove_modification_markers(soup)
    annexes = soup.find_all("div", id=ANNEX_ID)
    return [parse_annex(annex) for annex in annexes]


def write_json(data: list[Article] | list[Annex], path: Path) -> None:
    """Write data to path as readable UTF-8 JSON with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",  # same bytes on Windows and Linux
    )


def main() -> None:
    """Parse the consolidated text and write articles and annexes to JSON."""
    html = RAW_FILE.read_bytes()

    articles = parse_articles(html)
    write_json(articles, OUTPUT_FILE)
    print(f"Saved {len(articles)} articles to {OUTPUT_FILE}")

    annexes = parse_annexes(html)
    write_json(annexes, ANNEXES_OUTPUT_FILE)
    print(f"Saved {len(annexes)} annexes to {ANNEXES_OUTPUT_FILE}")


if __name__ == "__main__":
    main()
