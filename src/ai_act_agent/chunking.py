"""Split the parsed AI Act into chunks for retrieval."""

import json
import re
from typing import TypedDict

from ai_act_agent.parse import ANNEXES_OUTPUT_FILE, OUTPUT_FILE, Annex, Article
from ai_act_agent.paths import PROCESSED_DIR

# The parsed files written by parse.py
ARTICLES_FILE = OUTPUT_FILE
ANNEXES_FILE = ANNEXES_OUTPUT_FILE
CHUNKS_FILE = PROCESSED_DIR / "ai_act_chunks.json"

# Longest chunk body, in words. Embedding models often stop at 512 tokens
# (about 350-400 English words), so 250 words leaves room for the header.
MAX_WORDS = 250

# A sentence ends with ".", ";" or ":" followed by whitespace
SENTENCE_END = re.compile(r"(?<=[.;:])\s+")

# Short label of an annex section heading, e.g. "A" in "Section A — ..."
SECTION_LABEL = re.compile(r"^Section (\w+)")


class Chunk(TypedDict):
    """One piece of text to embed and retrieve, with its citation."""

    id: str  # stable identifier, e.g. "art_6_par_2"
    reference: str  # human-readable citation, e.g. "Article 6(2)"
    text: str  # context header + text
    version: str  # text version, e.g. "2026-07-27"


def article_reference(article_number: str, paragraph_number: str | None) -> str:
    """Return the citation of an article paragraph.

    Examples: ("6", "2") -> "Article 6(2)"; ("3", None) -> "Article 3"
    """
    if paragraph_number is None:
        return f"Article {article_number}"
    return f"Article {article_number}({paragraph_number})"


def article_chunk_id(article_number: str, paragraph_number: str | None) -> str:
    """Return the chunk id of an article paragraph.

    Examples: ("6", "2") -> "art_6_par_2"; ("3", None) -> "art_3"
    """
    if paragraph_number is None:
        return f"art_{article_number}"
    return f"art_{article_number}_par_{paragraph_number}"


def split_long_text(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split text into parts of at most max_words words, between sentences.

    Short texts are returned as a single part. A sentence longer than
    max_words on its own is cut between words, as a last resort.
    """
    if len(text.split()) <= max_words:
        return [text]

    parts: list[str] = []
    current: list[str] = []  # words of the part being built
    for sentence in SENTENCE_END.split(text):
        words = sentence.split()
        if current and len(current) + len(words) > max_words:
            parts.append(" ".join(current))
            current = []
        current.extend(words)
        while len(current) > max_words:  # a single very long sentence
            parts.append(" ".join(current[:max_words]))
            current = current[max_words:]
    if current:
        parts.append(" ".join(current))
    return parts


def make_chunks(
    chunk_id: str, reference: str, header: str, body: str, version: str
) -> list[Chunk]:
    """Return the chunks of one text: one chunk, or several if the body is long.

    When the body is split, ids get a "_part_N" suffix and keep the same
    reference, since every part belongs to the same legal provision.
    """
    parts = split_long_text(body)
    chunks: list[Chunk] = []
    for index, part in enumerate(parts, start=1):
        part_id = chunk_id if len(parts) == 1 else f"{chunk_id}_part_{index}"
        chunks.append(
            {
                "id": part_id,
                "reference": reference,
                "text": f"{header}\n{part}",
                "version": version,
            }
        )
    return chunks


def make_article_chunks(article: Article) -> list[Chunk]:
    """Return the chunks of an article: one per paragraph, split if too long.

    The text starts with a header line: "<reference> — <article title>".
    """
    chunks: list[Chunk] = []
    for paragraph in article["paragraphs"]:
        reference = article_reference(article["number"], paragraph["number"])
        chunks += make_chunks(
            chunk_id=article_chunk_id(article["number"], paragraph["number"]),
            reference=reference,
            header=f"{reference} — {article['title']}",
            body=paragraph["text"],
            version=article["version"],
        )
    return chunks


def section_label(section: str | None) -> str | None:
    """Return the short label of an annex section heading.

    Examples: "Section A — Information to be ..." -> "A"; None -> None
    """
    if section is None:
        return None
    match = SECTION_LABEL.match(section)
    return match.group(1) if match else section


def annex_reference(annex_number: str, section: str | None, point: str | None) -> str:
    """Return the citation of an annex point.

    Examples: ("III", None, "4") -> "Annex III, point 4";
    ("XI", "Section 2 — ...", "1") -> "Annex XI, Section 2, point 1"
    """
    reference = f"Annex {annex_number}"
    label = section_label(section)
    if label is not None:
        reference += f", Section {label}"
    if point is not None:
        reference += f", point {point}"
    return reference


def annex_chunk_id(annex_number: str, section: str | None, point: str | None) -> str:
    """Return the chunk id of an annex point.

    Examples: ("III", None, "4") -> "anx_III_pt_4";
    ("XI", "Section 2 — ...", "1") -> "anx_XI_sec_2_pt_1"
    """
    chunk_id = f"anx_{annex_number}"
    label = section_label(section)
    if label is not None:
        chunk_id += f"_sec_{label}"
    if point is not None:
        chunk_id += f"_pt_{point}"
    return chunk_id


def make_annex_chunks(annex: Annex) -> list[Chunk]:
    """Return the chunks of an annex: one per point, split if too long."""
    chunks: list[Chunk] = []
    for point in annex["points"]:
        reference = annex_reference(annex["number"], point["section"], point["number"])
        header = (
            reference if annex["title"] is None else f"{reference} — {annex['title']}"
        )
        chunks += make_chunks(
            chunk_id=annex_chunk_id(annex["number"], point["section"], point["number"]),
            reference=reference,
            header=header,
            body=point["text"],
            version=annex["version"],
        )
    return chunks


def build_chunks(articles: list[Article], annexes: list[Annex]) -> list[Chunk]:
    """Return the chunks of all articles, then of all annexes."""
    chunks: list[Chunk] = []
    for article in articles:
        chunks += make_article_chunks(article)
    for annex in annexes:
        chunks += make_annex_chunks(annex)
    return chunks


def main() -> None:
    """Read the parsed articles and annexes and write all chunks to JSON."""
    articles = json.loads(ARTICLES_FILE.read_text(encoding="utf-8"))
    annexes = json.loads(ANNEXES_FILE.read_text(encoding="utf-8"))
    chunks = build_chunks(articles, annexes)
    CHUNKS_FILE.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Saved {len(chunks)} chunks to {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
