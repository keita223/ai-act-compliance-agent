"""Look up the exact text of an AI Act reference (base of the citation guardrail).

Semantic search finds passages that are *close* to a question. This module
answers another question: does this reference exist, and what does it say
exactly? It must be able to say "no": it never returns "the closest" one.
"""

import re
from collections import defaultdict
from typing import TypedDict

from ai_act_agent.chunking import Chunk

# "art. 6 (2)", "Article 4a", "ARTICLE 6(1a)": a word, a number, an optional paragraph
ARTICLE_INPUT = re.compile(
    r"^art(?:icle)?\.?\s*(\d+[a-z]?)\s*(?:\(\s*(\w+)\s*\))?$", re.IGNORECASE
)
# "annexe iii point 4", "Annex XI, Section 2, point 1", "annex VIII section a"
ANNEX_INPUT = re.compile(
    r"^annexe?\s+([ivxlc]+)"
    r"(?:\s*,?\s*section\s+(\w+))?"
    r"(?:\s*,?\s*point\s+(\w+))?$",
    re.IGNORECASE,
)


class ReferenceText(TypedDict):
    reference: str  # canonical form, e.g. "Article 6(2)"
    title: str  # e.g. "Classification rules for high-risk AI systems"
    text: str  # exact text, parts joined in order, without headers


def normalize_reference_input(raw: str) -> str:
    """Bring a reference written by a user or an LLM to the canonical form.

    Tolerant on the form only:
      "art. 6 (2)"          -> "Article 6(2)"
      "ARTICLE 4a"          -> "Article 4a"
      "annexe iii point 4"  -> "Annex III, point 4"
    It never changes numbers: "Article 50(9)" stays "Article 50(9)".
    Text that matches no rule is returned with clean spaces (the lookup
    will then fail with a clear error).
    """
    text = " ".join(raw.split())  # strip and collapse spaces

    article = ARTICLE_INPUT.match(text)
    if article:
        number, paragraph = article.groups()
        reference = f"Article {number.lower()}"
        return reference + (f"({paragraph.lower()})" if paragraph else "")

    annex = ANNEX_INPUT.match(text)
    if annex:
        number, section, point = annex.groups()
        reference = f"Annex {number.upper()}"
        if section:
            reference += f", Section {section.upper()}"
        if point:
            reference += f", point {point}"
        return reference

    return text


def split_header(chunk: Chunk) -> tuple[str, str]:
    """Return (title, body) of a chunk. The title is "" when there is none."""
    header, body = chunk["text"].split("\n", 1)
    _, _, title = header.partition(" — ")
    return title, body


def document_reference(reference: str) -> str:
    """The whole article or annex a reference belongs to.

    "Article 6(2)" -> "Article 6", "Annex III, point 4" -> "Annex III"
    """
    if reference.startswith("Article"):
        return reference.split("(")[0]
    return reference.split(",")[0]


def build_reference_texts(chunks: list[Chunk]) -> dict[str, ReferenceText]:
    """Map every reference to its exact text.

    Three levels:
      - each chunk reference ("Article 6(2)", "Annex III, point 4"), parts joined
      - each whole article ("Article 6"): all its paragraphs, in order
      - each whole annex ("Annex III"): all its points, in order
    """
    # 1) Join the parts of each reference, in the original order.
    parts: dict[str, list[str]] = defaultdict(list)
    titles: dict[str, str] = {}
    for chunk in chunks:
        title, body = split_header(chunk)
        parts[chunk["reference"]].append(body)
        titles[chunk["reference"]] = title

    texts: dict[str, ReferenceText] = {
        reference: {
            "reference": reference,
            "title": titles[reference],
            # Parts were cut between sentences: a space puts them back together.
            "text": " ".join(bodies),
        }
        for reference, bodies in parts.items()
    }

    # 2) Whole articles and annexes: every sub-reference, labelled, in order.
    members: dict[str, list[str]] = defaultdict(list)
    for reference in texts:  # dicts keep insertion order
        members[document_reference(reference)].append(reference)

    for document, references in members.items():
        if references == [document]:
            continue  # e.g. "Article 3" has no numbered paragraphs: already there
        texts[document] = {
            "reference": document,
            "title": titles[references[0]],
            "text": "\n\n".join(
                f"{reference}\n{texts[reference]['text']}" for reference in references
            ),
        }
    return texts


def get_reference_text(raw: str, texts: dict[str, ReferenceText]) -> ReferenceText:
    """Return the text of a reference, or raise KeyError if it does not exist.

    Exact lookup after normalization: never "the closest one".
    """
    reference = normalize_reference_input(raw)
    if reference not in texts:
        raise KeyError(reference)
    return texts[reference]
