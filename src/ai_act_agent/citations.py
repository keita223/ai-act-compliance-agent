"""Citation guardrail: does a reference exist, and is a quote really in it?

Used twice, with the same functions:
- offline, to measure the citations of saved results (eval_citations.py);
- online, in the writer, so that an unverified legal quote never reaches the
  report.

Never "the closest one": a reference exists or not, a quote is in the text or
not. A different format is not an invention: "Article 5(1), point (c)" is
checked as "Article 5(1)" + sub-point "(c)" found in its text.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

from ai_act_agent.references import (
    ReferenceText,
    document_reference,
    normalize_reference_input,
)

ReferenceStatus = Literal["exists", "unknown", "bad_subpoint", "external"]
QuoteStatus = Literal[
    "faithful",  # in the text of the cited reference
    "wrong_paragraph",  # in the same article or annex, another paragraph
    "misattributed",  # only in another article or annex
    "unfaithful",  # nowhere in the Act: rewritten or invented
    "too_short",  # no piece long enough to prove anything
    "unchecked",  # the reference itself cannot be checked
]

# Pieces of a quote split on ellipses; shorter pieces prove nothing ("(a)").
# Also "(...)" and editorial brackets: "[list of points (a) to (h)]" is the
# model's own words, not a quote (the Act itself uses no square brackets).
ELLIPSIS = re.compile(r"\[[^\]]*\]|\(\s*(?:\.\.\.|…)\s*\)|\.\.\.|…")
MIN_PIECE_CHARS = 12
# "Article 35 of Regulation (EU) 2016/679" is another law, not the AI Act.
OTHER_LAW = re.compile(r"^\s*of\s+(?:Regulation|Directive|Decision)\b", re.IGNORECASE)
# "Article 6(1) and Annex I, Section A, point 4": two references in one field.
SEVERAL = re.compile(r"\s+and\s+|\s*;\s*")
# Article or annex references inside free text (reasoning, actions, summary).
REFERENCE_IN_TEXT = re.compile(
    r"\bArticle\s+\d+[a-z]?(?:\(\w+\))*"
    r"|\bAnnex\s+[IVXLC]+(?:,\s*Section\s+\w+)?(?:,\s*point\s+\d+(?:\(\w+\))?)?",
)


# "second subparagraph", "first sentence": below what the index knows.
QUALIFIER = re.compile(
    r",?\s*\b(?:first|second|third|fourth|fifth|last)\s+"
    r"(?:subparagraph|sentence)\b",
    re.IGNORECASE,
)
ARTICLE_PARTS = re.compile(r"^art(?:icle)?\.?\s*(\d+[a-z]?)(.*)$", re.IGNORECASE)
ANNEX_PARTS = re.compile(r"^annexe?\s+([ivxlc]+)\b(.*)$", re.IGNORECASE)
SECTION = re.compile(r"section\s+(\w+)", re.IGNORECASE)
# "(c)", "point (c)", "point 5": the labels below an article or annex number.
LABEL = re.compile(r"\(\s*(\w+)\s*\)|point\s+(\w+)", re.IGNORECASE)
PARAGRAPH = re.compile(r"^\d+[a-z]?$")
TYPOGRAPHIC = str.maketrans(
    {"’": "'", "‘": "'", "“": '"', "”": '"', "«": '"', "»": '"'}
)
EDGE_PUNCTUATION = " .,;:\"'"
SIMILARITY_STEP_WORDS = 3


@dataclass(frozen=True)
class ParsedReference:
    """A reference split into what the index knows and what is below it."""

    anchor: str  # indexed reference, e.g. "Article 5(1)", "Annex III, point 5"
    subpoints: tuple[str, ...]  # e.g. ("(c)",) or ("(h)", "(iii)")


def parse_reference(raw: str) -> ParsedReference:
    """Split a reference written by an LLM into anchor + sub-points.

    Examples:
        "Article 5(1), point (c)"        -> Article 5(1) + ("(c)",)
        "Article 5(1)(h)(iii)"           -> Article 5(1) + ("(h)", "(iii)")
        "Annex III, point 5, point (a)"  -> Annex III, point 5 + ("(a)",)
        "Annex III, point 4(a)"          -> Annex III, point 4 + ("(a)",)
        "Article 6(3), second subparagraph" -> Article 6(3) + ()
        "art. 6 (2)"                     -> Article 6(2) + ()
    Qualifiers like "first subparagraph" are dropped (not indexed).
    """
    text = QUALIFIER.sub("", " ".join(raw.split())).strip(" ,")

    article = ARTICLE_PARTS.match(text)
    if article:
        number, rest = article.groups()
        labels = [a or b for a, b in LABEL.findall(rest)]
        anchor = f"Article {number}"
        # The first label is a paragraph only if it is a number: "5(1)", "6(1a)".
        if labels and PARAGRAPH.match(labels[0]):
            anchor += f"({labels.pop(0)})"
        return ParsedReference(
            normalize_reference_input(anchor), tuple(f"({x.lower()})" for x in labels)
        )

    annex = ANNEX_PARTS.match(text)
    if annex:
        number, rest = annex.groups()
        anchor = f"Annex {number}"
        section = SECTION.search(rest)
        if section:
            anchor += f", Section {section.group(1)}"
            rest = rest[section.end() :]
        labels = [a or b for a, b in LABEL.findall(rest)]
        # The index goes down to "point 5"; letters below it are sub-points.
        if labels and labels[0].isdigit():
            anchor += f", point {labels.pop(0)}"
        return ParsedReference(
            normalize_reference_input(anchor), tuple(f"({x.lower()})" for x in labels)
        )

    return ParsedReference(normalize_reference_input(text), ())


def check_reference(raw: str, texts: dict[str, ReferenceText]) -> ReferenceStatus:
    """ "exists", "unknown" (anchor not in the Act), "bad_subpoint" (anchor
    exists but e.g. "(z)" is not in its text) or "external" (another law, e.g.
    "Article 35 of Regulation (EU) 2016/679": not checked)."""
    if re.search(r"\bof\s+(?:Regulation|Directive|Decision)\b", raw, re.IGNORECASE):
        return "external"
    parts = [part for part in SEVERAL.split(raw) if part.strip()]
    if len(parts) > 1:  # each one must exist; the worst status wins
        statuses = [check_reference(part, texts) for part in parts]
        return next((s for s in statuses if s != "exists"), "exists")
    parsed = parse_reference(raw)
    anchor, subpoints = parsed.anchor, parsed.subpoints
    if anchor not in texts:
        document = document_reference(anchor)
        has_paragraphs = any(key.startswith(document + "(") for key in texts)
        # "Article 3(49)(c)": Article 3 has points, not paragraphs, so "(49)"
        # is a sub-point of the whole article.
        if (
            anchor.startswith(document + "(")
            and document in texts
            and not has_paragraphs
        ):
            anchor, subpoints = document, (anchor[len(document) :], *subpoints)
        # "Annex I, Section A": only the points of the section are indexed.
        elif not subpoints and any(key.startswith(anchor + ",") for key in texts):
            return "exists"
        else:
            return "unknown"
    text = texts[anchor]["text"]
    for subpoint in subpoints:
        if subpoint not in text:  # e.g. "(c)" must appear in the anchor text
            return "bad_subpoint"
    return "exists"


def normalize_text(text: str) -> str:
    """Lowercase, typographic quotes -> plain ones, whitespace collapsed."""
    return " ".join(text.translate(TYPOGRAPHIC).split()).lower()


def quote_pieces(quote: str) -> list[str]:
    """Normalized pieces of a quote, split on ellipses, long enough to count."""
    pieces = [
        normalize_text(piece).strip(EDGE_PUNCTUATION) for piece in ELLIPSIS.split(quote)
    ]
    return [piece for piece in pieces if len(piece) >= MIN_PIECE_CHARS]


def quote_in_text(quote: str, text: str) -> bool:
    """True if every piece of the quote (split on ellipses) is in the text, in
    order. Pieces shorter than MIN_PIECE_CHARS are ignored; a quote with no
    long enough piece is not a proof: False."""
    pieces = quote_pieces(quote)
    if not pieces:
        return False

    haystack, start = normalize_text(text), 0
    for piece in pieces:  # each piece, after the previous one
        found = haystack.find(piece, start)
        if found == -1:
            return False
        start = found + len(piece)
    return True


def check_quote(
    quote: str, reference: str, texts: dict[str, ReferenceText]
) -> QuoteStatus:
    """See QuoteStatus. The text of a reference is the text of its anchor
    (sub-points included); several references in one field are not checked.
    """
    if check_reference(reference, texts) != "exists" or SEVERAL.search(reference):
        return "unchecked"
    if not quote_pieces(quote):
        return "too_short"
    anchor = parse_reference(reference).anchor
    if quote_in_text(quote, texts[anchor]["text"]):
        return "faithful"
    if quote_in_text(quote, texts[document_reference(anchor)]["text"]):
        return "wrong_paragraph"
    # Only on failure: is it a real sentence of another provision?
    # Whole articles and annexes are enough (they contain their paragraphs).
    for key, value in texts.items():
        if key == document_reference(key) and quote_in_text(quote, value["text"]):
            return "misattributed"
    return "unfaithful"


def best_similarity(quote: str, text: str) -> float:
    """Diagnostic only (never a verdict): how close the quote is to the most
    similar passage of the same length in the text, from 0 to 1."""
    quote_words = normalize_text(ELLIPSIS.sub(" ", quote)).split()
    text_words = normalize_text(text).split()
    if not quote_words or not text_words:
        return 0.0
    target = " ".join(quote_words)
    size = len(quote_words)
    best = 0.0
    for start in range(0, max(1, len(text_words) - size + 1), SIMILARITY_STEP_WORDS):
        window = " ".join(text_words[start : start + size])
        best = max(best, SequenceMatcher(None, target, window).ratio())
    return round(best, 3)


def cites_only_real_references(text: str, texts: dict[str, ReferenceText]) -> bool:
    """True if every AI Act reference mentioned in the text exists."""
    return all(
        check_reference(reference, texts) == "exists"
        for reference in references_in_text(text)
    )


def references_in_text(text: str) -> list[str]:
    """AI Act references mentioned in free text, without other laws.

    "Article 26(11) and Article 35 of Regulation (EU) 2016/679" -> ["Article 26(11)"]
    """
    found: list[str] = []
    for match in REFERENCE_IN_TEXT.finditer(text):
        if OTHER_LAW.match(text[match.end() :]):
            continue  # e.g. "Article 35 of Regulation (EU) 2016/679"
        found.append(match.group())
    return found
