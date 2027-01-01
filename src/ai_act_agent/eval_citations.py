"""Measure the citations of saved pipeline results (no LLM call).

Three families, counted separately:
- references: every "reference" field (classifier checks, audit assessments);
- legal quotes: classifier "quote" and audit "applicability_quote", checked
  against the text of the reference they come with;
- free text: references mentioned in reasoning, requirements, questions,
  actions and the summary.

Usage:
    uv run python -m ai_act_agent.eval_citations RESULTS_FILE
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.citations import (
    best_similarity,
    check_quote,
    check_reference,
    parse_reference,
    references_in_text,
)
from ai_act_agent.references import ReferenceText, build_reference_texts

MAX_EXAMPLES = 5
GOOD = {"references": "exists", "quotes": "faithful", "free_text": "exists"}


def collect_citations(record: dict) -> dict[str, list]:
    """All citations of one result record.

    Returns:
        {"references": [reference, ...],
         "quotes": [(source, reference, quote), ...],  # source: "classifier"/"audit"
         "free_text": [text, ...]}
    Checks are a dict of name -> check (skip "missing_information", a list).
    """
    references: list[str] = []
    quotes: list[tuple[str, str, str]] = []
    free_text: list[str] = []

    for check in (record.get("checks") or {}).values():
        if not isinstance(check, dict):  # missing_information is a list
            continue
        if check.get("reference"):
            references.append(check["reference"])
            if check.get("quote"):
                quotes.append(("classifier", check["reference"], check["quote"]))
        free_text.append(check.get("reasoning") or "")

    for assessment in record.get("assessments", []):
        references.append(assessment["reference"])
        if assessment.get("applicability_quote"):
            quotes.append(
                ("audit", assessment["reference"], assessment["applicability_quote"])
            )
        for field in ("requirement", "reasoning", "question"):
            free_text.append(assessment.get(field) or "")

    report = record.get("report") or {}
    free_text.append(report.get("summary") or "")
    free_text += [action["action"] for action in report.get("actions", [])]

    return {
        "references": references,
        "quotes": quotes,
        "free_text": [text for text in free_text if text.strip()],
    }


def measure(results: dict[str, dict], texts: dict[str, ReferenceText]) -> dict:
    """Counts per status, for the 3 families, over all "ok" records.

    Returns:
        {"references": Counter(status), "quotes": {source: Counter(status)},
         "free_text": Counter(status), "examples": {status: [up to 5 examples]}}
    Examples of failures keep case id, reference, quote and best_similarity.
    """
    references: Counter = Counter()
    quotes: dict[str, Counter] = {"classifier": Counter(), "audit": Counter()}
    free_text: Counter = Counter()
    examples: dict[str, list[dict]] = {}

    def keep(status: str, example: dict) -> None:
        bucket = examples.setdefault(status, [])
        if len(bucket) < MAX_EXAMPLES:
            bucket.append(example)

    for case_id, record in sorted(results.items()):
        if record.get("status") != "ok":
            continue
        citations = collect_citations(record)

        for reference in citations["references"]:
            status = check_reference(reference, texts)
            references[status] += 1
            if status != "exists":
                keep(f"reference {status}", {"case": case_id, "reference": reference})

        for source, reference, quote in citations["quotes"]:
            status = check_quote(quote, reference, texts)
            quotes[source][status] += 1
            if status != "faithful":
                anchor = parse_reference(reference).anchor
                text = texts[anchor]["text"] if anchor in texts else ""
                keep(
                    f"quote {status}",
                    {
                        "case": case_id,
                        "source": source,
                        "reference": reference,
                        "quote": quote[:200],
                        "similarity": best_similarity(quote, text),
                    },
                )

        for text in citations["free_text"]:
            for reference in references_in_text(text):
                status = check_reference(reference, texts)
                free_text[status] += 1
                if status != "exists":
                    keep(
                        f"free text {status}",
                        {"case": case_id, "reference": reference, "text": text[:200]},
                    )

    return {
        "references": references,
        "quotes": quotes,
        "free_text": free_text,
        "examples": examples,
    }


def print_counter(name: str, counter: Counter, good: str) -> None:
    """One line per status, with the rate; the good status first."""
    total = sum(counter.values())
    print(f"{name}: {total}")
    for status in sorted(counter, key=lambda s: (s != good, s)):
        print(f"  {status:<14} {counter[status]:>5}  {counter[status] / total:6.1%}")


def print_measure(numbers: dict) -> None:
    """Readable summary: for each family, count and rate per status."""
    print_counter("References (fields)", numbers["references"], GOOD["references"])
    for source, counter in numbers["quotes"].items():
        print_counter(f"Legal quotes ({source})", counter, GOOD["quotes"])
    print_counter("References in free text", numbers["free_text"], GOOD["free_text"])
    print("\nExamples of failures:")
    for status, items in sorted(numbers["examples"].items()):
        print(f"- {status}:")
        for item in items:
            print(f"    {json.dumps(item, ensure_ascii=False)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="A pipeline results file")
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    print_measure(measure(results, build_reference_texts(chunks)))


if __name__ == "__main__":
    main()
