"""Annotated cases for the evaluation of the full pipeline.

Each case is an AI system description with the expected answer, checked in the
consolidated text. "dev" cases may be looked at to fix the prompts; "test"
cases are only run to measure (never to tune).
"""

import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.classifier import RiskLevel
from ai_act_agent.paths import EVAL_DIR
from ai_act_agent.references import (
    ReferenceText,
    build_reference_texts,
    get_reference_text,
)
from ai_act_agent.researcher import Role

CASES_FILE = EVAL_DIR / "pipeline_cases.json"
Split = Literal["dev", "test"]
ExpectedStatus = Literal["met", "gap"]
# decide_risk_level never adds transparency on top of these levels.
NO_TRANSPARENCY_LEVELS = ("out_of_scope", "prohibited", "needs_more_information")


class EvalCase(BaseModel):
    """One annotated case."""

    id: str
    split: Split
    language: Literal["fr", "en"]
    role: Role
    description: str = Field(min_length=20)
    measures: str = ""
    expected_risk_level: RiskLevel
    expected_transparency: bool
    must_find: list[str] = []  # must be among the researched obligations
    must_not_apply: list[str] = []  # if audited, never "applies"
    expected_status: dict[str, ExpectedStatus] = {}  # needs measures
    justification: str
    tags: list[str] = []


def load_cases(path: Path = CASES_FILE, split: Split | None = None) -> list[EvalCase]:
    """Read and validate the cases; keep only one split if asked.

    Raises:
        ValueError: duplicated ids.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw]

    counts = Counter(case.id for case in cases)
    duplicates = sorted(case_id for case_id, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(f"Duplicated case ids: {', '.join(duplicates)}")

    if split is None:
        return cases
    return [case for case in cases if case.split == split]


def check_case(case: EvalCase, texts: dict[str, ReferenceText]) -> list[str]:
    """Consistency rules on one annotation. Returns the problems (empty = OK).

    Rules:
        1. every reference in must_find, must_not_apply and expected_status
           exists in `texts` (use get_reference_text: our own citation guardrail);
        2. expected_status needs measures (a status is judged on the measures);
        3. a reference cannot be both in must_find and must_not_apply;
        4. out_of_scope, prohibited and needs_more_information cases have
           expected_transparency False (see decide_risk_level).
    """
    problems: list[str] = []

    # 1. Our own citation guardrail, applied to the answer key.
    references = [*case.must_find, *case.must_not_apply, *case.expected_status]
    for reference in references:
        try:
            get_reference_text(reference, texts)
        except (KeyError, ValueError):  # unknown, or not a reference at all
            problems.append(f"unknown reference: {reference}")

    # 2. A status is judged on what the user says they do.
    if case.expected_status and not case.measures.strip():
        problems.append("expected_status without measures")

    # 3. "Must be found" and "must not apply" contradict each other.
    for reference in sorted(set(case.must_find) & set(case.must_not_apply)):
        problems.append(f"in must_find and must_not_apply: {reference}")

    # 4. Same rule as decide_risk_level.
    if case.expected_risk_level in NO_TRANSPARENCY_LEVELS and (
        case.expected_transparency
    ):
        problems.append(
            f"expected_transparency must be False for {case.expected_risk_level}"
        )
    return problems


def main() -> None:
    """Validate the file and print a summary (split x level, languages)."""
    cases = load_cases()
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    texts = build_reference_texts(chunks)

    problem_count = 0
    for case in cases:
        for problem in check_case(case, texts):
            print(f"{case.id}: {problem}")
            problem_count += 1
    print(f"{len(cases)} cases, {problem_count} problem(s)")

    for split in ("dev", "test"):
        subset = [case for case in cases if case.split == split]
        levels = Counter(case.expected_risk_level for case in subset)
        languages = Counter(case.language for case in subset)
        with_status = sum(1 for case in subset if case.expected_status)
        print(
            f"\n{split}: {len(subset)} cases, languages {dict(languages)}, "
            f"{with_status} with expected statuses"
        )
        for level, count in levels.most_common():
            print(f"  {level}: {count}")


if __name__ == "__main__":
    main()
