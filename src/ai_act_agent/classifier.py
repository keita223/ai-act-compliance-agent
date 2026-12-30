"""Classify an AI system under the AI Act: the LLM checks, the code decides.

The LLM is good at understanding a free-text description ("it ranks CVs" is an
Annex III use case). Fixed legal rules (a prohibited practice stays prohibited,
profiling blocks the Article 6(3) derogation...) are better applied by code:
deterministic, testable without an LLM, and easy to explain.
"""

import argparse
import json
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.disclaimer import LEGAL_DISCLAIMER
from ai_act_agent.llm import LLMResponse, call_llm_json
from ai_act_agent.references import (
    ReferenceText,
    build_reference_texts,
    get_reference_text,
)

Answer = Literal["yes", "no", "uncertain"]
RiskLevel = Literal[
    "out_of_scope",
    "prohibited",
    "high_risk",
    "limited_risk",
    "minimal_risk",
    "needs_more_information",
]

# The classification criteria are a known, finite list: always give their
# current text, so the model never relies on its (possibly outdated) memory.
CORE_REFERENCES = [
    "Article 2",
    "Article 5",
    "Article 6",
    "Annex I",
    "Annex III",
    "Article 50",
]
TEXT_VERSION = "consolidated text of 27 July 2026 (Regulation (EU) 2024/1689)"
# 7 checks with quotes and reasoning: usually ~900 tokens, but measured once
# above 2,048 (answer cut, evaluation case t20).
CLASSIFY_MAX_TOKENS = 4096


class Check(BaseModel):
    """The LLM's answer to one classification criterion.

    Field order matters: the model writes the JSON token by token, in this
    order. Evidence and reasoning come first, the answer last, so the answer
    follows the reasoning (measured on dev case d07: with "applies" first, the
    model answered "no", then reasoned its way to "IS prohibited").
    """

    reference: str | None = Field(
        description='Most precise reference, e.g. "Annex III, point 4", or null'
    )
    quote: str | None = Field(
        description="Short verbatim quote from the provided legal text, or null"
    )
    reasoning: str = Field(
        description="One or two sentences, written BEFORE deciding the answer"
    )
    applies: Answer = Field(description="The conclusion of the reasoning above")


class ClassificationChecks(BaseModel):
    """The checklist the LLM fills. Field descriptions are part of the prompt."""

    out_of_scope: Check = Field(
        description="Article 2: is the system excluded from the Regulation "
        "(e.g. exclusively military, pure scientific research)?"
    )
    prohibited: Check = Field(description="Article 5: is it a prohibited AI practice?")
    annex_i_high_risk: Check = Field(
        description="Article 6(1): safety component of (or itself) a product "
        "covered by Annex I legislation and requiring third-party conformity "
        "assessment?"
    )
    annex_iii_use_case: Check = Field(
        description="Article 6(2): is it intended for a use case listed in Annex III?"
    )
    derogation_6_3: Check = Field(
        description="Article 6(3): is one of the conditions (a) to (d) met "
        "(narrow procedural task, improving a completed human activity, "
        "detecting decision patterns, preparatory task)?"
    )
    profiling: Check = Field(
        description="Does the system perform profiling of natural persons "
        "(last sentence of Article 6(3))?"
    )
    transparency: Check = Field(
        description="Article 50: does a transparency obligation apply "
        "(interaction with people, generated content, emotion recognition or "
        "biometric categorisation, deep fakes)?"
    )
    missing_information: list[str] = Field(
        description="Questions to ask the user when an answer is 'uncertain'"
    )


@dataclass(frozen=True)
class Classification:
    """Result of `classify`: the decision, the evidence and the LLM calls."""

    risk_level: RiskLevel
    transparency_obligations: bool  # cumulative with other levels (Art. 50(6))
    checks: ClassificationChecks
    attempts: list[LLMResponse]


def decide_risk_level(checks: ClassificationChecks) -> tuple[RiskLevel, bool]:
    """Apply the AI Act decision order to the checks (no LLM).

    The first rule that applies wins. Returns the risk level and whether
    Article 50 transparency obligations apply on top of it.
    """
    level = _decide_level(checks)
    transparency = checks.transparency.applies == "yes" and level not in (
        "out_of_scope",
        "prohibited",
    )
    return level, transparency


def _decide_level(checks: ClassificationChecks) -> RiskLevel:
    """The decision order itself; one `if` per rule, in the order of the Act."""
    scope = checks.out_of_scope.applies
    prohibited = checks.prohibited.applies
    annex_i = checks.annex_i_high_risk.applies
    annex_iii = checks.annex_iii_use_case.applies
    derogation = checks.derogation_6_3.applies
    profiling = checks.profiling.applies

    # 1-3. Scope (Article 2) and prohibited practices (Article 5) come first.
    if scope == "yes":
        return "out_of_scope"
    if prohibited == "yes":
        return "prohibited"
    if "uncertain" in (scope, prohibited):
        return "needs_more_information"

    # 4. High-risk through Annex I (Article 6(1)).
    if annex_i == "yes":
        return "high_risk"

    # 5. High-risk through Annex III (Article 6(2)), unless the 6(3) derogation.
    if annex_iii == "yes":
        # Profiling: always high-risk (last sentence of Article 6(3)).
        # No derogation: high-risk, whether or not there is profiling.
        if profiling == "yes" or derogation == "no":
            return "high_risk"
        # The derogation is only possible if it applies AND there is no profiling.
        if "uncertain" in (derogation, profiling):
            return "needs_more_information"
        # derogation applies and no profiling: not high-risk, go on

    # 6. We cannot rule out high-risk.
    if "uncertain" in (annex_i, annex_iii):
        return "needs_more_information"

    # 7-8. Transparency obligations (Article 50), otherwise minimal risk.
    if checks.transparency.applies == "yes":
        return "limited_risk"
    return "minimal_risk"


def build_legal_context(texts: dict[str, ReferenceText]) -> str:
    """Current text of the core references, each with its reference and version."""
    blocks = [f"AI Act — {TEXT_VERSION}."]
    for reference in CORE_REFERENCES:
        entry = get_reference_text(reference, texts)
        blocks.append(f"### {entry['reference']} — {entry['title']}\n{entry['text']}")
    return "\n\n".join(blocks)


SYSTEM_PROMPT = f"""You classify AI systems under the EU AI Act.

Rules:
- Use ONLY the legal text provided in the message ({TEXT_VERSION}).
  It may contain recent amendments: it takes precedence over what you remember.
- For each check, give the most precise reference and a short quote copied
  word for word from the provided text, then your reasoning, and only then
  the answer ("applies"), which must follow from that reasoning.
- Answer "uncertain" when the description does not allow a conclusion, and
  add the question to ask in "missing_information". Never guess.
- Judge the system as described; do not assume extra features."""


def classify(
    description: str,
    texts: dict[str, ReferenceText],
    **llm_options: object,
) -> Classification:
    """Fill the checklist with the LLM, then decide the risk level in code.

    Args:
        description: Free-text description of the AI system.
        texts: Reference texts from `build_reference_texts`.
        **llm_options: Passed to `call_llm_json` (providers, client_factory...).
    """
    user = f"{build_legal_context(texts)}\n\n## AI system to classify\n{description}"
    result = call_llm_json(
        SYSTEM_PROMPT,
        user,
        ClassificationChecks,
        max_tokens=CLASSIFY_MAX_TOKENS,
        **llm_options,
    )
    level, transparency = decide_risk_level(result.value)
    return Classification(
        risk_level=level,
        transparency_obligations=transparency,
        checks=result.value,
        attempts=result.attempts,
    )


def main() -> None:
    """Classify a description from the command line (manual check)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", help="Description of the AI system")
    args = parser.parse_args()

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    result = classify(args.description, build_reference_texts(chunks))

    print(f"Risk level: {result.risk_level}")
    print(f"Transparency obligations (Art. 50): {result.transparency_obligations}")
    for name, check in result.checks:
        if isinstance(check, Check):  # skip missing_information (a list)
            print(f"- {name}: {check.applies} | {check.reference} | {check.quote}")
    for question in result.checks.missing_information:
        print(f"? {question}")
    last = result.attempts[-1]
    print(
        f"({last.provider}/{last.model}, attempts: {len(result.attempts)}, "
        f"{last.latency_s:.1f} s)"
    )
    print(LEGAL_DISCLAIMER)


if __name__ == "__main__":
    main()
