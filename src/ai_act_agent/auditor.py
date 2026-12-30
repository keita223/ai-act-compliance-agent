"""Decide, for each candidate obligation, whether it applies and whether it is met.

The researcher returns candidate provisions, with some noise (close but not
applicable). The auditor checks the conditions of each one, then compares it
with what the user told us. Missing information is never a proof of a gap:
"met" and "gap" need a quote from the user's text, checked by code.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ai_act_agent.classifier import TEXT_VERSION, Classification
from ai_act_agent.llm import LLMResponse, call_llm_json
from ai_act_agent.references import document_reference
from ai_act_agent.researcher import Obligation, Research, Role

Applicability = Literal["applies", "not_applicable", "uncertain"]
Status = Literal["met", "gap", "unknown"]
BATCH_SIZE = 6
# One assessment is ~1,500 characters of JSON: 6 of them do not fit in 2,048
# tokens (measured: answer cut at ~9,500 characters).
AUDIT_MAX_TOKENS = 8192
NOT_ASSESSED = "Not assessed by the model."


class ObligationAssessment(BaseModel):
    """The auditor's verdict on one provision."""

    reference: str = Field(
        description="The reference given, or one of its paragraphs "
        '(e.g. "Article 26(11)") when they carry different obligations'
    )
    applicability: Applicability
    applicability_quote: str | None = Field(
        description="The condition of application, quoted word for word from the "
        "legal text, or null"
    )
    status: Status | None = Field(
        description="met / gap only with evidence; unknown if the user's text says "
        "nothing; null if not applicable"
    )
    evidence_quote: str | None = Field(
        description="Words copied exactly from the description or the measures, or null"
    )
    requirement: str = Field("", description="One sentence: what it requires")
    reasoning: str = Field("", description="One or two sentences")
    question: str | None = Field(
        description="Question to ask the user when status or applicability is unclear"
    )

    @field_validator("status", mode="before")
    @classmethod
    def null_text_means_none(cls, value: object) -> object:
        """Small models sometimes write "null" (text) or "not_applicable" here.

        Both mean "no status": a not applicable provision has none.
        """
        no_status = ("", "null", "none", "not_applicable", "n/a")
        if isinstance(value, str) and value.strip().lower() in no_status:
            return None
        return value


class BatchAssessment(BaseModel):
    """What the LLM returns for one batch of provisions."""

    assessments: list[ObligationAssessment]


@dataclass(frozen=True)
class Audit:
    """Result of `audit`: one assessment per obligation, and the LLM calls."""

    # Same order as research.obligations; an article may be split into paragraphs.
    assessments: list[ObligationAssessment]
    attempts: list[LLMResponse]


def make_batches(items: list, size: int) -> list[list]:
    """[1, 2, 3, 4, 5] with size 2 -> [[1, 2], [3, 4], [5]]."""
    return [items[start : start + size] for start in range(0, len(items), size)]


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace, to compare quotes fairly."""
    return " ".join(text.split()).lower()


def enforce_evidence(
    assessment: ObligationAssessment, facts: str
) -> ObligationAssessment:
    """Code rule: "met" or "gap" needs a quote really present in the facts.

    Args:
        assessment: The LLM's verdict.
        facts: What the user told us (description + measures).

    Returns:
        The verdict, downgraded to "unknown" when the evidence is missing or not
        found in the facts. Not applicable provisions get no status.
    """
    if assessment.applicability == "not_applicable":
        return assessment.model_copy(update={"status": None})

    if assessment.status in ("met", "gap"):
        quote = assessment.evidence_quote or ""
        if not quote.strip() or normalize(quote) not in normalize(facts):
            return assessment.model_copy(
                update={
                    "status": "unknown",
                    "evidence_quote": None,
                    "question": assessment.question
                    or f"What measures are in place for {assessment.reference}?",
                }
            )
    return assessment


def not_assessed(obligation: Obligation) -> ObligationAssessment:
    """Placeholder when the LLM forgot a provision: we know nothing about it."""
    return ObligationAssessment(
        reference=obligation.reference,
        applicability="uncertain",
        applicability_quote=None,
        status="unknown",
        evidence_quote=None,
        requirement=NOT_ASSESSED,
        reasoning=NOT_ASSESSED,
        question=f"Does {obligation.reference} apply, and is it met?",
    )


SYSTEM_PROMPT = f"""You audit an AI system against provisions of the EU AI Act
({TEXT_VERSION}). The legal text provided takes precedence over your memory.

For each provision given:
1. applicability: check its conditions (role, type of entity, use case...).
   Quote the condition word for word. Use "uncertain" if facts are missing.
2. status (only if it applies or may apply):
   - "met": the user's text shows a measure that satisfies it,
   - "gap": the user's text shows the opposite,
   - "unknown": the user's text says nothing about it.
   For "met" and "gap", copy the exact words of the user's text in
   evidence_quote. No quote means "unknown". Missing information is NOT a gap.
3. Do not re-assess the risk level: it is given.
Return at least one assessment per provision, with the reference given. When a
provision contains several distinct obligations, you may return one assessment
per paragraph instead (e.g. "Article 26(2)", "Article 26(11)")."""


def build_user_prompt(
    description: str,
    measures: str,
    classification: Classification,
    role: Role,
    batch: list[Obligation],
) -> str:
    """Context (level, role, user's text), then the provisions of this batch."""
    transparency = classification.transparency_obligations
    provisions = "\n\n".join(
        f"### {obligation.reference}\n{obligation.text}" for obligation in batch
    )
    return (
        f"Risk level (already decided): {classification.risk_level}\n"
        f"Transparency obligations also apply: {transparency}\n"
        f"Role of the user: {role}\n\n"
        f"## Description of the AI system\n{description}\n\n"
        f"## Measures already in place\n{measures or 'None provided.'}\n\n"
        f"## Provisions to assess\n{provisions}"
    )


def audit(
    description: str,
    classification: Classification,
    research: Research,
    role: Role,
    measures: str = "",
    batch_size: int = BATCH_SIZE,
    **llm_options: object,
) -> Audit:
    """One LLM call per batch of obligations; one assessment per obligation.

    Args:
        description: Description of the AI system.
        classification: Output of `classify`.
        research: Output of `research` (candidate obligations).
        role: Who the user is for this system.
        measures: Optional free text: measures already in place.
        batch_size: Provisions per LLM call.
        **llm_options: Passed to `call_llm_json` (providers, client_factory...).
    """
    facts = f"{description}\n{measures}"
    found: dict[str, list[ObligationAssessment]] = {}
    attempts: list[LLMResponse] = []

    for batch in make_batches(research.obligations, batch_size):
        user = build_user_prompt(description, measures, classification, role, batch)
        result = call_llm_json(
            SYSTEM_PROMPT,
            user,
            BatchAssessment,
            max_tokens=AUDIT_MAX_TOKENS,
            **llm_options,
        )
        attempts += result.attempts
        for assessment in result.value.assessments:
            owner = owning_obligation(assessment.reference, batch)
            if owner is not None:  # ignore references outside the batch
                checked = enforce_evidence(assessment, facts)
                found.setdefault(owner.reference, []).append(checked)

    assessments: list[ObligationAssessment] = []
    for obligation in research.obligations:  # keep the order of the research
        assessments += found.get(obligation.reference) or [not_assessed(obligation)]
    return Audit(assessments=assessments, attempts=attempts)


def owning_obligation(reference: str, batch: list[Obligation]) -> Obligation | None:
    """The obligation of the batch an assessment belongs to.

    Either the exact reference, or a paragraph of a whole article given in the
    batch: "Article 26(11)" belongs to "Article 26".
    """
    for obligation in batch:
        if reference == obligation.reference:
            return obligation
    for obligation in batch:
        if document_reference(reference) == obligation.reference:
            return obligation
    return None
