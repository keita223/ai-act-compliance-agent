"""Turn the audit into a report with an action plan.

The code writes every fact: risk level, status, reference, evidence quote,
text version and disclaimer. The LLM only writes a short summary and one
recommended action per gap, and every action is checked by code: its reference
must be one of the audited gaps. If the LLM fails, the report is still complete,
with a generic action.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from ai_act_agent.auditor import Audit, ObligationAssessment
from ai_act_agent.citations import check_quote, cites_only_real_references
from ai_act_agent.classifier import TEXT_VERSION, Classification, RiskLevel
from ai_act_agent.disclaimer import LEGAL_DISCLAIMER
from ai_act_agent.llm import (
    AllProvidersFailedError,
    LLMResponse,
    StructuredOutputError,
    call_llm_json,
)
from ai_act_agent.references import ReferenceText
from ai_act_agent.researcher import Role

GENERIC_ACTION = "Review this provision and put in place measures that meet it."
GENERIC_SUMMARY = "Summary not available: see the action plan below."
# No gap is not a proof of compliance: the questions may still reveal one.
NO_GAP_SUMMARY = (
    "No gap was shown by the information given. This does not mean the system "
    "is compliant: answer the questions below to complete the analysis."
)
NONE = "None."
# A legal quote reaches the report only if it is a real sentence of the cited
# article or annex ("wrong_paragraph": same article, e.g. the condition in
# paragraph 1 quoted for paragraph 3).
VERIFIED_QUOTES = ("faithful", "wrong_paragraph")
GROUPS = ("gap", "unknown", "met", "not_applicable")


# ---------- What the LLM returns (validated by Pydantic) ----------


class Recommendation(BaseModel):
    """One concrete action for one gap."""

    reference: str = Field(description="Exactly one of the references given")
    action: str = Field(description="One or two concrete steps to close the gap")


class WriterOutput(BaseModel):
    """The only text the LLM writes."""

    summary: str = Field(description="Three sentences at most, no new legal claims")
    recommendations: list[Recommendation]


# ---------- The report (pure data, rendered later as Markdown or JSON) ----------


class ActionItem(BaseModel):
    """A gap to close."""

    reference: str
    requirement: str
    evidence_quote: str | None
    action: str
    action_source: Literal["llm", "generic"]


class OpenQuestion(BaseModel):
    """Something we cannot decide without more information."""

    reference: str
    question: str


class CoveredItem(BaseModel):
    """An obligation the user's text shows is met."""

    reference: str
    evidence_quote: str


class ExcludedItem(BaseModel):
    """A provision found by the search but not applicable to this case."""

    reference: str
    condition_quote: str | None
    reasoning: str


class Report(BaseModel):
    """The final report."""

    risk_level: RiskLevel
    transparency_obligations: bool
    role: Role
    summary: str
    actions: list[ActionItem]
    questions: list[OpenQuestion]
    covered: list[CoveredItem]
    not_applicable: list[ExcludedItem]
    text_version: str = TEXT_VERSION
    disclaimer: str = LEGAL_DISCLAIMER


@dataclass(frozen=True)
class Writing:
    """Result of `write_report`: the report and the LLM calls."""

    report: Report
    attempts: list[LLMResponse]


# ---------- Code: sort the audit ----------


def split_assessments(
    assessments: list[ObligationAssessment],
) -> dict[str, list[ObligationAssessment]]:
    """Sort assessments into "gap", "unknown", "met" and "not_applicable".

    Applicability decides first: "not_applicable" goes to "not_applicable",
    whatever the status. Otherwise the status decides. Every key is present,
    even when its list is empty, and the order of the audit is kept.
    """
    groups: dict[str, list[ObligationAssessment]] = {name: [] for name in GROUPS}
    for assessment in assessments:
        if assessment.applicability == "not_applicable":
            groups["not_applicable"].append(assessment)
        elif assessment.status in ("gap", "met"):
            groups[assessment.status].append(assessment)
        else:  # "unknown", or no status at all: we cannot decide
            groups["unknown"].append(assessment)
    return groups


def keep_valid_recommendations(
    output: WriterOutput, gap_references: list[str]
) -> dict[str, str]:
    """Code guard: keep only actions whose reference is one of the gaps.

    Returns:
        {reference: action}. Unknown references are dropped; if a reference
        appears twice, the first action wins; empty actions are dropped.
    """
    allowed = set(gap_references)
    actions: dict[str, str] = {}
    for recommendation in output.recommendations:
        reference = recommendation.reference.strip()
        action = recommendation.action.strip()
        if reference in allowed and action and reference not in actions:
            actions[reference] = action
    return actions


def verified_quote(
    quote: str | None, reference: str, texts: dict[str, ReferenceText]
) -> str | None:
    """The quote if it is really in the Act for that reference, else None."""
    if quote and check_quote(quote, reference, texts) in VERIFIED_QUOTES:
        return quote
    return None


def classifier_questions(classification: Classification) -> list[OpenQuestion]:
    """Questions the classifier could not answer (e.g. needs more information)."""
    if classification.checks is None:  # built by hand in some tests
        return []
    return [
        OpenQuestion(reference="Classification", question=question)
        for question in classification.checks.missing_information
        if question.strip()
    ]


# ---------- LLM: summary and actions ----------

SYSTEM_PROMPT = """You write the action plan of an EU AI Act compliance report.
The verdicts are already decided: never change them and never add a provision.
For each gap given, write one or two concrete steps that would close it,
using only the requirement and the user's context. Then write a short summary
of the gaps. Never say that the system is, or will be, compliant: other
provisions are still open. Use exactly the references given."""


def build_user_prompt(
    description: str,
    classification: Classification,
    role: Role,
    gaps: list[ObligationAssessment],
) -> str:
    """The system, its risk level, the role, and the gaps (reference, requirement,
    evidence quote)."""
    lines = [
        f"AI system: {description}",
        f"Risk level: {classification.risk_level}",
        f"Role of the user: {role}",
        "",
        "Gaps (write one recommendation for each reference):",
    ]
    for gap in gaps:
        lines.append(f"- reference: {gap.reference}")
        lines.append(f"  requirement: {gap.requirement or 'not given'}")
        lines.append(f"  evidence from the user: {gap.evidence_quote or 'none'}")
    return "\n".join(lines)


def write_report(
    description: str,
    classification: Classification,
    audit: Audit,
    role: Role,
    texts: dict[str, ReferenceText],
    **llm_options,
) -> Writing:
    """Build the report: facts from the code, wording of the actions from the LLM.

    `texts` (the consolidated Act) is the citation guardrail: legal quotes are
    checked, and LLM text citing a reference that does not exist is replaced.

    Steps:
        1. Split the assessments with `split_assessments`.
        2. If there are gaps, call `call_llm_json(..., schema=WriterOutput)`.
           On AllProvidersFailedError or StructuredOutputError, keep going with
           GENERIC_SUMMARY and no recommendations (graceful degradation).
           With no gaps, do not call the LLM at all.
        3. Keep the valid recommendations; a gap without one gets GENERIC_ACTION
           and action_source="generic".
        4. Build questions (status "unknown"; use the assessment's question or a
           default one), covered items and excluded items.
    """
    groups = split_assessments(audit.assessments)
    gaps = groups["gap"]
    summary = GENERIC_SUMMARY if gaps else NO_GAP_SUMMARY
    actions: dict[str, str] = {}
    attempts: list[LLMResponse] = []

    if gaps:  # nothing to recommend -> no LLM call, no cost
        user = build_user_prompt(description, classification, role, gaps)
        try:
            result = call_llm_json(SYSTEM_PROMPT, user, WriterOutput, **llm_options)
        except (AllProvidersFailedError, StructuredOutputError):
            result = None  # graceful degradation: the facts are still reported
        if result is not None:
            attempts = result.attempts
            summary = result.value.summary.strip() or GENERIC_SUMMARY
            if not cites_only_real_references(summary, texts):
                summary = GENERIC_SUMMARY  # citation guardrail
            actions = {
                reference: action
                for reference, action in keep_valid_recommendations(
                    result.value, [gap.reference for gap in gaps]
                ).items()
                if cites_only_real_references(action, texts)  # citation guardrail
            }

    report = Report(
        risk_level=classification.risk_level,
        transparency_obligations=classification.transparency_obligations,
        role=role,
        summary=summary,
        actions=[
            ActionItem(
                reference=gap.reference,
                requirement=gap.requirement,
                evidence_quote=gap.evidence_quote,
                action=actions.get(gap.reference, GENERIC_ACTION),
                action_source="llm" if gap.reference in actions else "generic",
            )
            for gap in gaps
        ],
        questions=classifier_questions(classification)
        + [
            OpenQuestion(
                reference=item.reference,
                question=item.question
                or f"Does {item.reference} apply, and is it met?",
            )
            for item in groups["unknown"]
        ],
        covered=[
            # enforce_evidence guarantees a quote for every "met"
            CoveredItem(reference=item.reference, evidence_quote=item.evidence_quote)
            for item in groups["met"]
            if item.evidence_quote
        ],
        not_applicable=[
            ExcludedItem(
                reference=item.reference,
                condition_quote=verified_quote(
                    item.applicability_quote, item.reference, texts
                ),
                reasoning=item.reasoning,
            )
            for item in groups["not_applicable"]
        ],
    )
    return Writing(report=report, attempts=attempts)


# ---------- Presentation ----------


def escape_cell(text: str | None) -> str:
    """Make text safe inside a Markdown table cell ("|" and line breaks)."""
    if not text:
        return "—"
    return " ".join(text.split()).replace("|", "\\|")


def render_markdown(report: Report) -> str:
    """Render the report as Markdown.

    Sections, in this order: title, risk level (+ transparency), summary,
    "Action plan" (table: reference, requirement, evidence, action),
    "Questions to clarify", "Already covered", "Not applicable" (with the
    condition), then the text version and the disclaimer.
    An empty section shows "None." instead of an empty table.
    """
    level = report.risk_level.replace("_", " ")
    lines = [
        "# EU AI Act compliance report",
        "",
        f"> {report.disclaimer}",
        "",
        f"**Risk level:** {level}  ",
        f"**Transparency obligations (Article 50):** "
        f"{'yes' if report.transparency_obligations else 'no'}  ",
        f"**Role:** {report.role}",
        "",
        "## Summary",
        "",
        # Counted by code, so the LLM's summary cannot hide an open point.
        f"{len(report.actions)} gap(s) to close, "
        f"{len(report.questions)} question(s) to clarify, "
        f"{len(report.covered)} obligation(s) shown as met, "
        f"{len(report.not_applicable)} provision(s) not applicable.",
        "",
        report.summary,
        "",
        "## Action plan",
        "",
    ]
    if report.actions:
        lines += [
            "| Reference | Requirement | Evidence | Recommended action |",
            "|---|---|---|---|",
        ]
        for item in report.actions:
            cells = [item.reference, item.requirement, item.evidence_quote, item.action]
            lines.append("| " + " | ".join(escape_cell(c) for c in cells) + " |")
    else:
        lines.append(NONE)

    questions = [f"- **{q.reference}**: {q.question}" for q in report.questions]
    lines += ["", "## Questions to clarify", "", *(questions or [NONE])]

    covered = [f'- **{c.reference}**: "{c.evidence_quote}"' for c in report.covered]
    lines += ["", "## Already covered", "", *(covered or [NONE])]

    lines += ["", "## Not applicable", ""]
    if report.not_applicable:
        lines += ["| Reference | Condition (quoted) | Why |", "|---|---|---|"]
        for item in report.not_applicable:
            cells = [item.reference, item.condition_quote, item.reasoning]
            lines.append("| " + " | ".join(escape_cell(c) for c in cells) + " |")
    else:
        lines.append(NONE)

    lines += [
        "",
        "---",
        f"Source: {report.text_version}.  ",
        f"*{report.disclaimer}*",
        "",
    ]
    return "\n".join(lines)
