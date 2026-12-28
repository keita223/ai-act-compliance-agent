"""Find the obligations that apply to a classified AI system.

Fixed part (code): the base obligations of each risk level and role, so they
can never be missed. Case-specific part (LLM + RAG): the LLM rewrites the need
as short search queries in the vocabulary of the Act, then we search the text.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from ai_act_agent.classifier import Classification, RiskLevel
from ai_act_agent.llm import LLMResponse, call_llm_json
from ai_act_agent.references import (
    ReferenceText,
    document_reference,
    get_reference_text,
)
from ai_act_agent.search import SearchResult, reciprocal_rank_fusion

Role = Literal["provider", "deployer", "both"]


def _articles(*numbers: int) -> list[str]:
    return [f"Article {n}" for n in numbers]


# (risk level, role) -> base references. Article titles checked in the local
# consolidated text (e.g. Art. 16 "Obligations of providers of high-risk AI
# systems", Art. 26 "Obligations of deployers of high-risk AI systems").
BASE_REFERENCES: dict[tuple[RiskLevel, str], list[str]] = {
    ("high_risk", "provider"): _articles(*range(8, 22), 43, 47, 48, 49, 72, 73),
    ("high_risk", "deployer"): _articles(25, 26),  # 25: a deployer can become provider
    ("prohibited", "provider"): _articles(5, 99),
    ("prohibited", "deployer"): _articles(5, 99),
    ("limited_risk", "provider"): _articles(50),
    ("limited_risk", "deployer"): _articles(50),
    ("minimal_risk", "provider"): _articles(95),
    ("minimal_risk", "deployer"): _articles(95),
}
ALWAYS = ["Article 4"]  # AI literacy: every level except out of scope
NO_RESEARCH: tuple[RiskLevel, ...] = ("out_of_scope", "needs_more_information")
MAX_QUERIES = 3
# Classification criteria and definitions: already used by the classifier, they
# impose no obligation by themselves (measured: "Annex III, point 4" came back
# from search and was audited as if it were a duty).
NOT_OBLIGATIONS = ("Article 3", "Article 6", "Annex I", "Annex III")


class SearchQueries(BaseModel):
    """Search queries written by the LLM."""

    queries: list[str] = Field(
        min_length=1,
        max_length=MAX_QUERIES,
        description="Short English queries using the wording of the AI Act",
    )


@dataclass(frozen=True)
class Obligation:
    """One applicable provision and why it was selected."""

    reference: str
    source: Literal["base", "search"]
    text: str
    score: float | None  # fused rank score (RRF), None for base obligations


@dataclass(frozen=True)
class Research:
    """Result of `research`: obligations, the queries used, the LLM calls."""

    obligations: list[Obligation]
    queries: list[str]
    attempts: list[LLMResponse]


def base_references(classification: Classification, role: Role) -> list[str]:
    """Base references for this level and role, without duplicates, in order.

    Adds Article 50 when transparency obligations apply on top of the level
    (Art. 50(6)), and Article 4 (AI literacy) for every level in scope.
    """
    level = classification.risk_level
    if level in NO_RESEARCH:
        return []

    roles = ["provider", "deployer"] if role == "both" else [role]
    references: list[str] = []
    for one_role in roles:
        references += BASE_REFERENCES.get((level, one_role), [])
    if classification.transparency_obligations:
        references.append("Article 50")
    references += ALWAYS
    return list(dict.fromkeys(references))  # remove duplicates, keep order


QUERY_SYSTEM_PROMPT = """You help find provisions of the EU AI Act.
Write short search queries in English, using the wording of the Regulation
(e.g. "deployers inform workers' representatives", not "tell the staff").
Focus on obligations specific to this case that the base list does not cover:
sector, personal data, workplace use, public bodies, vulnerable groups..."""


def rewrite_queries(
    description: str,
    classification: Classification,
    role: Role,
    covered: list[str],
    **llm_options: object,
):
    """Ask the LLM for up to 3 search queries for case-specific obligations."""
    user = (
        f"AI system: {description}\n"
        f"Risk level: {classification.risk_level}\n"
        f"Role of the user: {role}\n"
        f"Already covered: {', '.join(covered) or 'nothing'}"
    )
    return call_llm_json(QUERY_SYSTEM_PROMPT, user, SearchQueries, **llm_options)


def research(
    description: str,
    classification: Classification,
    role: Role,
    texts: dict[str, ReferenceText],
    search_fn: Callable[[str], list[SearchResult]],
    k: int = 5,
    **llm_options: object,
) -> Research:
    """Base obligations first, then search results not already covered.

    Search queries: the description itself + the LLM rewrites, fused with RRF.

    Args:
        description: Description of the AI system.
        classification: Output of `classify`.
        role: Who the user is for this system.
        texts: Reference texts from `build_reference_texts`.
        search_fn: query -> results (in the pipeline: embed + FAISS search).
        k: Results kept per query.
        **llm_options: Passed to `call_llm_json` (providers, client_factory...).
    """
    if classification.risk_level in NO_RESEARCH:
        return Research(obligations=[], queries=[], attempts=[])

    base = base_references(classification, role)
    obligations = [
        Obligation(ref, "base", get_reference_text(ref, texts)["text"], None)
        for ref in base
    ]

    result = rewrite_queries(description, classification, role, base, **llm_options)
    # Keep the description itself as a query: some rewrites drift (measured in
    # eval_rewriting: original + rewritten with RRF gave the best Hit@5).
    queries = [description, *result.value.queries]

    # Rank fusion (scores of different queries are not comparable), then keep
    # the best-ranked chunk per reference, skipping what the base already covers
    # ("Article 26(7)" is covered by the whole "Article 26").
    fused = reciprocal_rank_fusion([search_fn(query)[:k] for query in queries])
    found: dict[str, SearchResult] = {}
    for hit in fused:
        reference = hit["reference"]
        document = document_reference(reference)
        if document in base or reference in base or document in NOT_OBLIGATIONS:
            continue
        found.setdefault(reference, hit)  # first one is the best ranked

    obligations += [
        Obligation(hit["reference"], "search", hit["text"], hit["score"])
        for hit in found.values()
    ]
    return Research(obligations=obligations, queries=queries, attempts=result.attempts)
