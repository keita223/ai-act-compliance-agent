"""HTTP API: POST /audit runs the whole pipeline, GET /health says it is up.

The pipeline is blocking (LLM calls, 20 to 55 s), so the path operations are
plain `def`: FastAPI runs them in a thread pool and the server keeps answering
other requests meanwhile.

Run locally:
    uv run fastapi dev src/ai_act_agent/api.py
then open http://127.0.0.1:8000/docs
"""

import logging
from importlib.metadata import version
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from ai_act_agent.disclaimer import LEGAL_DISCLAIMER
from ai_act_agent.limits import (
    BUSY,
    DemoLimits,
    Refusal,
    client_ip,
    limits_from_env,
)
from ai_act_agent.llm import AllProvidersFailedError, StructuredOutputError
from ai_act_agent.pipeline import build_default_graph, llm_usage
from ai_act_agent.researcher import Role
from ai_act_agent.writer import Report, render_markdown

logger = logging.getLogger(__name__)

MIN_DESCRIPTION_CHARS = 20
MAX_DESCRIPTION_CHARS = 4000
MAX_MEASURES_CHARS = 4000
# Sent to the client when the LLM providers fail; the details go to the logs.
UNAVAILABLE = "The language model is unavailable right now. Please retry later."


class AuditRequest(BaseModel):
    """What the client sends."""

    # strip_whitespace runs before the length check: "   " is too short.
    description: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=MIN_DESCRIPTION_CHARS,
            max_length=MAX_DESCRIPTION_CHARS,
        ),
    ] = Field(
        description="What the AI system does, who uses it and on whom.",
        examples=["Our HR software ranks job applicants' CVs for recruiters."],
    )
    role: Role = Field(
        "deployer",
        description="Your role: 'provider' (you build it), 'deployer' (you use "
        "it) or 'both'.",
    )
    measures: Annotated[
        str, StringConstraints(strip_whitespace=True, max_length=MAX_MEASURES_CHARS)
    ] = Field(
        "",
        description="Measures already in place (optional).",
        examples=["Recruiters review every shortlist."],
    )


class NodeUsage(BaseModel):
    """LLM usage of one node (see pipeline.llm_usage)."""

    calls: int
    input_tokens: int  # tokens a provider did not report count as 0
    output_tokens: int
    latency_s: float


class AuditResponse(BaseModel):
    """What the client receives: the contract of the API.

    The report (a Pydantic model the writer already builds, disclaimer
    included), the same report as Markdown, and the LLM usage per node.
    Never the raw LangGraph state: internal details are not promised.
    """

    report: Report
    markdown: str
    usage: dict[str, NodeUsage]
    disclaimer: str = LEGAL_DISCLAIMER


def load_graph() -> Any:
    """Load the heavy objects ONCE, at startup, and build the graph.

    Tests replace this dependency with a fake graph (app.dependency_overrides),
    so they never load the embedding model.
    """
    return build_default_graph()


def get_limits() -> DemoLimits:
    """The demo limits, created once at startup (tests inject their own)."""
    return limits_from_env()


# scope="lifespan": called once when the app starts, shared by all requests.
Graph = Annotated[Any, Depends(load_graph, scope="lifespan")]
Limits = Annotated[DemoLimits, Depends(get_limits, scope="lifespan")]


def refuse(refusal: Refusal) -> HTTPException:
    """A refusal as an HTTP error, with the Retry-After header."""
    return HTTPException(
        status_code=refusal.status_code,
        detail=refusal.message,
        headers={"Retry-After": str(refusal.retry_after_s)},
    )


app = FastAPI(
    title="AI Act Compliance Agent",
    description=LEGAL_DISCLAIMER,
    version=version("ai-act-compliance-agent"),
)


@app.get("/health")
def health(graph: Graph) -> dict[str, str]:
    """Liveness check (Cloud Run, monitoring). Cheap: no LLM call."""
    return {"status": "ok"}


@app.post("/audit")
def run_audit(
    request: AuditRequest, graph: Graph, limits: Limits, http_request: Request
) -> AuditResponse:
    """Classify, research, audit and write the report for one AI system.

    Errors:
        422: invalid request (automatic, from AuditRequest; FastAPI checks
             it before this function runs, so it uses no quota).
        429: demo limit reached (per IP per hour, or per day), Retry-After.
        503: demo busy (too many audits at once), Retry-After; or every LLM
             provider failed / the answer never matched the schema.
    Any other exception becomes a plain 500 (FastAPI sends no traceback).
    """
    # Busy first: a visitor must not lose an audit of their quota for that.
    if not limits.try_start():
        raise refuse(BUSY)
    try:
        ip = client_ip(
            http_request.headers.get("x-forwarded-for"),
            http_request.client.host if http_request.client else None,
        )
        refusal = limits.admit(ip)
        if refusal is not None:
            raise refuse(refusal)
        state = graph.invoke(
            {
                "description": request.description,
                "role": request.role,
                "measures": request.measures,
            }
        )
    except (AllProvidersFailedError, StructuredOutputError) as error:
        logger.exception("Audit failed on the LLM side")
        raise HTTPException(status_code=503, detail=UNAVAILABLE) from error
    finally:  # always give the place back, even after an error
        limits.finish()

    report = state["writing"].report
    return AuditResponse(
        report=report,
        markdown=render_markdown(report),
        usage=llm_usage(state),
    )
