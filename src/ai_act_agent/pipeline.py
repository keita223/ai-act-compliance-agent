"""The full audit as a LangGraph graph: classify -> research -> audit -> write.

    START -> classify --(in scope)--> research -> audit -> write -> END
                      \\--(out of scope / needs more information)--> write

The nodes stay thin: they call the functions of the other modules (already
tested) and return only the keys they add to the state. Heavy objects (the
reference texts, the search function, LLM options) are captured by the nodes
when the graph is built: they are never stored in the state.
"""

import argparse
import json
from collections.abc import Callable
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from ai_act_agent.auditor import Audit, audit
from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.classifier import Classification, classify
from ai_act_agent.embeddings import embed_query, load_model
from ai_act_agent.references import ReferenceText, build_reference_texts
from ai_act_agent.researcher import NO_RESEARCH, Research, Role, research
from ai_act_agent.search import SearchResult, load_index, search
from ai_act_agent.writer import Writing, render_markdown, write_report

NODES = ("classify", "research", "audit", "write")
# Results kept per query (as in `research`), and how deep each search goes, so
# that rank fusion can promote a chunk ranked 6th or more.
RESULTS_PER_QUERY = 5
SEARCH_DEPTH = 4 * RESULTS_PER_QUERY
# Which key of the state holds the result of each node.
RESULT_KEYS = {
    "classify": "classification",
    "research": "research",
    "audit": "audit",
    "write": "writing",
}


class PipelineState(TypedDict, total=False):
    """The file that travels from node to node.

    Inputs: description, role, measures. Each node then adds its result.
    """

    description: str
    role: Role
    measures: str
    classification: Classification
    research: Research
    audit: Audit
    writing: Writing


def route_after_classification(state: PipelineState) -> Literal["research", "write"]:
    """Skip research and audit when the system is out of scope or unclear."""
    if state["classification"].risk_level in NO_RESEARCH:
        return "write"
    return "research"


def build_graph(
    texts: dict[str, ReferenceText],
    search_fn: Callable[[str], list[SearchResult]],
    **llm_options: object,
):
    """Build and compile the graph.

    Args:
        texts: Reference texts from `build_reference_texts`.
        search_fn: query -> results (embed + FAISS search).
        **llm_options: Passed to every LLM call (providers, client_factory...).

    Returns:
        The compiled graph: `graph.invoke({"description": ..., "role": ...})`.
    """

    # Each node is a closure: it sees texts, search_fn and llm_options.
    def classify_node(state: PipelineState) -> dict:
        return {"classification": classify(state["description"], texts, **llm_options)}

    def research_node(state: PipelineState) -> dict:
        found = research(
            state["description"],
            state["classification"],
            state["role"],
            texts,
            search_fn,
            k=RESULTS_PER_QUERY,
            **llm_options,
        )
        return {"research": found}

    def audit_node(state: PipelineState) -> dict:
        result = audit(
            state["description"],
            state["classification"],
            state["research"],
            state["role"],
            measures=state.get("measures", ""),
            **llm_options,
        )
        return {"audit": result}

    def write_node(state: PipelineState) -> dict:
        # Short path (out of scope, unclear): no audit, only the questions.
        checked = state.get("audit") or Audit(assessments=[], attempts=[])
        writing = write_report(
            state["description"],
            state["classification"],
            checked,
            state["role"],
            texts,
            **llm_options,
        )
        return {"writing": writing}

    graph = StateGraph(PipelineState)
    graph.add_node("classify", classify_node)
    graph.add_node("research", research_node)
    graph.add_node("audit", audit_node)
    graph.add_node("write", write_node)

    graph.add_edge(START, "classify")
    # Only a conditional edge leaves "classify" (no fixed edge next to it).
    graph.add_conditional_edges(
        "classify", route_after_classification, ["research", "write"]
    )
    graph.add_edge("research", "audit")
    graph.add_edge("audit", "write")
    graph.add_edge("write", END)
    return graph.compile()


def llm_usage(state: PipelineState) -> dict[str, dict[str, float]]:
    """Calls, tokens and latency per node, for cost and latency tracking.

    Returns:
        {"classify": {"calls": 1, "input_tokens": ..., "output_tokens": ...,
        "latency_s": ...}, ...}. Only nodes that ran appear.
    """
    usage: dict[str, dict[str, float]] = {}
    for node in NODES:
        result = state.get(RESULT_KEYS[node])
        if result is None:  # this node did not run
            continue
        attempts = result.attempts
        usage[node] = {
            "calls": len(attempts),
            # Some providers do not report tokens (None): count them as 0.
            "input_tokens": sum(a.input_tokens or 0 for a in attempts),
            "output_tokens": sum(a.output_tokens or 0 for a in attempts),
            "latency_s": round(sum(a.latency_s for a in attempts), 1),
        }
    return usage


def build_default_graph(**llm_options: object):
    """Load the data, the embedding model and the FAISS index, then build the
    graph. Slow (~20 s, the model): call it once (CLI, API startup)."""
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    texts = build_reference_texts(chunks)
    model = load_model()
    index = load_index(chunks)

    def search_fn(query: str) -> list[SearchResult]:
        return search(embed_query(model, query), index, chunks, SEARCH_DEPTH)

    return build_graph(texts, search_fn, **llm_options)


def main() -> None:
    """Run the whole audit from the command line (manual check)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", help="Description of the AI system")
    parser.add_argument(
        "--role", choices=["provider", "deployer", "both"], default="deployer"
    )
    parser.add_argument("--measures", default="", help="Measures already in place")
    args = parser.parse_args()

    graph = build_default_graph()
    state = graph.invoke(
        {"description": args.description, "role": args.role, "measures": args.measures}
    )

    print(render_markdown(state["writing"].report))
    print("LLM usage per node:")
    for node, numbers in llm_usage(state).items():
        print(f"- {node}: {numbers}")


if __name__ == "__main__":
    main()
