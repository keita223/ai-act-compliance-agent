"""MCP server exposing search and exact lookup over the EU AI Act."""

import argparse
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, TypedDict

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ai_act_agent.chunking import CHUNKS_FILE, Chunk
from ai_act_agent.disclaimer import LEGAL_DISCLAIMER
from ai_act_agent.embeddings import embed_query, load_model
from ai_act_agent.references import (
    ReferenceText,
    build_reference_texts,
    get_reference_text,
)
from ai_act_agent.search import SearchResult, load_index, search

SERVER_INSTRUCTIONS = (
    "Tools to search the EU AI Act (Regulation (EU) 2024/1689, consolidated "
    "version of 27 July 2026). Always cite the 'reference' field of the results, "
    "and check every reference you cite with get_article. " + LEGAL_DISCLAIMER
)


class Resources(TypedDict):
    """Everything the tools need, loaded once at startup."""

    model: Any  # SentenceTransformer (imported lazily, see embeddings.py)
    index: Any  # faiss.Index
    chunks: list[Chunk]
    texts: dict[str, ReferenceText]  # exact text by reference


@asynccontextmanager
async def load_resources(server: MCPServer) -> AsyncIterator[Resources]:
    """Load the chunks, the reference texts, the FAISS index and the model once."""
    chunks: list[Chunk] = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    index = load_index(chunks)  # raises if the index is stale
    model = load_model()  # slow: done once, at startup
    texts = build_reference_texts(chunks)  # fast: a dictionary
    yield {"model": model, "index": index, "chunks": chunks, "texts": texts}
    # Nothing to close at shutdown: the resources are only in memory.


def create_server(lifespan=load_resources) -> MCPServer:
    """Build the server. Tests can pass another lifespan with fake resources."""
    server = MCPServer("ai-act", instructions=SERVER_INSTRUCTIONS, lifespan=lifespan)

    @server.tool()
    def search_ai_act(
        query: Annotated[
            str,
            Field(
                description=(
                    "Description of an AI system or a question about the AI Act, "
                    "in plain words, in English or French."
                )
            ),
        ],
        ctx: Context,
        k: Annotated[
            int, Field(ge=1, le=10, description="Number of passages to return.")
        ] = 5,
    ) -> list[SearchResult]:
        """Search the official text of the EU AI Act for the most relevant passages.

        Use it to find which articles or annex points apply to an AI system,
        e.g. "software that sorts job applicants' CVs" or "un chatbot de
        service client". Queries can be in English or French; the text is
        in English.

        Returns up to k passages, best first. Each has a citable 'reference'
        (e.g. "Article 6(2)", "Annex III, point 4"), the passage 'text' and a
        similarity 'score'. Scores are only meaningful to compare passages
        with each other (they are usually between 0.7 and 0.9).
        """
        if not query.strip():
            raise ToolError(
                "The query is empty: describe an AI system or ask a question."
            )

        resources: Resources = ctx.request_context.lifespan_context
        query_vector = embed_query(resources["model"], query)
        return search(query_vector, resources["index"], resources["chunks"], k=k)

    @server.tool()
    def get_article(
        reference: Annotated[
            str,
            Field(
                description=(
                    'An AI Act reference, e.g. "Article 6", "Article 6(2)", '
                    '"Annex III" or "Annex III, point 4".'
                )
            ),
        ],
        ctx: Context,
    ) -> ReferenceText:
        """Return the exact text of an article, paragraph or annex point of the AI Act.

        Use it to check that a reference exists before citing it, and to read
        its exact wording. A whole article ("Article 6") returns all its
        paragraphs, each preceded by its own reference. Accepted formats:
        "Article 6", "Article 6(2)", "Article 4a", "Annex III",
        "Annex III, point 4", "Annex XI, Section 2, point 1". Small variations
        such as "art. 6 (2)" are accepted.

        If the reference does not exist in the regulation, the tool returns
        an error: never cite such a reference.
        """
        resources: Resources = ctx.request_context.lifespan_context
        try:
            return get_reference_text(reference, resources["texts"])
        except KeyError as error:
            raise ToolError(
                f'"{error.args[0]}" does not exist in the AI Act. Expected formats: '
                '"Article 6", "Article 6(2)", "Annex III", "Annex III, point 4".'
            ) from error

    return server


# `mcp dev` looks for a module variable named `server` (creating it is fast:
# the lifespan only runs when the server starts).
server = create_server()


def main() -> None:
    """Run the server with the chosen transport."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="stdio for local hosts (default), streamable-http to serve over HTTP",
    )
    args = parser.parse_args()
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
