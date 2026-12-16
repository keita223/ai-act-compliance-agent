"""Tests for the MCP server, with fake resources (no model download)."""

import asyncio
from contextlib import asynccontextmanager

import numpy as np
from mcp import Client

from ai_act_agent.mcp_server import create_server
from ai_act_agent.references import build_reference_texts
from ai_act_agent.search import build_index

CHUNKS = [
    {
        "id": "art_5_par_1",
        "reference": "Article 5(1)",
        "text": "Article 5(1) — Prohibited AI practices\nThe following practices...",
        "version": "test",
    },
    {
        "id": "art_50_par_1",
        "reference": "Article 50(1)",
        "text": "Article 50(1) — Transparency obligations\nProviders shall inform...",
        "version": "test",
    },
]


class FakeModel:
    """Embeds every query as the second unit vector, i.e. close to chunk "b"."""

    def encode(self, texts, **options):
        return np.array([[0.0, 1.0]] * len(texts), dtype=np.float32)


@asynccontextmanager
async def fake_lifespan(server):
    yield {
        "model": FakeModel(),
        "index": build_index(np.eye(2, dtype=np.float32)),
        "chunks": CHUNKS,
        "texts": build_reference_texts(CHUNKS),
    }


async def call(tool: str, arguments: dict):
    """Start the server in memory, call one tool, return the result."""
    async with Client(create_server(lifespan=fake_lifespan)) as client:
        return await client.call_tool(tool, arguments)


def test_search_tool_is_listed_with_its_limits() -> None:
    async def list_tools():
        async with Client(create_server(lifespan=fake_lifespan)) as client:
            return await client.list_tools()

    tools = asyncio.run(list_tools()).tools
    tool = next(tool for tool in tools if tool.name == "search_ai_act")

    assert "AI Act" in tool.description
    assert "ctx" not in tool.input_schema["properties"]  # hidden from the LLM
    assert tool.input_schema["properties"]["k"]["maximum"] == 10


def test_search_tool_returns_closest_passages_first() -> None:
    result = asyncio.run(call("search_ai_act", {"query": "a chatbot", "k": 2}))

    assert not result.is_error
    references = [item["reference"] for item in result.structured_content["result"]]
    assert references == ["Article 50(1)", "Article 5(1)"]


def test_search_tool_rejects_an_empty_query_with_a_clear_message() -> None:
    result = asyncio.run(call("search_ai_act", {"query": "   "}))

    assert result.is_error
    assert "The query is empty" in result.content[0].text


def test_search_tool_rejects_too_many_results() -> None:
    result = asyncio.run(call("search_ai_act", {"query": "a chatbot", "k": 50}))
    assert result.is_error


def test_get_article_returns_the_exact_text() -> None:
    result = asyncio.run(call("get_article", {"reference": "art. 50 (1)"}))

    assert not result.is_error
    assert result.structured_content == {
        "reference": "Article 50(1)",
        "title": "Transparency obligations",
        "text": "Providers shall inform...",
    }


def test_get_article_refuses_a_reference_that_does_not_exist() -> None:
    result = asyncio.run(call("get_article", {"reference": "Article 50(9)"}))

    assert result.is_error
    assert '"Article 50(9)" does not exist in the AI Act' in result.content[0].text
