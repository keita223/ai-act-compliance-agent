"""Tests for the embeddings module, using a fake model (no download)."""

import numpy as np

from ai_act_agent.embeddings import (
    EMBEDDING_DIM,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
    add_prefix,
    embed_passages,
    embed_query,
)


class FakeModel:
    """Stands in for SentenceTransformer: records calls, returns fixed vectors."""

    def __init__(self) -> None:
        self.received_texts: list[str] = []
        self.received_options: dict = {}

    def encode(self, texts: list[str], **options) -> np.ndarray:
        self.received_texts = texts
        self.received_options = options
        return np.ones((len(texts), EMBEDDING_DIM))


def test_add_prefix_adds_the_prefix_to_each_text() -> None:
    assert add_prefix(["a", "b"], "query: ") == ["query: a", "query: b"]


def test_add_prefix_does_not_change_the_input_list() -> None:
    texts = ["a", "b"]
    add_prefix(texts, "query: ")
    assert texts == ["a", "b"]


def test_embed_passages_uses_the_passage_prefix_and_normalizes() -> None:
    model = FakeModel()
    vectors = embed_passages(model, ["first chunk", "second chunk"])

    assert model.received_texts == [
        PASSAGE_PREFIX + "first chunk",
        PASSAGE_PREFIX + "second chunk",
    ]
    assert model.received_options["normalize_embeddings"] is True
    assert vectors.shape == (2, EMBEDDING_DIM)


def test_embed_query_uses_the_query_prefix_and_returns_one_vector() -> None:
    model = FakeModel()
    vector = embed_query(model, "Is face recognition allowed?")

    assert model.received_texts == [QUERY_PREFIX + "Is face recognition allowed?"]
    assert model.received_options["normalize_embeddings"] is True
    assert vector.shape == (EMBEDDING_DIM,)
