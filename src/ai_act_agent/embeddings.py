"""Turn texts into embedding vectors with multilingual-e5-small."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # Imported only for type hints: importing sentence-transformers loads
    # PyTorch, which takes seconds. The real import is in load_model().
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384

# E5 models are trained with these prefixes: without them, quality drops.
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def add_prefix(texts: list[str], prefix: str) -> list[str]:
    """Return a new list where each text starts with the prefix.

    Example: add_prefix(["a", "b"], "query: ") -> ["query: a", "query: b"]
    """
    return [prefix + text for text in texts]


def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the embedding model (downloaded once, then cached)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_passages(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Embed document chunks. Returns an array of shape (len(texts), 384).

    Each text gets the passage prefix. Vectors are normalized, so the
    cosine similarity of two vectors is their dot product.
    """
    # The first argument is passed by position: its name changed
    # between sentence-transformers versions ("sentences", then "inputs").
    return model.encode(
        add_prefix(texts, PASSAGE_PREFIX),
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    """Embed one user question. Returns an array of shape (384,).

    The query gets the query prefix. The vector is normalized.
    """
    vectors = model.encode(
        add_prefix([query], QUERY_PREFIX),
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    # encode() on a list of one text returns shape (1, 384): keep the row.
    return vectors[0]
