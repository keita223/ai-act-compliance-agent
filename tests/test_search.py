"""Tests for the FAISS search module, with tiny 3-dimensional vectors."""

import numpy as np
import pytest

from ai_act_agent.chunking import Chunk
from ai_act_agent.search import build_index, load_index, save_index, search


def make_chunk(chunk_id: str) -> Chunk:
    return {
        "id": chunk_id,
        "reference": f"Ref {chunk_id}",
        "text": f"Text {chunk_id}",
        "version": "test",
    }


CHUNKS = [make_chunk("a"), make_chunk("b"), make_chunk("c")]

# One unit vector per chunk: "a" points along x, "b" along y, "c" along z.
VECTORS = np.eye(3, dtype=np.float32)


def normalized(vector: list[float]) -> np.ndarray:
    array = np.array(vector, dtype=np.float32)
    return array / np.linalg.norm(array)


def test_build_index_contains_all_vectors() -> None:
    assert build_index(VECTORS).ntotal == 3


def test_search_returns_closest_chunk_first() -> None:
    index = build_index(VECTORS)
    # Mostly along y, a bit along x: "b" first, then "a".
    results = search(normalized([0.3, 0.9, 0.0]), index, CHUNKS, k=2)

    assert [result["id"] for result in results] == ["b", "a"]
    assert results[0]["reference"] == "Ref b"
    assert results[0]["score"] > results[1]["score"]
    assert isinstance(results[0]["score"], float)


def test_search_ignores_padding_when_k_is_too_large() -> None:
    index = build_index(VECTORS)
    results = search(normalized([1.0, 0.0, 0.0]), index, CHUNKS, k=10)
    assert len(results) == 3


def test_save_then_load_gives_the_same_results(tmp_path) -> None:
    index_file = tmp_path / "index.faiss"
    info_file = tmp_path / "info.json"
    save_index(build_index(VECTORS), ["a", "b", "c"], "model-x", index_file, info_file)

    loaded = load_index(CHUNKS, "model-x", index_file, info_file)
    results = search(normalized([0.0, 0.0, 1.0]), loaded, CHUNKS, k=1)
    assert results[0]["id"] == "c"


def test_load_index_refuses_chunks_in_another_order(tmp_path) -> None:
    index_file = tmp_path / "index.faiss"
    info_file = tmp_path / "info.json"
    save_index(build_index(VECTORS), ["a", "b", "c"], "model-x", index_file, info_file)

    reordered = [CHUNKS[1], CHUNKS[0], CHUNKS[2]]
    with pytest.raises(ValueError, match="ids or order"):
        load_index(reordered, "model-x", index_file, info_file)


def test_load_index_refuses_another_model(tmp_path) -> None:
    index_file = tmp_path / "index.faiss"
    info_file = tmp_path / "info.json"
    save_index(build_index(VECTORS), ["a", "b", "c"], "model-x", index_file, info_file)

    with pytest.raises(ValueError, match="model-x"):
        load_index(CHUNKS, "model-y", index_file, info_file)
