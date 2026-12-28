"""Store chunk vectors in a FAISS index and search it."""

import json
from pathlib import Path
from typing import TypedDict

import faiss
import numpy as np

from ai_act_agent.chunking import CHUNKS_FILE, Chunk
from ai_act_agent.embeddings import MODEL_NAME, embed_passages, load_model
from ai_act_agent.paths import PROCESSED_DIR

INDEX_FILE = PROCESSED_DIR / "ai_act_index.faiss"
INDEX_INFO_FILE = PROCESSED_DIR / "ai_act_index_info.json"


class SearchResult(TypedDict):
    id: str
    reference: str
    text: str
    score: float


# Usual constant of Reciprocal Rank Fusion: it softens the gap between ranks.
RRF_CONSTANT = 60


def reciprocal_rank_fusion(
    result_lists: list[list[SearchResult]], constant: int = RRF_CONSTANT
) -> list[SearchResult]:
    """Merge several ranked lists into one, best first.

    Each list "votes" 1 / (constant + rank) for each chunk it contains, and the
    votes are added. Only ranks count: similarity scores of different queries
    are not comparable (queries written in legal style score higher), so
    keeping the maximum score would let some queries crush the others.
    The returned results carry the fused score in "score".
    """
    fused: dict[str, float] = {}
    first_seen: dict[str, SearchResult] = {}
    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["id"]
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1 / (constant + rank)
            first_seen.setdefault(chunk_id, result)
    best_first = sorted(fused, key=fused.__getitem__, reverse=True)
    return [
        {**first_seen[chunk_id], "score": fused[chunk_id]} for chunk_id in best_first
    ]


def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    """Create an exact inner-product index containing all the vectors.

    The vectors must be normalized, so the inner product is the cosine.
    """
    # FAISS only accepts float32 matrices of shape (n, dimension).
    vectors = np.asarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(
    index: faiss.Index,
    chunk_ids: list[str],
    model_name: str,
    index_file: Path = INDEX_FILE,
    info_file: Path = INDEX_INFO_FILE,
) -> None:
    """Write the index, and a JSON file with the model name and chunk ids in order."""
    index_file.parent.mkdir(parents=True, exist_ok=True)
    # faiss.write_index needs a str: it refuses a Path object.
    faiss.write_index(index, str(index_file))
    info = {"model_name": model_name, "chunk_ids": chunk_ids}
    info_file.write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_index(
    chunks: list[Chunk],
    model_name: str = MODEL_NAME,
    index_file: Path = INDEX_FILE,
    info_file: Path = INDEX_INFO_FILE,
) -> faiss.Index:
    """Read the index and check it matches the chunks and the model.

    Raises ValueError if the model name or the chunk ids (in order) differ:
    a stale index would attach scores to the wrong articles.
    """
    info = json.loads(info_file.read_text(encoding="utf-8"))
    if info["model_name"] != model_name:
        raise ValueError(
            f"Index built with {info['model_name']!r}, expected {model_name!r}. "
            "Rebuild it with: uv run python -m ai_act_agent.search"
        )
    if info["chunk_ids"] != [chunk["id"] for chunk in chunks]:
        raise ValueError(
            "Index does not match the chunks (ids or order differ). "
            "Rebuild it with: uv run python -m ai_act_agent.search"
        )
    return faiss.read_index(str(index_file))


def search(
    query_vector: np.ndarray, index: faiss.Index, chunks: list[Chunk], k: int = 5
) -> list[SearchResult]:
    """Return the k chunks closest to the query vector, best first."""
    # FAISS searches several queries at once: shape (1, dimension) for one query.
    queries = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
    scores, indices = index.search(queries, k)

    results: list[SearchResult] = []
    # Row 0 holds the results of our single query, already sorted best first.
    for score, position in zip(scores[0], indices[0]):
        if position == -1:  # FAISS pads with -1 when k > number of vectors
            continue
        chunk = chunks[position]
        results.append(
            {
                "id": chunk["id"],
                "reference": chunk["reference"],
                "text": chunk["text"],
                "score": float(score),  # numpy float32 is not JSON serializable
            }
        )
    return results


def main() -> None:
    """Embed all chunks once, build the index and save it."""
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    model = load_model()
    vectors = embed_passages(model, [chunk["text"] for chunk in chunks])
    index = build_index(vectors)
    save_index(index, [chunk["id"] for chunk in chunks], MODEL_NAME)
    print(f"Indexed {index.ntotal} chunks in {INDEX_FILE}")


if __name__ == "__main__":
    main()
