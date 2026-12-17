"""Evaluate retrieval: legal-structure chunks vs fixed-size chunks.

Each question of the eval set lists the expected references at article level
("Article 5") or annex point level ("Annex III, point 4"). For each method we
find the rank of the first retrieved chunk matching one of them, then compute
Hit@k and MRR.
"""

import json
import re
from typing import TypedDict

import faiss
import numpy as np

from ai_act_agent.chunking import CHUNKS_FILE, Chunk
from ai_act_agent.embeddings import embed_passages, embed_query, load_model
from ai_act_agent.paths import EVAL_DIR
from ai_act_agent.search import build_index, load_index

QUESTIONS_FILE = EVAL_DIR / "retrieval_questions.json"
RESULTS_FILE = EVAL_DIR / "retrieval_results.json"
K_VALUES = (1, 3, 5)
MAX_K = max(K_VALUES)

# A final "(...)" on an article reference: "Article 5(1)", "Article 6(1a)"
PARAGRAPH_SUFFIX = re.compile(r"\([^)]*\)$")


class FixedChunk(TypedDict):
    text: str
    references: list[str]  # normalized references of the words it contains


def normalize_reference(reference: str) -> str:
    """Keep the article level: 'Article 5(1)' -> 'Article 5'.

    Annex references ('Annex III, point 4') are already at the right level.
    """
    if reference.startswith("Article"):
        return PARAGRAPH_SUFFIX.sub("", reference)
    return reference


def first_hit_rank(retrieved: list[list[str]], expected: list[str]) -> int | None:
    """Return the 1-based rank of the first result matching an expected reference.

    retrieved[i] holds the normalized references of the result at rank i + 1
    (one reference for a legal chunk, possibly several for a fixed-size chunk).
    Returns None if no result matches.
    """
    for rank, references in enumerate(retrieved, start=1):
        if any(reference in expected for reference in references):
            return rank
    return None


def hit_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose first hit is at rank k or better."""
    hits = sum(1 for rank in ranks if rank is not None and rank <= k)
    return hits / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of 1 / rank, counting 0 when there is no hit."""
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)


def chunk_body(chunk: Chunk) -> str:
    """Text of a chunk without its header line."""
    return chunk["text"].split("\n", 1)[1]


def make_fixed_chunks(
    chunks: list[Chunk], size: int = 200, step: int = 150
) -> list[FixedChunk]:
    """Split the whole text into windows of `size` words, moving by `step` words.

    The text is the same as in the legal chunks (bodies, without headers),
    so only the way it is cut differs. Each window keeps the normalized
    references of its words, in order, without duplicates.
    """
    # Two parallel lists: every word, and the reference it comes from.
    words: list[str] = []
    word_references: list[str] = []
    for chunk in chunks:
        body_words = chunk_body(chunk).split()
        words.extend(body_words)
        word_references.extend(
            [normalize_reference(chunk["reference"])] * len(body_words)
        )

    windows: list[FixedChunk] = []
    for start in range(0, len(words), step):
        window_references = word_references[start : start + size]
        windows.append(
            {
                "text": " ".join(words[start : start + size]),
                # dict.fromkeys removes duplicates and keeps the order
                "references": list(dict.fromkeys(window_references)),
            }
        )
        if start + size >= len(words):  # this window reached the end
            break
    return windows


def retrieve_references(
    index: faiss.Index, references: list[list[str]], query_vector: np.ndarray, k: int
) -> list[list[str]]:
    """Return the references of the top-k chunks for one query, best first."""
    _, positions = index.search(query_vector.reshape(1, -1).astype(np.float32), k)
    return [references[position] for position in positions[0] if position != -1]


def summarize(ranks: list[int | None]) -> dict[str, float]:
    """Hit@k for every k in K_VALUES, and MRR."""
    scores = {f"hit@{k}": hit_at_k(ranks, k) for k in K_VALUES}
    scores["mrr"] = mean_reciprocal_rank(ranks)
    return scores


def main() -> None:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    chunks: list[Chunk] = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    model = load_model()
    query_vectors = [embed_query(model, question["question"]) for question in questions]

    # Method A: our legal-structure chunks, with the committed index.
    legal_index = load_index(chunks)
    legal_references = [[normalize_reference(chunk["reference"])] for chunk in chunks]

    # Method B: naive fixed-size windows, embedded now (not committed).
    fixed_chunks = make_fixed_chunks(chunks)
    fixed_index = build_index(
        embed_passages(model, [chunk["text"] for chunk in fixed_chunks])
    )
    fixed_references = [chunk["references"] for chunk in fixed_chunks]

    methods = {
        "legal_structure": (legal_index, legal_references),
        "fixed_size_200_words": (fixed_index, fixed_references),
    }
    results: dict = {"num_questions": len(questions), "methods": {}}
    for name, (index, references) in methods.items():
        ranks = [
            first_hit_rank(
                retrieve_references(index, references, vector, MAX_K),
                question["expected"],
            )
            for question, vector in zip(questions, query_vectors)
        ]
        results["methods"][name] = {
            "num_chunks": index.ntotal,
            "scores": summarize(ranks),
            "by_language": {
                language: summarize(
                    [r for r, q in zip(ranks, questions) if q["language"] == language]
                )
                for language in ("fr", "en")
            },
            "ranks": {q["id"]: rank for q, rank in zip(questions, ranks)},
        }

    RESULTS_FILE.write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"{len(questions)} questions\n")
    print(f"{'method':<22}{'chunks':>7}" + "".join(f"{k:>8}" for k in summarize([1])))
    for name, result in results["methods"].items():
        line = "".join(f"{value:>8.2f}" for value in result["scores"].values())
        print(f"{name:<22}{result['num_chunks']:>7}{line}")
    print(f"\nDetails written to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
