"""Measure query rewriting on the 28 retrieval questions (stage 2 eval set).

Variants compared, everything else unchanged (index, embedding model, metrics):
- original: the question as written by the user (stage 2 baseline)
- rewritten (RRF): up to 3 English queries in the Act's wording, by the LLM
- original+rewritten (max score): both, keeping the best similarity per chunk.
  Kept to document a pitfall: rewritten queries score higher, so they crush
  the original question's results.
- original+rewritten (RRF): both, fused by rank. Used by `research`.

Rewrites are cached in a committed JSON file, with the provider and model that
wrote them, so the numbers can be computed again without calling the LLM.
"""

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.embeddings import embed_query, load_model
from ai_act_agent.eval_retrieval import (
    MAX_K,
    QUESTIONS_FILE,
    first_hit_rank,
    normalize_reference,
    summarize,
)
from ai_act_agent.llm import call_llm_json, default_providers
from ai_act_agent.paths import EVAL_DIR
from ai_act_agent.researcher import SearchQueries
from ai_act_agent.search import (
    SearchResult,
    load_index,
    reciprocal_rank_fusion,
    search,
)

REWRITES_FILE = EVAL_DIR / "rewritten_queries.json"
RESULTS_FILE = EVAL_DIR / "rewriting_results.json"
LANGUAGES = ("fr", "en")
# Free tier of the pinned model: 15 requests per minute -> one call every 4 s.
SECONDS_BETWEEN_CALLS = 4.5

# Close to researcher.QUERY_SYSTEM_PROMPT, but without the classification
# context: here we measure the idea of rewriting, not the whole pipeline.
REWRITE_PROMPT = """You help find provisions of the EU AI Act.
Rewrite the user's question as short search queries in English, using the
wording of the Regulation (e.g. "AI systems intended to interact directly with
natural persons", not "chatbot")."""


def rewrite_question(question: str, **llm_options: object) -> dict:
    """Up to 3 English queries in the Act's wording, and who wrote them.

    Only the question text is sent: never the expected references or the
    evidence, otherwise the measured gain would be fake (data leakage).
    """
    result = call_llm_json(REWRITE_PROMPT, question, SearchQueries, **llm_options)
    last = result.attempts[-1]
    return {
        "queries": result.value.queries,
        "provider": last.provider,
        "model": last.model,
    }


def load_or_create_rewrites(
    questions: list[dict],
    path: Path = REWRITES_FILE,
    pause_s: float = 0.0,
    **llm_options: object,
) -> dict[str, dict]:
    """Read the cache; call the LLM only for questions not in it; save.

    `pause_s` waits between LLM calls to stay under the free-tier rate limit.
    """
    rewrites = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [q for q in questions if q["id"] not in rewrites]
    for number, question in enumerate(missing):
        if number and pause_s:
            time.sleep(pause_s)
        rewrites[question["id"]] = rewrite_question(question["question"], **llm_options)
    if missing or not path.exists():
        path.write_text(
            json.dumps(rewrites, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return rewrites


def fused_search(
    queries: list[str],
    search_fn: Callable[[str], list[SearchResult]],
    k: int = MAX_K,
    method: Literal["rrf", "max"] = "rrf",
) -> list[SearchResult]:
    """Search each query and merge the lists into one top k (per chunk).

    "rrf": Reciprocal Rank Fusion (only ranks count). "max": best similarity
    per chunk; biased, because scores of different queries are not comparable.
    Fusion is per chunk (not per article) to stay comparable with stage 2.
    """
    result_lists = [search_fn(query) for query in queries]
    if method == "rrf":
        return reciprocal_rank_fusion(result_lists)[:k]

    best: dict[str, SearchResult] = {}
    for results in result_lists:
        for result in results:
            chunk_id = result["id"]
            if chunk_id not in best or result["score"] > best[chunk_id]["score"]:
                best[chunk_id] = result
    ranked = sorted(best.values(), key=lambda result: result["score"], reverse=True)
    return ranked[:k]


def rank_of(results: list[SearchResult], expected: list[str]) -> int | None:
    """Rank of the first result matching an expected reference (article level)."""
    retrieved = [[normalize_reference(result["reference"])] for result in results]
    return first_hit_rank(retrieved, expected)


def main() -> None:
    """Ranks for each variant -> scores (all, fr, en) -> JSON file + table."""
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    # Pin one provider (no fallback): all rewrites come from the same model.
    pinned = [default_providers()[0]]
    rewrites = load_or_create_rewrites(
        questions, pause_s=SECONDS_BETWEEN_CALLS, providers=pinned
    )

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    model = load_model()
    index = load_index(chunks)

    # Deeper lists than k, so that fusion can promote a chunk ranked 6th or more.
    def search_fn(query: str) -> list[SearchResult]:
        return search(embed_query(model, query), index, chunks, 4 * MAX_K)

    def queries_of(q: dict) -> list[str]:
        return rewrites[q["id"]]["queries"]

    variants = {
        "original": (lambda q: [q["question"]], "rrf"),
        "rewritten (rrf)": (queries_of, "rrf"),
        "orig+rewr (max)": (lambda q: [q["question"], *queries_of(q)], "max"),
        "orig+rewr (rrf)": (lambda q: [q["question"], *queries_of(q)], "rrf"),
    }
    writers = sorted({f"{r['provider']}/{r['model']}" for r in rewrites.values()})
    results: dict = {
        "num_questions": len(questions),
        "rewritten_by": writers,
        "variants": {},
    }
    for name, (make_queries, method) in variants.items():
        ranks = {
            q["id"]: rank_of(
                fused_search(make_queries(q), search_fn, MAX_K, method), q["expected"]
            )
            for q in questions
        }
        by_language = {
            language: summarize(
                [ranks[q["id"]] for q in questions if q["language"] == language]
            )
            for language in LANGUAGES
        }
        results["variants"][name] = {
            "scores": summarize(list(ranks.values())),
            "by_language": by_language,
            "ranks": ranks,
        }

    RESULTS_FILE.write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print_report(results, questions)


def print_report(results: dict, questions: list[dict]) -> None:
    """Score table, then the questions whose rank changed."""
    metrics = list(summarize([1]))
    print(f"{len(questions)} questions, rewritten by {results['rewritten_by']}\n")
    print(f"{'variant':<20}{'scope':>6}" + "".join(f"{m:>8}" for m in metrics))
    for name, variant in results["variants"].items():
        rows = {"all": variant["scores"], **variant["by_language"]}
        for scope, scores in rows.items():
            line = "".join(f"{scores[m]:>8.2f}" for m in metrics)
            print(f"{name:<20}{scope:>6}{line}")

    print("\nRank changes (" + " -> ".join(results["variants"]) + "):")
    variants = results["variants"]
    for q in questions:
        ranks = [variants[name]["ranks"][q["id"]] for name in variants]
        if len(set(ranks)) > 1:
            path = " -> ".join(str(rank) for rank in ranks)
            print(f"  {q['id']} ({q['language']}): {path}")
    print(f"\nDetails written to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
