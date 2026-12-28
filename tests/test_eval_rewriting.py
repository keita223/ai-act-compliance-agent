"""Tests for the query rewriting evaluation (no network, no embedding model)."""

import json

from fakes import PROVIDER_A, FakeClient, factory_for

from ai_act_agent.eval_rewriting import fused_search, load_or_create_rewrites, rank_of

QUESTIONS = [
    {"id": "q1", "question": "Un chatbot pour mes clients", "expected": ["Article 50"]},
    {"id": "q2", "question": "Tri de CV", "expected": ["Annex III, point 4"]},
]


def llm_options(clients: dict) -> dict:
    return {"providers": [PROVIDER_A], "client_factory": factory_for(clients)}


def test_rewrites_are_cached(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    path = tmp_path / "rewrites.json"
    clients = {"a": FakeClient('{"queries": ["interact with natural persons"]}')}

    first = load_or_create_rewrites(QUESTIONS, path, **llm_options(clients))
    calls_after_first_run = len(clients["a"].calls)
    second = load_or_create_rewrites(QUESTIONS, path, **llm_options(clients))

    assert calls_after_first_run == 2  # one LLM call per question
    assert len(clients["a"].calls) == 2  # second run: everything from the cache
    assert first == second == json.loads(path.read_text(encoding="utf-8"))
    assert first["q1"] == {
        "queries": ["interact with natural persons"],
        "provider": "a",  # who wrote the rewrite is recorded
        "model": "model-a",
    }


def test_only_missing_questions_are_rewritten(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    path = tmp_path / "rewrites.json"
    cached = {"queries": ["cached query"], "provider": "x", "model": "m"}
    path.write_text(json.dumps({"q1": cached}), encoding="utf-8")
    clients = {"a": FakeClient('{"queries": ["new query"]}')}

    rewrites = load_or_create_rewrites(QUESTIONS, path, **llm_options(clients))

    assert len(clients["a"].calls) == 1
    assert rewrites["q1"] == cached
    assert rewrites["q2"]["queries"] == ["new query"]


def test_expected_answer_never_sent_to_the_llm(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY_A", "key-a")
    clients = {"a": FakeClient('{"queries": ["q"]}')}

    load_or_create_rewrites(QUESTIONS, tmp_path / "r.json", **llm_options(clients))

    for call in clients["a"].calls:
        sent = json.dumps(call["messages"])
        assert "Article 50" not in sent and "Annex III" not in sent


def result(chunk_id: str, reference: str, score: float) -> dict:
    return {"id": chunk_id, "reference": reference, "text": "", "score": score}


def test_fused_search_max_keeps_best_score_per_chunk() -> None:
    hits = {
        "query 1": [
            result("c1", "Article 50(1)", 0.80),
            result("c2", "Article 4", 0.70),
        ],
        "query 2": [
            result("c1", "Article 50(1)", 0.90),
            result("c3", "Article 26", 0.85),
        ],
    }

    fused = fused_search(["query 1", "query 2"], hits.__getitem__, k=5, method="max")

    assert [r["id"] for r in fused] == ["c1", "c3", "c2"]
    assert fused[0]["score"] == 0.90


def test_fused_search_rrf_ignores_score_scale() -> None:
    # "legal" query: high scores; "user" query: low scores but a different top 1.
    hits = {
        "legal": [result("c1", "Article 50(1)", 0.95), result("c2", "Article 4", 0.94)],
        "user": [result("c2", "Article 4", 0.70), result("c3", "Article 26", 0.69)],
    }

    by_max = fused_search(["legal", "user"], hits.__getitem__, k=3, method="max")
    by_rrf = fused_search(["legal", "user"], hits.__getitem__, k=3, method="rrf")

    assert by_max[0]["id"] == "c1"  # the high-scoring query wins alone
    assert by_rrf[0]["id"] == "c2"  # found by both queries: wins with RRF


def test_fused_search_respects_k() -> None:
    hits = {"q": [result(f"c{i}", "Article 4", 1 - i / 10) for i in range(8)]}
    assert len(fused_search(["q"], hits.__getitem__, k=5)) == 5


def test_rank_of_uses_article_level() -> None:
    results = [result("c2", "Article 4", 0.9), result("c1", "Article 50(1)", 0.8)]
    assert rank_of(results, ["Article 50"]) == 2
    assert rank_of(results, ["Article 99"]) is None
