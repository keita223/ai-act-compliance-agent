"""Run the full pipeline on the annotated cases, then score the classification.

Two separate steps:
- run (costly: LLM calls): every output is saved in RESULTS_FILE. A case
  already done is skipped; a case that failed (503, quota...) is retried at the
  next run. One pinned provider, so the numbers belong to one model.
- score (free): reads RESULTS_FILE and computes the metrics, per split.
  Never tune the prompts by looking at the test cases.
"""

import argparse
import json
import math
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.classifier import RiskLevel
from ai_act_agent.embeddings import embed_query, load_model
from ai_act_agent.eval_cases import EvalCase, Split, load_cases
from ai_act_agent.llm import default_providers
from ai_act_agent.paths import EVAL_DIR
from ai_act_agent.pipeline import (
    RESULT_KEYS,
    SEARCH_DEPTH,
    PipelineState,
    build_graph,
    llm_usage,
)
from ai_act_agent.references import build_reference_texts
from ai_act_agent.search import SearchResult, load_index, search

RESULTS_FILE = EVAL_DIR / "pipeline_results.json"
SECONDS_BETWEEN_CASES = 5.0  # ~6 calls per case: stays under 15 requests/minute
ABSTAIN: RiskLevel = "needs_more_information"
# Higher = more obligations. Predicting lower than the truth misses obligations.
SEVERITY: dict[str, int] = {
    "out_of_scope": 0,
    "minimal_risk": 1,
    "limited_risk": 2,
    "high_risk": 3,
    "prohibited": 4,
}

# ---------- run ----------


def record_from_state(state: PipelineState) -> dict:
    """What we keep from one pipeline run (JSON-serializable).

    Keys: status "ok", risk_level, transparency, checks (the classifier's
    checklist), obligations (references found
    by the researcher, [] on the short path), assessments (model_dump of each
    audit assessment, [] on the short path), report (model_dump of the report),
    usage (pipeline.llm_usage), providers (sorted list of who answered),
    ran_at (ISO date, UTC).
    """
    classification = state["classification"]
    research = state.get("research")
    audit = state.get("audit")
    providers = {
        attempt.provider
        for key in RESULT_KEYS.values()
        if state.get(key) is not None
        for attempt in state[key].attempts
    }
    return {
        "status": "ok",
        "risk_level": classification.risk_level,
        "transparency": classification.transparency_obligations,
        # The checklist, to understand an error without running the case again.
        "checks": (
            classification.checks.model_dump() if classification.checks else None
        ),
        "obligations": [o.reference for o in research.obligations] if research else [],
        "assessments": [a.model_dump() for a in audit.assessments] if audit else [],
        "report": state["writing"].report.model_dump(),
        "usage": llm_usage(state),
        "providers": sorted(providers),
        "ran_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def run_cases(
    cases: list[EvalCase],
    invoke: Callable[[dict], PipelineState],
    results: dict[str, dict],
    save: Callable[[dict[str, dict]], None],
    pause_s: float = SECONDS_BETWEEN_CASES,
) -> dict[str, dict]:
    """Run each case not yet done; save after every case (resume after a crash).

    Args:
        cases: The cases to run.
        invoke: The compiled graph's `invoke` (a fake in tests).
        results: Previous results {case_id: record}; updated in place.
        save: Writes the results (to RESULTS_FILE in main, nothing in tests).
        pause_s: Pause between two cases that called the LLM.

    A case whose record has status "ok" is skipped. Any exception during a case
    gives {"status": "error", "error": "<type>: <message>"}: it is a technical
    failure, not a wrong answer, and it is retried at the next run.
    """
    called_llm = False
    for case in cases:
        if results.get(case.id, {}).get("status") == "ok":
            continue  # already done: no new LLM call
        if called_llm and pause_s:
            time.sleep(pause_s)  # stay under the requests-per-minute quota
        called_llm = True

        inputs = {
            "description": case.description,
            "role": case.role,
            "measures": case.measures,
        }
        try:
            results[case.id] = record_from_state(invoke(inputs))
        except Exception as error:  # any failure is recorded, not raised
            results[case.id] = {
                "status": "error",
                "error": f"{type(error).__name__}: {error}"[:500],
                "ran_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        print(f"{case.id}: {results[case.id]['status']}", flush=True)
        save(results)  # after every case: nothing is lost if the run stops
    return results


# ---------- score ----------


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a proportion, good for small n.

    (0.0, 1.0) when n == 0. Example: 17 out of 20 -> about (0.64, 0.95).
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def is_under_classified(expected: RiskLevel, predicted: RiskLevel) -> bool:
    """The serious error: a lower level than the truth (obligations missed).

    An abstention (needs_more_information) is never under-classified, and a
    "needs_more_information" truth cannot be under-classified either.
    """
    if ABSTAIN in (expected, predicted):
        return False
    return SEVERITY[predicted] < SEVERITY[expected]


def classification_metrics(cases: list[EvalCase], results: dict[str, dict]) -> dict:
    """Metrics of the classifier on the cases that ran without error.

    Returns a dict with:
        n, errors (ids with a technical error or not run),
        accuracy {"correct", "n", "rate", "ci"},
        abstentions {"count", "ids"} (predicted needs_more_information, truth
        different),
        under_classified {"count", "ids"},
        transparency {"correct", "n", "rate", "ci"},
        per_class {level: {"support", "recall", "precision"}}
        (recall / precision None when undefined),
        confusion {"expected -> predicted": count}.
    """
    done = [c for c in cases if results.get(c.id, {}).get("status") == "ok"]
    errors = [c.id for c in cases if c not in done]
    pairs = [(c, results[c.id]) for c in done]

    correct = sum(1 for c, r in pairs if r["risk_level"] == c.expected_risk_level)
    abstained = [
        c.id
        for c, r in pairs
        if r["risk_level"] == ABSTAIN and c.expected_risk_level != ABSTAIN
    ]
    under = [
        c.id
        for c, r in pairs
        if is_under_classified(c.expected_risk_level, r["risk_level"])
    ]
    transparency_ok = sum(
        1 for c, r in pairs if r["transparency"] == c.expected_transparency
    )

    per_class: dict[str, dict] = {}
    levels = {c.expected_risk_level for c in done} | {r["risk_level"] for _, r in pairs}
    for level in sorted(levels):
        truth = [r for c, r in pairs if c.expected_risk_level == level]
        predicted = [(c, r) for c, r in pairs if r["risk_level"] == level]
        hits = sum(1 for r in truth if r["risk_level"] == level)
        per_class[level] = {
            "support": len(truth),
            "recall": hits / len(truth) if truth else None,
            "precision": hits / len(predicted) if predicted else None,
        }

    confusion = Counter(
        f"{c.expected_risk_level} -> {r['risk_level']}" for c, r in pairs
    )
    n = len(done)
    return {
        "n": n,
        "errors": errors,
        "accuracy": rate(correct, n),
        "abstentions": {"count": len(abstained), "ids": abstained},
        "under_classified": {"count": len(under), "ids": under},
        "transparency": rate(transparency_ok, n),
        "per_class": per_class,
        "confusion": dict(sorted(confusion.items())),
    }


def rate(correct: int, n: int) -> dict:
    """Count, rate and Wilson interval together (never a rate without n)."""
    low, high = wilson_interval(correct, n)
    return {
        "correct": correct,
        "n": n,
        "rate": correct / n if n else None,
        "ci": [round(low, 3), round(high, 3)],
    }


def print_metrics(split: Split, metrics: dict) -> None:
    """Readable summary of one split: counts, rates, intervals, confusion."""

    def show(name: str, value: dict) -> str:
        if value["rate"] is None:
            return f"{name}: no case"
        low, high = value["ci"]
        return (
            f"{name}: {value['correct']}/{value['n']} = {value['rate']:.0%} "
            f"(95% CI {low:.0%}-{high:.0%})"
        )

    print(f"\n===== {split}: {metrics['n']} cases scored =====")
    if metrics["errors"]:
        print(f"Not scored (technical error or not run): {metrics['errors']}")
    print(show("Risk level accuracy (strict)", metrics["accuracy"]))
    print(show("Transparency accuracy", metrics["transparency"]))
    abstentions = metrics["abstentions"]
    print(
        f"Abstentions (needs more information): {abstentions['count']} "
        f"{abstentions['ids']}"
    )
    under = metrics["under_classified"]
    print(f"Under-classified (serious errors): {under['count']} {under['ids']}")
    print("Per class (support, recall, precision):")
    for level, numbers in metrics["per_class"].items():
        recall = "-" if numbers["recall"] is None else f"{numbers['recall']:.0%}"
        precision = (
            "-" if numbers["precision"] is None else f"{numbers['precision']:.0%}"
        )
        print(f"  {level:<24} {numbers['support']:>3}  {recall:>5}  {precision:>5}")
    print("Confusion (expected -> predicted):")
    for pair, count in metrics["confusion"].items():
        marker = "" if pair.split(" -> ")[0] == pair.split(" -> ")[1] else "  <-- error"
        print(f"  {pair}: {count}{marker}")


# ---------- compare two runs ----------


def compare_runs(
    cases: list[EvalCase], before: dict[str, dict], after: dict[str, dict]
) -> list[dict]:
    """Cases whose predicted level changed between two runs.

    Only cases scored in both runs. Each change has a verdict:
    "fixed" (wrong -> right), "broken" (right -> wrong) or "changed" (wrong ->
    wrong, another level).
    """
    changes: list[dict] = []
    for case in cases:
        old, new = before.get(case.id, {}), after.get(case.id, {})
        if old.get("status") != "ok" or new.get("status") != "ok":
            continue
        if old["risk_level"] == new["risk_level"]:
            continue
        was_right = old["risk_level"] == case.expected_risk_level
        is_right = new["risk_level"] == case.expected_risk_level
        verdict = "fixed" if is_right else "broken" if was_right else "changed"
        changes.append(
            {
                "id": case.id,
                "split": case.split,
                "expected": case.expected_risk_level,
                "before": old["risk_level"],
                "after": new["risk_level"],
                "verdict": verdict,
            }
        )
    return changes


def print_comparison(
    cases: list[EvalCase], before: dict[str, dict], after: dict[str, dict]
) -> None:
    """Side by side, per split: accuracy and serious errors, then the changes."""
    for split in ("dev", "test"):
        subset = [c for c in cases if c.split == split]
        old = classification_metrics(subset, before)
        new = classification_metrics(subset, after)
        print(f"\n===== {split} =====")
        for name in ("accuracy", "transparency"):
            print(
                f"{name}: {old[name]['correct']}/{old[name]['n']} -> "
                f"{new[name]['correct']}/{new[name]['n']}"
            )
        for name in ("under_classified", "abstentions"):
            print(
                f"{name}: {old[name]['count']} {old[name]['ids']} -> "
                f"{new[name]['count']} {new[name]['ids']}"
            )
    print("\nChanged cases:")
    for change in compare_runs(cases, before, after) or [None]:
        if change is None:
            print("  none")
            break
        print(
            f"  {change['id']} ({change['split']}): expected {change['expected']}, "
            f"{change['before']} -> {change['after']}  [{change['verdict']}]"
        )


# ---------- command line ----------


def load_results(path: Path = RESULTS_FILE) -> dict[str, dict]:
    """Previous results, or {} the first time."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_results(results: dict[str, dict], path: Path = RESULTS_FILE) -> None:
    """Write the results, sorted by case id (stable diffs in Git)."""
    ordered = dict(sorted(results.items()))
    path.write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Run every case (pinned Gemini, resume), then print dev and test metrics.

    Options: --score-only (no LLM call), --split dev|test (run only one split),
    --results FILE (another results file, e.g. for a new version of a prompt),
    --compare BEFORE AFTER (no LLM call).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true", help="No LLM call")
    parser.add_argument("--split", choices=["dev", "test"], help="Run one split")
    parser.add_argument("--results", type=Path, default=RESULTS_FILE)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()

    cases = load_cases()
    if args.compare:
        before, after = (load_results(path) for path in args.compare)
        print_comparison(cases, before, after)
        return

    results = load_results(args.results)

    if not args.score_only:
        chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        texts = build_reference_texts(chunks)
        model = load_model()
        index = load_index(chunks)

        def search_fn(query: str) -> list[SearchResult]:
            return search(embed_query(model, query), index, chunks, SEARCH_DEPTH)

        # Pinned provider: every number belongs to one model (no fallback).
        pinned = [default_providers()[0]]
        graph = build_graph(texts, search_fn, providers=pinned)
        to_run = [c for c in cases if args.split in (None, c.split)]
        run_cases(
            to_run, graph.invoke, results, lambda r: save_results(r, args.results)
        )

    for split in ("dev", "test"):
        subset = [c for c in cases if c.split == split]
        print_metrics(split, classification_metrics(subset, results))


if __name__ == "__main__":
    main()
