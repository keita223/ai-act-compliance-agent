"""Cost and latency per node, from saved pipeline results (no LLM call).

Latency is the time spent in LLM calls only (retries and fallbacks included);
FAISS search, embeddings and the pause between cases are not counted.
Cost: the evaluation ran on a free tier (0 EUR paid). The estimate below uses
the paid-tier price of the pinned model, dated and sourced (prices change).

Usage:
    uv run python -m ai_act_agent.eval_cost RUN1.json [RUN2.json ...]
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

NODES = ("classify", "research", "audit", "write")


@dataclass(frozen=True)
class Price:
    """Paid-tier price in USD per 1M tokens, with where and when it was read."""

    model: str
    input_per_m: float
    output_per_m: float
    source: str
    checked_on: str


# Checked on the official pricing page; update both numbers AND the date.
GEMINI_PRICE = Price(
    model="gemini-3.5-flash-lite",
    input_per_m=0.30,
    output_per_m=2.50,
    source="https://ai.google.dev/gemini-api/docs/pricing",
    checked_on="2027-01-01",
)


def ok_records(runs: list[dict[str, dict]]) -> list[dict]:
    """Every record with status "ok", across all runs (errors are left out)."""
    return [
        record
        for run in runs
        for record in run.values()
        if record.get("status") == "ok"
    ]


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (0-100) with the nearest-rank method.

    Nearest rank: sort, then take the value at rank ceil(q/100 * n) (1-based).
    percentile([1, 2, 3, 4], 50) == 2; percentile([1, 2, 3, 4], 95) == 4.
    Raises ValueError on an empty list.
    """
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))  # 1-based
    return ordered[rank - 1]


def latency_per_node(records: list[dict]) -> dict[str, list[float]]:
    """Latency values per node, plus "total" (sum of the nodes of one case).

    A node that did not run for a case (e.g. research skipped for a
    prohibited system) is not in record["usage"]: do not count it as 0 s.
    A node that ran with 0 calls (the writer without LLM) counts as 0 s.
    """
    latencies: dict[str, list[float]] = {node: [] for node in (*NODES, "total")}
    for record in records:
        usage = record["usage"]
        for node, numbers in usage.items():
            latencies.setdefault(node, []).append(numbers["latency_s"])
        latencies["total"].append(sum(n["latency_s"] for n in usage.values()))
    return latencies


def tokens_per_node(records: list[dict]) -> dict[str, dict[str, int]]:
    """Sum of calls, input_tokens and output_tokens per node, plus "total".

    Tokens may be None (a provider without usage): count them in
    "unknown_tokens" (number of node runs concerned) instead of adding 0.
    Returns {node: {"calls": int, "input_tokens": int, "output_tokens": int,
                    "unknown_tokens": int}}.
    """

    def empty() -> dict[str, int]:
        return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "unknown_tokens": 0}

    totals: dict[str, dict[str, int]] = {node: empty() for node in (*NODES, "total")}
    for record in records:
        for node, numbers in record["usage"].items():
            for target in (totals.setdefault(node, empty()), totals["total"]):
                target["calls"] += numbers["calls"]
                if numbers["input_tokens"] is None or numbers["output_tokens"] is None:
                    target["unknown_tokens"] += 1
                    continue
                target["input_tokens"] += numbers["input_tokens"]
                target["output_tokens"] += numbers["output_tokens"]
    return totals


def cost_usd(input_tokens: int, output_tokens: int, price: Price) -> float:
    """Estimated cost in USD at the paid-tier price."""
    return (
        input_tokens / 1_000_000 * price.input_per_m
        + output_tokens / 1_000_000 * price.output_per_m
    )


def cost_per_case(records: list[dict], price: Price) -> list[float]:
    """Estimated cost of each case (all its nodes), in USD."""
    costs = []
    for record in records:
        usage = record["usage"].values()
        costs.append(
            cost_usd(
                sum(n["input_tokens"] or 0 for n in usage),
                sum(n["output_tokens"] or 0 for n in usage),
                price,
            )
        )
    return costs


def print_report(records: list[dict], price: Price) -> None:
    """A table per node: calls, tokens, median and p95 latency; then the
    cost per case (median, p95) and for all the records."""
    latencies = latency_per_node(records)
    tokens = tokens_per_node(records)
    print(f"{len(records)} case runs (status ok)\n")
    print("| Node | Calls | Input tokens | Output tokens | p50 latency | p95 latency |")
    print("|---|---|---|---|---|---|")
    for node in (*NODES, "total"):
        values, numbers = latencies[node], tokens[node]
        if not values:
            continue
        unknown = f" ({numbers['unknown_tokens']} unknown)" * bool(
            numbers["unknown_tokens"]
        )
        print(
            f"| {node} | {numbers['calls']} | {numbers['input_tokens']:,}{unknown} "
            f"| {numbers['output_tokens']:,} | {percentile(values, 50):.1f} s "
            f"| {percentile(values, 95):.1f} s |"
        )
    costs = cost_per_case(records, price)
    print(
        f"\nEstimated cost at the paid-tier price of {price.model} "
        f"(${price.input_per_m}/${price.output_per_m} per 1M tokens, "
        f"checked {price.checked_on}, {price.source}):"
    )
    print(
        f"  per case: p50 ${percentile(costs, 50):.4f}, "
        f"p95 ${percentile(costs, 95):.4f}; all {len(costs)} runs ${sum(costs):.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Pipeline results files")
    args = parser.parse_args()
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.runs]
    print_report(ok_records(runs), GEMINI_PRICE)


if __name__ == "__main__":
    main()
