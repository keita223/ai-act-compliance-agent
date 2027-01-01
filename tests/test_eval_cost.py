"""Tests for the cost and latency report."""

import pytest

from ai_act_agent.eval_cost import (
    GEMINI_PRICE,
    cost_per_case,
    cost_usd,
    latency_per_node,
    ok_records,
    percentile,
    tokens_per_node,
)


def node(calls=1, input_tokens=100, output_tokens=10, latency_s=1.0) -> dict:
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_s": latency_s,
    }


def record(**usage) -> dict:
    return {"status": "ok", "usage": usage}


@pytest.mark.parametrize(
    ("values", "q", "expected"),
    [
        ([1, 2, 3, 4], 50, 2),
        ([4, 3, 2, 1], 95, 4),  # unsorted input
        ([1, 2, 3, 4], 0, 1),
        ([7.5], 95, 7.5),
    ],
)
def test_percentile(values, q, expected) -> None:
    assert percentile(values, q) == expected


def test_percentile_of_nothing() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)


def test_ok_records_leave_errors_out() -> None:
    runs = [{"a": record(), "b": {"status": "error"}}, {"a": record()}]
    assert len(ok_records(runs)) == 2


def test_latency_absent_node_is_not_zero() -> None:
    prohibited = record(classify=node(latency_s=3.0), write=node(0, 0, 0, 0))
    high = record(
        classify=node(latency_s=5.0),
        research=node(latency_s=2.0),
        audit=node(latency_s=4.0),
        write=node(0, 0, 0, 0),
    )
    latencies = latency_per_node([prohibited, high])
    assert latencies["research"] == [2.0]  # not [0, 2.0]
    assert latencies["write"] == [0, 0]  # ran without LLM
    assert latencies["total"] == [3.0, 11.0]


def test_unknown_tokens_are_not_zero() -> None:
    records = [
        record(classify=node(input_tokens=None, output_tokens=None)),
        record(classify=node(calls=2, input_tokens=300, output_tokens=30)),
    ]
    totals = tokens_per_node(records)
    assert totals["classify"] == {
        "calls": 3,
        "input_tokens": 300,
        "output_tokens": 30,
        "unknown_tokens": 1,
    }
    assert totals["total"]["unknown_tokens"] == 1


def test_cost() -> None:
    assert cost_usd(1_000_000, 1_000_000, GEMINI_PRICE) == pytest.approx(2.80)
    costs = cost_per_case(
        [record(classify=node(input_tokens=1_000_000, output_tokens=0))],
        GEMINI_PRICE,
    )
    assert costs == [pytest.approx(0.30)]
