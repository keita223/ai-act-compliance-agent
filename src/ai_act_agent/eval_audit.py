"""Audit quality and run-to-run variance, from saved results (no LLM call).

- researcher: recall of `must_find` (expected references among the obligations);
- auditor, applicability: `must_not_apply` references marked "applies";
- auditor, status: expected met/gap vs what the auditor said
  ("gap -> met" is the worst error: it tells the user they comply);
- variance: the same code run N times; stability of the risk level per case,
  accuracy mean / min / max.

Usage:
    uv run python -m ai_act_agent.eval_audit RUN1.json [RUN2.json ...]
"""

import argparse
import json
from pathlib import Path

from ai_act_agent.eval_cases import EvalCase, load_cases
from ai_act_agent.references import document_reference


def belongs_to(found: str, expected: str) -> bool:
    """True if `found` is `expected` or one of its paragraphs/points.

    "Article 26(11)" belongs to "Article 26"; "Article 26" belongs to
    "Article 26"; "Article 26" does not belong to "Article 26(11)".
    Use document_reference for the article / annex level.
    """
    # "Article 2" must not swallow "Article 26(1)": the next character must be
    # "(" (a paragraph) or "," (a section or point of an annex).
    return found == expected or found.startswith((expected + "(", expected + ","))


def find_assessment(reference: str, assessments: list[dict]) -> dict | None:
    """The assessment of this exact reference, else of its whole article or
    annex (decision 5.4-1b), else None (not assessed)."""
    for wanted in (reference, document_reference(reference)):
        for assessment in assessments:
            if assessment["reference"] == wanted:
                return assessment
    return None


def audit_metrics(cases: list[EvalCase], results: dict[str, dict]) -> dict:
    """Audit quality over the cases scored ("ok") in one run.

    Returns:
        {"must_find": {"found": int, "expected": int, "missing": [[id, ref]]},
         "must_not_apply": {"checked": int, "violations": [[id, ref]],
                            "uncertain": [[id, ref]]},
         "statuses": {"n": int, "correct": int,
                      "gap_as_met": [[id, ref]],    # worst error
                      "met_as_gap": [[id, ref]],    # false alarm
                      "unknown": [[id, ref]],       # prudence
                      "not_assessed": [[id, ref]]}}
    must_find: an expected reference is found if one of the researched
    obligations belongs to it. must_not_apply: every assessment that belongs to
    the reference is checked; "applies" is a violation, "uncertain" is listed.
    A status that is neither right, nor one of the 3 errors (e.g. the
    provision was judged not applicable) counts as not assessed.
    """
    found = expected = checked = correct = n_statuses = 0
    missing: list[list[str]] = []
    violations: list[list[str]] = []
    uncertain: list[list[str]] = []
    buckets: dict[str, list[list[str]]] = {
        "gap_as_met": [],
        "met_as_gap": [],
        "unknown": [],
        "not_assessed": [],
    }

    for case in cases:
        record = results.get(case.id, {})
        if record.get("status") != "ok":
            continue
        obligations = record["obligations"]
        assessments = record["assessments"]

        for reference in case.must_find:
            expected += 1
            if any(belongs_to(found_ref, reference) for found_ref in obligations):
                found += 1
            else:
                missing.append([case.id, reference])

        for reference in case.must_not_apply:
            checked += 1
            related = [a for a in assessments if belongs_to(a["reference"], reference)]
            values = {a["applicability"] for a in related}
            if "applies" in values:
                violations.append([case.id, reference])
            elif "uncertain" in values:
                uncertain.append([case.id, reference])

        for reference, wanted in case.expected_status.items():
            n_statuses += 1
            assessment = find_assessment(reference, assessments)
            status = assessment["status"] if assessment else None
            if status == wanted:
                correct += 1
            elif wanted == "gap" and status == "met":
                buckets["gap_as_met"].append([case.id, reference])
            elif wanted == "met" and status == "gap":
                buckets["met_as_gap"].append([case.id, reference])
            elif status == "unknown":
                buckets["unknown"].append([case.id, reference])
            else:
                buckets["not_assessed"].append([case.id, reference])

    return {
        "must_find": {"found": found, "expected": expected, "missing": missing},
        "must_not_apply": {
            "checked": checked,
            "violations": violations,
            "uncertain": uncertain,
        },
        "statuses": {"n": n_statuses, "correct": correct, **buckets},
    }


def variance(cases: list[EvalCase], runs: list[dict[str, dict]]) -> dict:
    """Stability of the risk level across runs (cases "ok" in every run).

    Returns:
        {"n": int, "stable": [ids], "unstable": {id: [level per run]},
         "accuracy_per_run": [float], "mean": float, "min": float, "max": float}
    """
    common = [
        case
        for case in cases
        if all(run.get(case.id, {}).get("status") == "ok" for run in runs)
    ]
    stable: list[str] = []
    unstable: dict[str, list[str]] = {}
    for case in common:
        levels = [run[case.id]["risk_level"] for run in runs]
        if len(set(levels)) == 1:
            stable.append(case.id)
        else:
            unstable[case.id] = levels

    accuracy = (
        [
            sum(run[c.id]["risk_level"] == c.expected_risk_level for c in common)
            / len(common)
            for run in runs
        ]
        if common
        else []
    )
    return {
        "n": len(common),
        "stable": stable,
        "unstable": unstable,
        "accuracy_per_run": accuracy,
        "mean": sum(accuracy) / len(accuracy) if accuracy else None,
        "min": min(accuracy, default=None),
        "max": max(accuracy, default=None),
    }


def print_audit(name: str, metrics: dict) -> None:
    """One block per run: researcher recall, applicability, statuses."""
    find, apply, statuses = (
        metrics["must_find"],
        metrics["must_not_apply"],
        metrics["statuses"],
    )
    print(f"  {name}")
    print(
        f"    must_find: {find['found']}/{find['expected']} found; "
        f"missing {find['missing']}"
    )
    print(
        f"    must_not_apply: {len(apply['violations'])} violation(s) "
        f"out of {apply['checked']} {apply['violations']}; "
        f"uncertain {apply['uncertain']}"
    )
    print(
        f"    statuses: {statuses['correct']}/{statuses['n']} correct; "
        f"GAP AS MET {statuses['gap_as_met']}; met as gap "
        f"{statuses['met_as_gap']}; unknown {statuses['unknown']}; "
        f"not assessed {statuses['not_assessed']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Pipeline results files")
    args = parser.parse_args()

    cases = load_cases()
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.runs]
    for split in ("dev", "test"):
        subset = [case for case in cases if case.split == split]
        print(f"\n===== {split} =====")
        for path, run in zip(args.runs, runs):
            print_audit(path.name, audit_metrics(subset, run))
        if len(runs) > 1:
            spread = variance(subset, runs)
            print(
                f"  variance over {len(runs)} runs, {spread['n']} cases: "
                f"{len(spread['stable'])} stable, unstable {spread['unstable']}"
            )
            per_run = ", ".join(f"{a:.0%}" for a in spread["accuracy_per_run"])
            if spread["mean"] is not None:
                print(
                    f"  risk level accuracy per run: {per_run} "
                    f"(mean {spread['mean']:.0%}, min {spread['min']:.0%}, "
                    f"max {spread['max']:.0%})"
                )


if __name__ == "__main__":
    main()
