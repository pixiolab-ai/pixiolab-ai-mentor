"""Chapter 12: compare two harness runs with the ship gate.

Reads two results.json files that run_tickets.py wrote for the same dataset,
turns each into what ship_gate() expects, and prints SHIP or HOLD with its
reasons. Exits with status 1 on HOLD, so it can fail a CI step.

    python evals/compare_runs.py evals/baseline.json evals/results.json
    python evals/compare_runs.py OLD NEW --claim-gain
    python evals/compare_runs.py OLD NEW --margin 0.3   # only to try it out

Not printed in the guide: it is the glue between Chapter 05's harness output
and Chapter 12's gate. Both runs must use the same dataset version and the
same cases. cost_per_task comes from each run's meta when you record it
there; without it the script says that the cost wasn't checked.
"""
import argparse
import json
import math
import sys
from collections import defaultdict

from gate import ship_gate


def per_case_scores(records: list[dict]) -> dict[str, float]:
    """One score per case: the share of its trials that passed."""
    trials = defaultdict(list)
    for r in records:
        trials[r["id"]].append(r["passed"])
    return {case: sum(t) / len(t) for case, t in trials.items()}


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else 0


def gate_summary(run: dict, cases: list[str]) -> dict:
    scores = per_case_scores(run["records"])
    return {"scores": [scores[c] for c in cases],  # same case order in both
            "cost_per_task": run["meta"].get("cost_per_task", 0.0),
            "p95_ms": p95([r["ms"] for r in run["records"]])}


def hard_failures(run: dict) -> dict[str, int]:
    """Zero-tolerance counts: here, outputs with an invalid category."""
    return {"invalid_category": sum(
        1 for r in run["records"]
        if r["checks"].get("valid_category") is False)}


def not_comparable(old: dict, new: dict) -> str | None:
    """Why these two runs can't be compared, or None."""
    a, b = old["meta"].get("dataset"), new["meta"].get("dataset")
    if a != b:
        return f"different datasets: {a} and {b}; run the baseline again"
    ids = [{r["id"] for r in run["records"]} for run in (old, new)]
    if not ids[0] or ids[0] != ids[1]:
        return ("different cases: " + ", ".join(sorted(ids[0] ^ ids[1])[:5])
                if ids[0] != ids[1] else "no cases")
    return None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--claim-gain", action="store_true")
    parser.add_argument("--margin", type=float, default=0.02)
    args = parser.parse_args(argv)
    if not 0 < args.margin < 1:
        parser.error("--margin must be between 0 and 1, for example 0.02")
    with open(args.old) as f:
        old = json.load(f)
    with open(args.new) as f:
        new = json.load(f)
    problem = not_comparable(old, new)
    if problem:
        print(f"HOLD: {problem}")
        return 1
    cases = sorted(per_case_scores(old["records"]))
    decision, reasons = ship_gate(
        gate_summary(old, cases), gate_summary(new, cases),
        hard_failures(new), margin=args.margin, claim_gain=args.claim_gain)
    print(f"{decision}: {len(cases)} cases "
          f"(one case is {100 / len(cases):.1f} points)")
    if not all("cost_per_task" in run["meta"] for run in (old, new)):
        print("  note: cost not checked, no cost_per_task in the runs")
    for reason in reasons:
        print(f"  - {reason}")
    return 0 if decision == "SHIP" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
