"""Timing for complete queries and independently measured cost components."""

from math import ceil
from statistics import median, quantiles
from time import perf_counter_ns


def measure(n, category, operations, repeats, warmups):
    """Run the same operations in each round and rotate their order."""
    for _ in range(warmups):
        for _, _, run in operations:
            run()

    rows = []
    for repeat in range(repeats):
        start = repeat % len(operations)
        for method, calls, run in operations[start:] + operations[:start]:
            begin = perf_counter_ns()
            run()
            elapsed = perf_counter_ns() - begin
            rows.append({
                "N": n, "category": category, "method": method, "repeat": repeat + 1,
                "calls": calls, "elapsed_ns": elapsed,
            })
    return rows


def run_batch(query, parameters):
    for mu in parameters:
        query(mu)


def timing_summary(rows):
    grouped = {}
    for row in rows:
        key = row["N"], row["category"], row["method"], row["calls"]
        grouped.setdefault(key, []).append(row["elapsed_ns"])

    summary = []
    for (n, category, method, calls), elapsed in grouped.items():
        q1, _, q3 = quantiles(elapsed, n=4, method="inclusive")
        summary.append({
            "N": n, "category": category, "method": method, "calls_per_batch": calls,
            "repeats": len(elapsed), "median_ns": median(elapsed), "q1_ns": q1, "q3_ns": q3,
        })
    return summary


def savings_summary(rows):
    measured = {
        (row["N"], row["method"], row["repeat"]): row for row in rows
    }
    summaries = []
    for n in sorted({row["N"] for row in rows}):
        for comparison, offline_steps in (
            ("analytic", ("anchors",)), ("fom", ("pod_and_residual", "anchors")),
        ):
            candidate = [row for row in rows if row["N"] == n and row["method"] == "reused_modes"]
            savings = []
            ratios = []
            for row in candidate:
                base = measured[n, comparison, row["repeat"]]["elapsed_ns"]
                savings.append((base - row["elapsed_ns"]) / row["calls"])
                ratios.append(row["elapsed_ns"] / base)
            mid = median(savings)
            q1, _, q3 = quantiles(savings, n=4, method="inclusive")
            setup = median(
                sum(measured[n, stage, row["repeat"]]["elapsed_ns"] for stage in offline_steps)
                for row in candidate
            )
            summaries.append({
                "N": n, "comparison": comparison, "median_savings_ns_per_query": mid,
                "q1_savings_ns_per_query": q1, "q3_savings_ns_per_query": q3,
                "median_batch_time_reduction_fraction": 1 - median(ratios),
                "median_incremental_setup_ns": setup,
                "break_even_queries": ceil(setup / mid) if mid > 0 else "",
            })
    return summaries
