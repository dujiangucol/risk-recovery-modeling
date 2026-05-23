#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Create a text summary of model and optimization results.")
    parser.add_argument("--allocation", default="outputs/optimized_call_allocation.csv")
    parser.add_argument("--output", default="outputs/summary_report.md")
    return parser.parse_args()


def main():
    args = parse_args()
    allocation = pd.read_csv(args.allocation)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    total_current = allocation["exp_recovery_current_calls"].sum()
    total_optimized = allocation["exp_recovery_optimized"].sum()
    actual = allocation["actual_recovery_14d"].sum()
    lift = total_optimized - total_current
    lift_pct = lift / total_current if total_current else 0

    distribution = allocation["calls_allocated"].value_counts().sort_index()
    distribution_lines = ["| calls | accounts |", "|---:|---:|"]
    distribution_lines.extend([f"| {calls} | {count:,} |" for calls, count in distribution.items()])

    lines = [
        "# Risk Recovery Modeling Summary",
        "",
        f"- Accounts scored: {len(allocation):,}",
        f"- Allocated calls: {int(allocation['calls_allocated'].sum()):,}",
        f"- Expected recovery at actual calls: {total_current:,.0f}",
        f"- Expected recovery after optimization: {total_optimized:,.0f}",
        f"- Expected lift: {lift:,.0f} ({lift_pct:.1%})",
        f"- Actual observed 14-day recovery: {actual:,.0f}",
        "",
        "## Allocation Distribution",
        "",
        *distribution_lines,
    ]
    output.write_text("\n".join(lines) + "\n")
    print(f"Wrote: {output}")


if __name__ == "__main__":
    main()
