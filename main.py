"""
Entry point for the IRA beneficiary evaluation project.

This script loads the synthetic benchmark dataset and synthetic run
traces from the ``data`` module, evaluates each run against its
corresponding task using the functions in the ``evaluation`` module,
prints per‑task results including metrics for tool call correctness
and answer correctness, and displays aggregate statistics such as
overall pass rate, average latency and average token usage.

To run this script as a standalone program, execute it with
``python -m ira_eval_project.main`` from the project root.  You can
also import and call the ``main`` function directly.
"""

from __future__ import annotations

import pandas as pd

from .data import get_goldset, get_runs
from .evaluation import evaluate_run


def main() -> None:
    """Run the evaluation and print results."""
    goldset = get_goldset()
    runs = get_runs()
    results: list[dict[str, any]] = []

    for _, task in goldset.iterrows():
        # Find the run matching this task_id
        matching = runs[runs["task_id"] == task["task_id"]]
        if matching.empty:
            continue
        run = matching.iloc[0]
        metrics = evaluate_run(task, run)
        # Build result record with both metadata and metrics
        record: dict[str, any] = {
            "task_id": task["task_id"],
            "run_id": run["run_id"],
            "user_query": task["user_query"],
            "expected_tool_calls": task["expected_tool_calls"],
            "actual_tool_calls": run["tool_calls"],
            "expected_output": task["expected_output"],
            "final_output": run["final_output"],
            **metrics,
        }
        results.append(record)

    df_eval = pd.DataFrame(results)
    print("\nEvaluation Results per Task:\n")
    if not df_eval.empty:
        # Select columns for a compact overview
        overview_cols = [
            "task_id",
            "run_id",
            "tool_calls_match",
            "exact_match",
            "semantic_score",
            "success",
            "latency_ms",
            "total_tokens",
        ]
        print(df_eval[overview_cols].to_string(index=False))
        print("\nDetailed comparisons:\n")
        for _, row in df_eval.iterrows():
            print(f"Task {row['task_id']}: expected tool calls {row['expected_tool_calls']} vs actual {row['actual_tool_calls']}")
            print(f"           expected output: {row['expected_output']}")
            print(f"           final output:    {row['final_output']}")
            print()
        # Aggregate statistics
        pass_rate = df_eval["success"].mean()
        avg_latency = df_eval["latency_ms"].mean()
        avg_tokens = df_eval["total_tokens"].mean()
        print("Summary:\n")
        print(f"Pass rate: {pass_rate:.2%}")
        print(f"Average latency (ms): {avg_latency:.2f}")
        print(f"Average total tokens: {avg_tokens:.2f}")
    else:
        print("No runs were evaluated.")


if __name__ == "__main__":
    main()