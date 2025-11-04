"""
Evaluation module for the IRA beneficiary evaluation project.

This module contains helper functions for normalizing and comparing
strings, computing semantic similarity, and evaluating a single agent
run against a benchmark task.  The evaluation checks whether the
actual sequence of tool calls matches the expected sequence, whether
the final agent response matches the expected output either exactly or
semantically, and calculates ancillary metrics such as latency and
token usage.

These functions are pure and agnostic of the data source; they accept
Python dictionaries or pandas Series and return plain Python
structures for easy downstream processing.
"""

from __future__ import annotations

from difflib import SequenceMatcher


def normalized(text: str) -> str:
    """Normalize a string for comparison by trimming whitespace and lowercasing.

    Parameters
    ----------
    text : str
        The string to normalize.

    Returns
    -------
    str
        The normalized string with extra whitespace removed and
        characters converted to lowercase.
    """
    return " ".join(str(text).strip().lower().split())


def exact_match(expected: str, answer: str) -> bool:
    """Return True if ``answer`` matches ``expected`` exactly when normalized.

    Parameters
    ----------
    expected : str
        The expected reference string.
    answer : str
        The agent's output string.

    Returns
    -------
    bool
        True if the normalized strings are identical; otherwise False.
    """
    return normalized(expected) == normalized(answer)


def semantic_similarity(expected: str, answer: str) -> float:
    """Compute a simple semantic similarity score between two strings.

    This implementation uses Python's ``difflib.SequenceMatcher`` to
    approximate semantic similarity by measuring character overlap.  It
    returns a float in the range [0, 1], where 1 indicates identical
    strings.  In a production system you might replace this with
    embeddings and cosine similarity or an LLM‑based judge.

    Parameters
    ----------
    expected : str
        The expected reference string.
    answer : str
        The agent's output string.

    Returns
    -------
    float
        A similarity score between 0 and 1.
    """
    return SequenceMatcher(None, normalized(expected), normalized(answer)).ratio()


def evaluate_run(task: dict[str, any], run: dict[str, any]) -> dict[str, any]:
    """Evaluate a single agent run against a benchmark task.

    The evaluation checks that the sequence of tool calls performed by
    the agent matches the expected sequence exactly, and that the
    agent's final response matches the expected output either exactly
    or with high semantic similarity (threshold 0.8).  It computes
    additional metrics such as latency and total token usage.

    Parameters
    ----------
    task : dict
        A mapping containing ``expected_tool_calls`` and
        ``expected_output`` as well as any other metadata.
    run : dict
        A mapping containing ``tool_calls``, ``final_output``,
        ``tokens_prompt``, ``tokens_completion``, ``start_ts`` and
        ``end_ts`` as well as any other metadata.

    Returns
    -------
    dict
        A dictionary with keys:

        - ``tool_calls_match``: bool – True if the tool call sequences match.
        - ``exact_match``: bool – True if the final output exactly matches.
        - ``semantic_score``: float – Similarity score between expected and actual output.
        - ``success``: bool – True if both tool calls and output are correct.
        - ``latency_ms``: float – End‑to‑end latency in milliseconds.
        - ``total_tokens``: int – Sum of prompt and completion tokens.
    """
    # Check tool call sequence (order and content must match)
    tool_calls_match = run.get("tool_calls", []) == task.get("expected_tool_calls", [])
    # Check final output string
    is_exact = exact_match(task["expected_output"], run["final_output"])
    sim_score = semantic_similarity(task["expected_output"], run["final_output"])
    output_ok = is_exact or sim_score >= 0.8
    # Compute latency and token usage
    latency_ms = (run["end_ts"] - run["start_ts"]).total_seconds() * 1000
    total_tokens = run["tokens_prompt"] + run["tokens_completion"]
    # Return metrics
    return {
        "tool_calls_match": tool_calls_match,
        "exact_match": is_exact,
        "semantic_score": sim_score,
        "success": tool_calls_match and output_ok,
        "latency_ms": latency_ms,
        "total_tokens": total_tokens,
    }