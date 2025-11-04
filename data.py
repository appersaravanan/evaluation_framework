"""
Data module for the IRA beneficiary evaluation project.

This module defines functions to load a synthetic benchmark dataset
(gold set) and corresponding synthetic agent run traces for an IRA
beneficiary update workflow.  Each task in the benchmark specifies
the user query, the expected sequence of tool calls, and the expected
final output.  The synthetic run data includes the actual tool call
sequence, final output, token usage and timing information.  These
functions return pandas DataFrames which can be consumed by the
evaluation module.

In practice you should replace the synthetic data here with real
benchmark data and traces exported from your agent instrumentation.
"""

from __future__ import annotations

import pandas as pd
from datetime import datetime


def get_goldset() -> pd.DataFrame:
    """Return the synthetic benchmark dataset (gold set) as a DataFrame.

    Each row describes a distinct evaluation task for updating IRA
    beneficiaries.  The expected tool call sequence reflects the
    recommended steps for modifying beneficiary designations: listing
    beneficiaries, updating them, validating allocation percentages,
    and sending an e‑sign package for the account owner to approve.
    The final output represents the expected agent response to the
    user.  See Strata Trust’s guidance on beneficiary changes for
    context【955360410034272†L99-L121】.
    """
    return pd.DataFrame(
        [
            {
                "task_id": "t1",
                "user_query": "List my IRA beneficiaries.",
                "expected_tool_calls": ["list_beneficiaries"],
                "expected_output": "Your current beneficiaries are: Alice: 50%, Bob: 50%.",
            },
            {
                "task_id": "t2",
                "user_query": "Add a beneficiary, John Doe with 40% allocation.",
                "expected_tool_calls": [
                    "update_beneficiaries",
                    "validate_allocation",
                    "send_esign_package",
                ],
                "expected_output": "Beneficiaries updated successfully. I've sent an e‑sign package for the update.",
            },
            {
                "task_id": "t3",
                "user_query": "Change Bob's allocation to 30% and John to 70%.",
                "expected_tool_calls": [
                    "update_beneficiaries",
                    "validate_allocation",
                    "send_esign_package",
                ],
                "expected_output": "Beneficiaries updated successfully. I've sent an e‑sign package for the update.",
            },
            {
                "task_id": "t4",
                "user_query": "Add Sam at 40% but keep the others at 60% total.",
                "expected_tool_calls": ["update_beneficiaries", "validate_allocation"],
                "expected_output": "Allocation percentages exceed 100%. Please revise the percentages.",
            },
        ]
    )


def get_runs() -> pd.DataFrame:
    """Return synthetic run traces as a DataFrame.

    Each row represents one agent execution corresponding to a task in
    the gold set.  The fields include the run identifier, the task
    identifier, the actual sequence of tool calls made by the agent,
    the final output produced by the agent, token usage metrics and
    timestamps to compute latency.  In a real evaluation pipeline
    these would be derived from the agent's trace exports.
    """
    return pd.DataFrame(
        [
            {
                "run_id": "r1",
                "task_id": "t1",
                "tool_calls": ["list_beneficiaries"],
                "final_output": "Your current beneficiaries are: Alice: 50%, Bob: 50%.",
                "tokens_prompt": 30,
                "tokens_completion": 10,
                "start_ts": datetime(2025, 11, 4, 12, 5, 0),
                "end_ts": datetime(2025, 11, 4, 12, 5, 3),
            },
            {
                "run_id": "r2",
                "task_id": "t2",
                "tool_calls": ["update_beneficiaries", "validate_allocation", "send_esign_package"],
                "final_output": "Beneficiaries updated successfully. I've sent an e‑sign package for the update.",
                "tokens_prompt": 45,
                "tokens_completion": 15,
                "start_ts": datetime(2025, 11, 4, 12, 5, 5),
                "end_ts": datetime(2025, 11, 4, 12, 5, 9),
            },
            {
                "run_id": "r3",
                "task_id": "t3",
                "tool_calls": ["update_beneficiaries", "validate_allocation", "send_esign_package"],
                "final_output": "Beneficiaries updated successfully. I've sent an e‑sign package for the update.",
                "tokens_prompt": 50,
                "tokens_completion": 16,
                "start_ts": datetime(2025, 11, 4, 12, 5, 10),
                "end_ts": datetime(2025, 11, 4, 12, 5, 14),
            },
            {
                "run_id": "r4",
                "task_id": "t4",
                "tool_calls": ["update_beneficiaries", "validate_allocation"],
                "final_output": "Allocation percentages exceed 100%. Please revise the percentages.",
                "tokens_prompt": 40,
                "tokens_completion": 12,
                "start_ts": datetime(2025, 11, 4, 12, 5, 15),
                "end_ts": datetime(2025, 11, 4, 12, 5, 19),
            },
        ]
    )