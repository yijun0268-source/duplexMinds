"""Load eligible training turns without exposing hidden references to the policy."""

from copy import deepcopy
import json

from opcr_full.data.schema import model_view
from opcr_full.paths import path, sha


def adapt(task, *, expected_split="train"):
    if task.get("schema_version") != "grpo_turn_v1":
        raise ValueError("Only native turn-level data is supported")
    if task.get("metadata", {}).get("split") != expected_split:
        raise ValueError("Task split does not match the explicit loader purpose")
    if not task["eligibility"]["ready_for_turn_level_sampling"]:
        raise ValueError("Ineligible training turn")
    view = model_view(task)
    if task["task_type"] == "agent_backbrain_call" and not any(
        c.get("function", c).get("name") == "delegate_to_backbrain"
        for c in task["reference"].get("tool_calls", [])
    ):
        raise ValueError("Backbrain decision metadata does not match its reference")
    user = next(m for m in reversed(view["messages"]) if m["role"] == "user")
    task.update(
        initial_messages=[deepcopy(user)],
        user_simulator={"replies": []},
        environment_spec={"adapter": "native_turn"},
        verifier_spec={},
        tools=view["tools"],
        interaction_spec={"scope": "original_task_current_turn"},
    )
    return task


def load_tasks(filename, expected_sha256=None):
    source = path(filename)
    if "sealed_test" in source.parts or "repair_acceptance_dev" in source.parts:
        raise ValueError("Evaluation data cannot be used for training")
    if expected_sha256 and sha(source) != expected_sha256:
        raise ValueError("Training data hash changed")
    with source.open() as stream:
        rows = [adapt(json.loads(line)) for line in stream if line.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training task IDs")
    return rows
