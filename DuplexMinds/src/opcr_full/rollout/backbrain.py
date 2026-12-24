"""Execution context for a reference-blind backend, never a GT call gate."""

from copy import deepcopy
import json

from opcr_full.data.schema import model_view


MODE = "reference_blind_v3"


def execution_context(task, visible_history=None):
    return {
        "user_question": task["user_question"],
        "visible_history": deepcopy(visible_history) if visible_history is not None else model_view(task)["messages"],
        # Future author fixtures are targets, not knowledge available to the
        # executor. Previously they leaked order/status/price facts to Qwen.
        # Already-observed tool results remain available in visible_history.
        "scenario_observations": [],
        "observation_scope": "visible_history_only_no_external_tools",
    }


def solver_request(task, delegated_task, visible_history=None):
    if not isinstance(delegated_task, str) or not delegated_task.strip():
        raise ValueError("Delegated task must be nonempty")
    return {"task": delegated_task, "context": execution_context(task, visible_history)}
