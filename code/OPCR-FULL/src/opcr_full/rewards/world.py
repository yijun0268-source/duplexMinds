"""The user-approved world/delegation reward, without hidden extra penalties."""

import math


def needs_probe(task):
    """Select by task metadata, never by the route chosen by a sampled answer."""
    messages = task.get("model_input", {}).get("messages", [])
    if messages and messages[-1]["role"] == "tool":
        return False
    if task["task_type"] == "agent_native_call":
        return False
    return (task["task_family"] in {"world_knowledge", "agent_backbrain"}
            or task["task_type"] == "agent_backbrain_call"
            or task.get("single_turn_knowledge", False))


def world_reward(success, p_hat, calls, alpha=0.5, lambda_cost=0.1):
    if type(success) is not int or success not in (0, 1):
        raise ValueError("Success must be an integer binary verdict")
    if not math.isfinite(p_hat) or not 0 <= p_hat <= 1:
        raise ValueError("Capability must be a probability")
    if type(calls) is not int or calls < 0:
        raise ValueError("Call count must be a nonnegative integer")
    if any(not math.isfinite(v) or v < 0 for v in (alpha, lambda_cost)):
        raise ValueError("Invalid reward coefficient")
    delegated = int(calls > 0)
    parts = {
        "S": success,
        "p_hat": p_hat,
        "N": calls,
        "d": delegated,
        "R_task": float(success),
        "R_capability": alpha * delegated * (success - p_hat),
        "R_cost": -lambda_cost * calls,
    }
    parts["R_main"] = parts["R_task"] + parts["R_capability"] + parts["R_cost"]
    return parts


def handoff_reward(success, p_hat, calls, alpha=0.5, lambda_cost=0.1, *, useful_handoff):
    """Final correctness plus one verified handoff bonus, minus actual call cost.

    H is evidence that a valid delegation returned information sufficient for
    this task. Merely spelling a tool name or receiving any response is not H.
    Successful useful delegation retains the original OPCR reward table.
    """
    parts = world_reward(success, p_hat, calls, alpha, lambda_cost)
    if type(useful_handoff) is not int or useful_handoff not in (0, 1):
        raise ValueError("Useful handoff must be an integer binary verdict")
    if useful_handoff and not calls:
        raise ValueError("A handoff requires an actual delegation")
    parts.update(H=useful_handoff, R_capability=alpha * (1 - p_hat) * useful_handoff)
    parts["R_main"] = parts["R_task"] + parts["R_capability"] + parts["R_cost"]
    return parts
