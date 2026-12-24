"""Audit-only call accounting from immutable generated event evidence."""
from opcr_full.rewards.world import needs_probe


def observed_call_cost(task, record):
    """Count starts that never parsed plus each call in a parsed bundle.

    This changes scoring metadata only; it must never regenerate or alter the
    saved actions, policy likelihoods, backend messages, or tensor masks.
    """
    if not needs_probe(task):
        return record["N"]
    generated = record["messages"][len(task["model_input"]["messages"]):]
    starts = len(record["interaction_trace"]["function_start_frames"])
    bundles = [m["tool_calls"] for m in generated if m.get("tool_calls")]
    events = len(record["tool_events"])
    if len(bundles) > starts or sum(map(len, bundles)) != events:
        raise ValueError("Frozen call accounting lacks consistent start/bundle/execution evidence")
    return starts - len(bundles) + events
