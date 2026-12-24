"""Reference-only repairs and independent audio screening; no policy scores."""

from copy import deepcopy
import json
import re
import unicodedata


def exact_spoken_text(left, right):
    """Only trivial orthographic differences bypass semantic review."""
    def normalize(value):
        value = unicodedata.normalize("NFKC", value).casefold()
        # Preserve separators inside numbers: 0.6 must not become 06 or 6.
        value = re.sub(r"[^\w.:%+\-/]", " ", value)
        return " ".join(value.split()).rstrip(".")

    return normalize(left) == normalize(right)


def completion_target(task, source_session):
    """Read the next source assistant after the current call's observations."""
    index = task["provenance"]["target_source_message_index"]
    messages = source_session["messages"]
    if messages[index]["role"] != "assistant":
        raise ValueError("Source target is not an assistant")
    for i in range(index + 1, len(messages)):
        message = messages[i]
        if message["role"] == "user":
            break
        if message["role"] == "assistant":
            if message.get("tool_calls") or not message.get("content", "").strip():
                return None
            return {"role": "assistant", "content": message["content"], "source_message_index": i}
    return None


def repair_task(task, source_sessions, delegate_definition):
    """Preserve audio, questions and GT calls; add the missing closed-loop target."""
    result = deepcopy(task)
    for tool in result["model_input"]["tools"]:
        if tool["function"]["name"] == "delegate_to_backbrain":
            # Use the same already-trained tool description for both families.
            tool["function"] = deepcopy(delegate_definition)
    if task["task_type"] == "agent_backbrain_call":
        session = source_sessions[task["provenance"]["source_id"]]
        target = completion_target(task, session)
        if target is None:
            return None, "no_standalone_post_tool_completion_target"
        result["reference_completion"] = target
        result["metadata"]["evaluation_scope"] = "current_call_observation_and_reply"
    result["metadata"]["data_revision"] = "audio_audited_completion_v2"
    probed = task["task_family"] == "world_knowledge" or task["task_type"] == "agent_backbrain_call"
    result.setdefault("reward_policy", {}).update(
        kind="world_opcr" if probed else "agent_grpo",
        current_policy_autonomous_probes=probed,
        reward_version="verified_handoff_v2",
    )
    return result, None


def reference_audit_payload(task):
    from opcr_full.data.schema import model_view

    return {
        "visible_history": model_view(task)["messages"],
        "available_tools": model_view(task)["tools"],
        "reference_call": task["reference"],
        "reference_completion": task.get("reference_completion") or {
            "role": "assistant", "content": task["reference"].get("content", "")
        },
        "tool_observations": task.get("reference_tool_observations", []),
        "scope": ("current_call_and_supported_post_tool_reply"
                  if task["task_type"] == "agent_backbrain_call"
                  else "current_tool_call_and_optional_acknowledgement; no completed action is required"),
    }
