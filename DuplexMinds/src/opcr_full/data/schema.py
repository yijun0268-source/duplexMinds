"""Explicit boundaries for the unified per-turn training and judge inputs."""

from copy import deepcopy


def model_view(record):
    if record.get("schema_version") != "grpo_turn_v1":
        raise ValueError("Unknown turn-data version")
    result = deepcopy(record["model_input"])
    cutoff = record["provenance"]["target_source_message_index"]
    for message in result["messages"]:
        if message.get("source_message_index", cutoff) >= cutoff:
            raise ValueError("Current target or future turn leaked into model input")
        message.pop("source_message_index", None)
        if "audio" in message:
            message["audio"].pop("source_path", None)
        if any(k in message for k in ["think", "reference", "reference_answer"]):
            raise ValueError("Hidden reference/teacher reasoning in model context")
    return result


def judge_payload(record, candidate, actual_tool_observations=None):
    # reference_tool_observations are future AUTHOR fixtures, never claimed to
    # be actual candidate execution. Only explicit runtime observations qualify.
    visible = model_view(record)
    return {
        "task_family": record["task_family"],
        "question": record["user_question"],
        "visible_history": visible["messages"],
        "available_tools": visible["tools"],
        "candidate": deepcopy(candidate),
        "reference_current_assistant_turn": deepcopy(record["reference"]),
        "actual_tool_observations": deepcopy(actual_tool_observations or []),
        "evaluation_unit": "only the next assistant message; do not require future user turns",
    }
