"""Replay visible history through audio, text and function channels, with no loss."""

import json
import math
from opcr_full.data.schema import model_view
from opcr_full.errors import InfrastructureError


def render(task, allowed):
    from opcr_full.models.prompts import prompt_template

    template = prompt_template()
    from prompt_v2 import SYSTEM_MESSAGE, FORBIDDEN_SUFFIX

    tools = [
        t
        for t in model_view(task)["tools"]
        if allowed or t["function"]["name"] != "delegate_to_backbrain"
    ]
    constraints = "\nThe backbrain is a text reasoning assistant, with no external APIs. It cannot execute purchases, transfers, messages, or private lookups. Never describe its generated text as proof that an external action completed."
    if task["task_family"] == "world_knowledge" or task.get("single_turn_knowledge", False):
        constraints += " For this question, answer directly or make at most one delegate_to_backbrain call, wait for its result, then answer. Do not request multiple tools or delegate again."
    return template.render(
        system_message=SYSTEM_MESSAGE + constraints,
        tools=tools,
        forbidden_suffix="" if allowed else FORBIDDEN_SUFFIX,
    )


def tool_text(content):
    """Official VoiceChat response envelope: an ASCII JSON array on function channel."""
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            content = {"text": content}
    payloads = content if isinstance(content, list) else [content]
    return "<TOOL_RESPONSE>" + json.dumps(payloads, ensure_ascii=True, separators=(",", ":")) + "</TOOL_RESPONSE>"


def prepare(task, front, waveform, horizon_frames):
    import torch

    view = model_view(task)
    messages = view["messages"]
    if not messages or messages[0]["role"] != "user":
        raise InfrastructureError("History must start with the real first user")
    pad = front.text_pad_id
    sotc, eotc, eotr = front._get_function_call_special_tokens()
    text, function, audio, events = [], [], [], []

    def insert(n, y=None, f=None, signal=None):
        text.extend(y if y is not None else [pad] * n)
        function.extend(f if f is not None else [pad] * n)
        sound = torch.zeros(n * 1280)
        if signal is not None:
            sound[: len(signal)] = signal
        audio.append(sound)

    for m in messages[:-1]:
        if m["role"] == "user":
            signal = waveform(m)
            n = math.ceil(len(signal) / 1280)
            events.append(
                {
                    "path": m["audio"]["path"],
                    "start_frame": len(text),
                    "end_frame": len(text) + n,
                    "history": True,
                }
            )
            insert(n, signal=signal)
        elif m["role"] == "assistant":
            if m.get("content"):
                ids = (
                    [front.text_bos_id]
                    + front.tokenizer.text_to_ids(m["content"])
                    + [front.text_eos_id]
                )
                insert(len(ids), y=ids)
            if m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    f = c.get("function", c)
                    args = f["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    calls.append({"name": f["name"], "arguments": args})
                ids = (
                    [sotc]
                    + front.tokenizer.text_to_ids(
                        "<TOOLCALL>"
                        + json.dumps(calls, ensure_ascii=False, separators=(",", ":"))
                        + "</TOOLCALL>"
                    )
                    + [eotc]
                )
                insert(len(ids), f=ids)
        elif m["role"] == "tool":
            ids = front.tokenizer.text_to_ids(tool_text(m["content"])) + [eotr]
            insert(len(ids), f=ids)
        else:
            raise InfrastructureError("Unsupported visible history role")
    prefix_frames = len(text)
    last = messages[-1]
    if last["role"] == "user":
        signal = waveform(last)
        current_tool = None
        current_frames = math.ceil(len(signal) / 1280)
    elif last["role"] == "tool":
        signal = None
        current_tool = tool_text(last["content"])
        current_frames = len(front.tokenizer.text_to_ids(current_tool))
    else:
        raise InfrastructureError(
            "The next assistant must be triggered by user audio or a tool result"
        )
    horizon_frames = max(horizon_frames, prefix_frames + current_frames + 512)
    if horizon_frames > 3000:
        raise InfrastructureError(
            "Full visible input plus output reserve exceeds 240 seconds; no truncation applied"
        )
    wave = torch.zeros(1, (horizon_frames + 8) * 1280)
    if prefix_frames >= horizon_frames - 64:
        raise InfrastructureError("Native history exceeds horizon; no truncation applied")
    if audio:
        sound = torch.cat(audio)
        wave[0, : len(sound)] = sound
    if last["role"] == "user":
        end = prefix_frames * 1280 + len(signal)
        if end > (horizon_frames - 32) * 1280:
            raise InfrastructureError(
                "Current audio plus history exceeds horizon; no truncation applied"
            )
        wave[0, prefix_frames * 1280 : end] = signal
        end_frame = math.ceil(end / 1280)
        events.append(
            {
                "path": last["audio"]["path"],
                "start_frame": prefix_frames,
                "end_frame": end_frame,
                "history": False,
            }
        )
    elif last["role"] == "tool":
        end_frame = prefix_frames
    return {
        "wave": wave,
        "text": text,
        "function": function,
        "frames": prefix_frames,
        "audio_end": end_frame,
        "audio_events": events,
        "tool_text": current_tool,
        "messages": messages,
        "horizon_frames": horizon_frames,
        "protocol": "native_channels_sequential_history",
    }
