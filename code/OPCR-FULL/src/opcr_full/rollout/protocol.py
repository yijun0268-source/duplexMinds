"""Parse native parallel tool bundles without an arbitrary call-count cap."""

import json
from opcr_full.data.json_tools import loads


def parse_calls(raw):
    value = raw.strip()
    if value.startswith("<TOOLCALL>"):
        if not value.endswith("</TOOLCALL>"):
            raise ValueError("Unclosed tool markup")
        value = value[len("<TOOLCALL>") : -len("</TOOLCALL>")]
    calls = loads(value)
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list) or not calls:
        raise ValueError("Expected a nonempty tool-call object or array")
    parsed = []
    for entry in calls:
        if not isinstance(entry, dict):
            raise ValueError("Tool call must be an object")
        item = entry.get("function", entry)
        if not isinstance(item, dict):
            raise ValueError("Tool function must be an object")
        name, args = item.get("name"), item.get("arguments")
        if isinstance(args, str):
            args = loads(args)
        if not isinstance(name, str) or not isinstance(args, dict):
            raise ValueError("Invalid tool invocation")
        parsed.append({"name": name, "arguments": args})
    return parsed
