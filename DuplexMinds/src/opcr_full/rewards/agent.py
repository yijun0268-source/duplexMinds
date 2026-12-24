"""Separate tool-name/argument signals with order-independent call matching.

Ordinary tools use normalized GT matching. Semantic comparison is an explicit
option for backbrain delegation only. This module does not execute tools.
"""

import json
import math
from typing import Mapping
import jsonschema
from .matching import text_key, prepare_value, equal_values
from opcr_full.data.json_tools import loads

SEMANTIC_FIELDS = frozenset(
    {
        "task",
        "query",
        "search_query",
        "message",
        "text",
        "content",
        "description",
        "prompt",
        "request",
        "question",
        "instructions",
    }
)


def equal_json(left, right):
    return equal_values(left, right)


def unpack(call):
    f = call.get("function", call)
    args = f.get("arguments", {})
    if isinstance(args, str):
        try:
            args = loads(args)
        except (ValueError, TypeError):
            return f.get("name"), None
    name = f.get("name")
    return text_key(name) if isinstance(name, str) else name, (
        args if isinstance(args, dict) else None
    )


def score_calls(
    reference_calls,
    candidate_calls,
    tools,
    *,
    semantic_verdicts=None,
    allow_semantic=False,
    format_valid=True,
    false_completion=False,
):
    if not reference_calls:
        raise ValueError("Reply/clarification turns require answer judging, not tool-call matching")
    definitions = {text_key(t.get("function", t)["name"]): t.get("function", t) for t in tools}
    if len(definitions) != len(tools):
        raise ValueError("Duplicate tool definitions")
    reference, candidate = [
        list(map(unpack, calls)) for calls in [reference_calls, candidate_calls]
    ]
    for name, args in reference:
        if name not in definitions or args is None:
            raise ValueError("Reference calls a missing tool or has malformed arguments")
        jsonschema.Draft7Validator.check_schema(definitions[name]["parameters"])
        if list(jsonschema.Draft7Validator(definitions[name]["parameters"]).iter_errors(args)):
            raise ValueError("Reference arguments violate the tool schema")
    reference = [
        (name, prepare_value(args, definitions[name]["parameters"])) for name, args in reference
    ]
    normalized = []
    for name, args in candidate:
        try:
            value = (
                prepare_value(args, definitions[name]["parameters"])
                if name in definitions and args is not None
                else args
            )
        except ValueError:
            value = None
        normalized.append((name, value))
    candidate = normalized
    semantic_verdicts = semantic_verdicts or {}
    requests = {}
    pairs = {}
    for i, (name, actual) in enumerate(candidate):
        for j, (expected_name, expected) in enumerate(reference):
            if name != expected_name or name not in definitions:
                continue
            schema = definitions[name]["parameters"]
            fields = sorted(set(expected) | set(actual or {}) | set(schema.get("required", [])))
            lo = hi = 0.0
            field_reports = []
            for field in fields:
                value = 0.0
                upper = 0.0
                pending = False
                prop = schema.get("properties", {}).get(field, {})
                key = f"candidate_{i}/reference_{j}/{field}"
                actual_present = actual is not None and field in actual
                reference_present = field in expected
                optional_default = "default" in prop and field not in schema.get("required", [])
                implicit_actual = optional_default and actual is not None and not actual_present
                implicit_reference = optional_default and not reference_present
                actual_value = actual[field] if actual_present else prepare_value(prop["default"], prop) if implicit_actual else None
                reference_value = expected[field] if reference_present else prepare_value(prop["default"], prop) if implicit_reference else None
                present = (actual_present or implicit_actual) and (reference_present or implicit_reference)
                typed = present and (
                    equal_json(actual_value, reference_value)
                    or not list(jsonschema.Draft7Validator(prop).iter_errors(actual_value))
                )
                if typed and equal_json(actual_value, reference_value):
                    value = upper = 1.0
                elif (
                    allow_semantic
                    and typed
                    and isinstance(actual_value, str)
                    and isinstance(reference_value, str)
                    and field.lower() in SEMANTIC_FIELDS
                    and "enum" not in prop
                    and "const" not in prop
                ):
                    if key in semantic_verdicts:
                        verdict = semantic_verdicts[key]
                        if type(verdict) is not bool:
                            raise ValueError(
                                "Semantic verdict must be explicit boolean; unresolved is not false"
                            )
                        value = upper = float(verdict)
                    else:
                        pending = True
                        upper = 1.0
                        requests[key] = {
                            "tool_name": name,
                            "field": field,
                            "reference_value": reference_value,
                            "candidate_value": actual_value,
                            "require_visible_user_constraints": True,
                        }
                lo += value
                hi += upper
                field_reports.append(
                    {
                        "field": field,
                        "lower": value,
                        "upper": upper,
                        "semantic_pending": pending,
                        "implicit_default": bool(implicit_actual or implicit_reference),
                        "status": (
                            "match"
                            if value == 1
                            else "missing"
                            if actual is None or field not in actual
                            else (
                                "extra"
                                if field not in expected
                                else (
                                    "type_or_constraint_error"
                                    if not typed
                                    else (
                                        "match"
                                        if value == 1
                                        else "needs_review" if pending else "mismatch"
                                    )
                                )
                            )
                        ),
                    }
                )
            # Equivalent spellings inherit the already-validated GT form for
            # schema checks; this never changes the model's recorded action.
            validation_value = (
                {
                    k: expected[k] if k in expected and equal_json(v, expected[k]) else v
                    for k, v in actual.items()
                }
                if actual is not None
                else None
            )
            schema_valid = validation_value is not None and not list(
                jsonschema.Draft7Validator(schema).iter_errors(validation_value)
            )
            if not fields:
                lo = hi = float(schema_valid)
            else:
                lo /= len(fields)
                hi /= len(fields)
            pairs[i, j] = {
                "lower": lo,
                "upper": hi,
                "schema_valid": schema_valid,
                "fields": field_reports,
            }

    def assignment(bound):
        return maximum_assignment(pairs, len(candidate), len(reference), bound)

    low, high = assignment("lower"), assignment("upper")
    denominator = max(len(reference), len(candidate), 1)
    name_reward = low[0] / denominator
    lower, upper = low[1] / denominator, high[1] / denominator
    resolved = math.isclose(lower, upper, abs_tol=1e-12)
    args_reward = lower if resolved else None
    hard_gate = bool(format_valid and not false_completion)
    strict = bool(
        hard_gate
        and name_reward == 1
        and resolved
        and args_reward == 1
        and all(pairs[i, j]["schema_valid"] for i, j in low[2])
    )
    main = 0.0 if not hard_gate else 0.5 * name_reward + 0.5 * args_reward if resolved else None
    return {
        "tool_name_reward": name_reward,
        "argument_reward": args_reward,
        "argument_reward_lower": lower,
        "argument_reward_upper": upper,
        "main_reward": main,
        "strict_call_success": strict if resolved or not hard_gate else None,
        "format_and_completion_gate": hard_gate,
        "matched_pairs": [
            {"candidate_index": i, "reference_index": j, **pairs[i, j]} for i, j in low[2]
        ],
        "reference_call_count": len(reference),
        "candidate_call_count": len(candidate),
        "unmatched_candidate_indices": sorted(set(range(len(candidate))) - {i for i, _ in low[2]}),
        "unmatched_reference_indices": sorted(set(range(len(reference))) - {j for _, j in low[2]}),
        "semantic_requests": requests if not resolved else {},
        "needs_semantic_judge": not resolved and hard_gate,
        "scope": "reference tool-call matching, not proof of external execution or reference factual correctness",
    }


def maximum_assignment(pairs, candidates, references, bound):
    """Rectangular Hungarian matching; names first, then argument agreement.

    Missing edges have zero weight. A matching tool name outweighs the sum of
    every possible argument contribution. No generated-call count is a failure
    by itself, and memory/time do not grow exponentially with the bundle size.
    """
    if not candidates or not references:
        return 0, 0.0, ()
    transposed = candidates > references
    n, m = min(candidates, references), max(candidates, references)
    priority = n + 1

    def indices(i, j):
        return (j - 1, i - 1) if transposed else (i - 1, j - 1)

    def cost(i, j):
        pair = pairs.get(indices(i, j))
        return -(priority + pair[bound]) if pair is not None else 0.0

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    owner = [0] * (m + 1)
    previous = [0] * (m + 1)
    for row in range(1, n + 1):
        owner[0] = row
        j0 = 0
        distance = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = owner[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                value = cost(i0, j) - u[i0] - v[j]
                if value < distance[j]:
                    distance[j] = value
                    previous[j] = j0
                if distance[j] < delta:
                    delta = distance[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    distance[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = previous[j0]
            owner[j0] = owner[j1]
            j0 = j1
    matched = tuple(
        sorted(
            indices(owner[j], j)
            for j in range(1, m + 1)
            if owner[j] and indices(owner[j], j) in pairs
        )
    )
    return len(matched), sum(pairs[p][bound] for p in matched), matched
