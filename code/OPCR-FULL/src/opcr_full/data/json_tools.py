"""Strict JSON for model-generated calls and verdicts."""

import json


def loads(value):
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = item
        return result

    def invalid(constant):
        raise ValueError("Non-finite JSON number: " + constant)

    return json.loads(value, object_pairs_hook=unique, parse_constant=invalid)
