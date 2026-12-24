"""Schema-aware normalization for spoken tool arguments and structured GT."""

from decimal import Decimal, InvalidOperation
import math
import unicodedata

QUOTES = str.maketrans("", "", "\"'‘’“”「」『』")


def text_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).translate(QUOTES).casefold().split())


def numeric(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        value = Decimal(text_key(value) if isinstance(value, str) else str(value))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def prepare_value(value, schema):
    """Use schema field names/types; never turn string IDs into numbers."""
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        declared = set(properties) | set(schema.get("required", []))
        names = {}
        for key in declared:
            names.setdefault(text_key(key), []).append(key)
        result, seen = {}, set()
        for key, item in value.items():
            aliases = names.get(text_key(key), [])
            canonical = key if key in declared or len(aliases) != 1 else aliases[0]
            identity = canonical if canonical in declared else text_key(canonical)
            if identity in seen:
                raise ValueError("Duplicate normalized parameter name")
            seen.add(identity)
            child = properties.get(canonical, schema.get("additionalProperties", {}))
            result[canonical] = prepare_value(item, child if isinstance(child, dict) else {})
        return result
    if isinstance(value, list):
        child = schema.get("items", {})
        return [prepare_value(v, child if isinstance(child, dict) else {}) for v in value]
    kinds = schema.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if isinstance(value, str) and set(kinds) & {"number", "integer"} and "string" not in kinds:
        number = numeric(value)
        if number is not None:
            if number == number.to_integral_value():
                return int(number)
            floating = float(number)
            if math.isfinite(floating) and Decimal(str(floating)) == number:
                return floating
    if isinstance(value, str):
        alternatives = schema.get("enum", [schema["const"]] if "const" in schema else [])
        matches = [v for v in alternatives if isinstance(v, str) and text_key(v) == text_key(value)]
        if len(matches) == 1:
            return matches[0]
    return value


def equal_values(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        a, b = numeric(left), numeric(right)
        return a is not None and b is not None and a == b
    if isinstance(left, str) and isinstance(right, str):
        return text_key(left) == text_key(right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if left.keys() == right.keys():
            return all(equal_values(left[k], right[k]) for k in left)
        a = {text_key(k): v for k, v in left.items()}
        b = {text_key(k): v for k, v in right.items()}
        return (
            len(a) == len(left)
            and len(b) == len(right)
            and a.keys() == b.keys()
            and all(equal_values(a[k], b[k]) for k in a)
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(equal_values(a, b) for a, b in zip(left, right))
    return left == right
