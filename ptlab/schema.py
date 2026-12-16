"""Parse and validate a model answer (SPEC section 2)."""
import json
import re

KEYS = ("persons", "organizations", "locations", "misc")
_FENCE = re.compile(r"\A```(?:json)?[ \t]*\n(.*?)\n?```\Z", re.DOTALL)


def _no_repeated_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("repeated key")
    return obj


def _reject_constant(name):
    raise ValueError(f"non-JSON constant {name}")


def parse_output(text, allow_fence=True):
    """Return {type: [strings]} if the whole answer matches the schema, else None."""
    text = text.strip()
    if allow_fence:
        fence = _FENCE.match(text)
        if fence:
            text = fence.group(1)
    try:
        obj = json.loads(text, object_pairs_hook=_no_repeated_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or set(obj) != set(KEYS):
        return None
    for key in KEYS:
        items = obj[key]
        if not isinstance(items, list) or not all(isinstance(s, str) and s.strip() for s in items):
            return None
    return {key: obj[key] for key in KEYS}
