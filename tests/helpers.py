import json

KEYS = ["persons", "organizations", "locations", "misc"]


def gold(**kwargs):
    return {k: list(kwargs.get(k, [])) for k in KEYS}


def out(**kwargs):
    return json.dumps(gold(**kwargs))
