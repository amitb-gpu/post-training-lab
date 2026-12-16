"""The one prompt used by every model (SPEC section 2)."""
import json

from ptlab.schema import KEYS

SYSTEM_PROMPT = (
    "You extract named entities from text. Reply with only a JSON object with exactly these four keys: "
    '"persons", "organizations", "locations", "misc". Each value is a list of strings copied exactly from the '
    'text. "misc" covers other named entities: works of art, buildings and facilities, events, products, and '
    "other named things such as languages, awards, laws, diseases and currencies. Use an empty list when there "
    "are none."
)


def build_messages(text):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def target_json(gold):
    return json.dumps({k: gold[k] for k in KEYS}, ensure_ascii=False)
