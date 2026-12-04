"""API keys: who may call the API. Every call except /health sends its key in the X-API-Key header.

The keys come from the PROPDOC_API_KEYS environment variable (.env), as name:key pairs separated by
commas, e.g. PROPDOC_API_KEYS=ruslana:k-1f9...,demo:k-77a... The name is what the rest of the API uses for
the client (rate limits, budgets, logs); the key itself is never logged. With no keys configured every call
is refused: a server must not run open by mistake.

Who uses it: api/deps.py (require_key) for every protected endpoint.
"""

import hmac
import os

ENV = "PROPDOC_API_KEYS"


def load_keys(text=None):
    """{key: client name} from "name:key,name:key" (default: the PROPDOC_API_KEYS variable).
    Raises ValueError on a pair without a name or a key, so a broken setting fails at start-up."""
    text = os.getenv(ENV, "") if text is None else text
    keys = {}
    for pair in filter(None, (p.strip() for p in text.split(","))):
        name, _, key = pair.partition(":")
        if not name.strip() or not key.strip():
            raise ValueError(f"{ENV}: every entry must be name:key, got {pair.split(':')[0]!r}...")
        keys[key.strip()] = name.strip()
    return keys


def client_for(key, keys):
    """The client name of `key`, or None. Every stored key is compared in constant time, so the answer time
    does not tell an attacker how much of a key was right."""
    found = None
    for stored, name in keys.items():
        if key and hmac.compare_digest(key.encode(), stored.encode()):
            found = name
    return found
