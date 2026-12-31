import hashlib
import json
import unicodedata

# Topics that bypass the cache. Go through all of yours: this is a beginning.
PERSONALIZED = {"track_order", "track_refund", "get_invoice", "check_invoice",
                "cancel_order", "change_order", "change_shipping_address"}

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split()).strip(" ?!.")

def namespace(req: dict) -> str:
    """Everything that can change the answer, except the question itself."""
    parts = {
        "tenant": req["tenant_id"],             # never share across tenants
        "prompt_version": req["prompt_version"],
        "model": req["model"],
        "params": {k: req.get(k) for k in ("temperature", "max_tokens")},
        "tools": sorted(t["name"] for t in req.get("tools", [])),
        "locale": req.get("locale", "en-US"),
    }
    blob = json.dumps(parts, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]

def exact_key(req: dict, question: str) -> str:
    digest = hashlib.sha256(normalize(question).encode()).hexdigest()
    return f"wm:{namespace(req)}:{digest}"
