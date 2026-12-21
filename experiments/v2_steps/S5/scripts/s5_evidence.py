"""Evidence passage for a pending pair (check v2 and the provisional labeller): the sentences of the chunk where
the pending link arose that contain a form of X or of Y (at most 700 characters, in text order); for the model's
own aliases (no chunk) the record's earliest descriptions. Built from the run 1b probe-build state."""
import re
from functools import lru_cache
from v2 import state
from v2.scorer import tokenize

SENT = re.compile(r"(?<=[.!?;])\s+")

@lru_cache(maxsize=16)
def _doc(book):
    return state.load_documents("probe_p1b", [book])[book]

def _hits(sentence, forms):
    st = set(tokenize(sentence))
    return any(f and set(f) <= st for f in forms)

def evidence(p, limit=700):
    doc = _doc(p["book"])
    forms = [tuple(tokenize(p["x"])), tuple(tokenize(p["y"]))] + [tuple(tokenize(a)) for a in (p.get("y_aliases") or [])]
    forms = [f for f in forms if f]
    if p.get("chunk_id"):
        text = next((c["text"] for c in doc["chunks"] if c["id"] == p["chunk_id"]), "")
        sents = [s.strip() for s in SENT.split(re.sub(r"\s+", " ", text)) if _hits(s, forms)]
        out = ""
        for s in sents:
            if len(out) + len(s) + 1 > limit:
                break
            out += (" " if out else "") + s
        if out:
            return out
    r = doc["records"].get(p["y"]) or {}
    ds = " ".join(d for d, _ in sorted(r.get("descs", []), key=lambda d: d[1])[:4])
    return ds[:limit] or "(no passage)"
