"""Evidence passage for a pending pair (check v2 and the provisional labeller): the sentences of the chunk where
the pending link arose that contain a form of X or of Y (at most 700 characters, in text order); for the model's
own aliases (no chunk) the record's earliest descriptions. Built from the run 1b probe-build state."""
import re
from functools import lru_cache
from v2 import state
from v2.scorer import tokenize

SENT = re.compile(r"(?<=[.!?;])\s+")

@lru_cache(maxsize=32)
def _doc(book, st="probe_p1b"):
    return state.load_documents(st, [book])[book]

def _hits(sentence, forms):
    st = set(tokenize(sentence))
    return any(f and set(f) <= st for f in forms)

def evidence(p, limit=700):
    doc = _doc(p["book"], p.get("state", "probe_p1b"))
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


# ---- check v3 (S5 loop round 2, idea 2): only the passage builder changes ----
_sent_cache = {}

def _sentences(book, st="probe_p1b"):
    """(step, sentence) in text order for the whole book (the caller keeps only steps read so far)."""
    if (book, st) not in _sent_cache:
        _sent_cache[(book, st)] = [(c["step"], s.strip(), frozenset(tokenize(s))) for c in _doc(book, st)["chunks"] for s in SENT.split(re.sub(r"\s+", " ", c["text"])) if s.strip()]
    return _sent_cache[(book, st)]

def evidence_v3(p, limit=700):
    """Causal passage: first every sentence of the text read so far (steps <= the pair's step) that names both X and
    Y, most recent first; then v2's passage (the pair's chunk sentences naming X or Y, or the record's descriptions).
    Capped at `limit` characters. Fixed before the v3 run (results/v2_steps/S5/loop.md)."""
    fx = [tuple(tokenize(p["x"]))]
    fy = [tuple(tokenize(p["y"]))] + [tuple(tokenize(a)) for a in (p.get("y_aliases") or [])]
    fx = [f for f in fx if f]; fy = [f for f in fy if f]
    step = p.get("step")
    sx = [set(f) for f in fx]; sy = [set(f) for f in fy]
    both = [s for st, s, tk in _sentences(p["book"], p.get("state", "probe_p1b")) if (step is None or st <= int(step)) and any(f <= tk for f in sx) and any(f <= tk for f in sy)]
    out = ""
    for s in reversed(both):
        if len(out) + len(s) + 1 > limit:
            break
        out += (" " if out else "") + s
    rest = evidence(p, limit)
    if rest and rest != "(no passage)" and rest not in out and len(out) + len(rest) + 1 <= limit:
        out += (" " if out else "") + rest
    elif not out:
        out = rest
    return out[:limit]
