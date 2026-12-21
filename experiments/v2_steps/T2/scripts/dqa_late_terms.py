"""Target 2, DetectiveQA dev: why the gate failed. For each question, words that the clue chunk lacks but that records
linked to the clue chunk gain only AFTER the chunk's step (late-only), for the question alone and with the options."""
import json
from v2 import state, registry, evalx
from v2.scorer import tokenize
from v2.hop import STOP
qs = [q for q in state.load_queries("dqa_dev") if evalx.eligible(q)]
docs = state.load_documents("dqa_dev", sorted({q["doc_id"] for q in qs}))
out = {}
for field in ("question", "question_options"):
    n_late = n_miss = n_early = 0; ex = []
    for q in qs:
        doc = docs[q["doc_id"]]; byid = {c["id"]: c for c in doc["chunks"]}
        gold = list(q["gold"]) or [c for g in q["groups"] for c in g]
        qt = {t for t in tokenize(q[field]) if t not in STOP and len(t) > 2}
        late, early, intext = set(), set(), set()
        for g in gold:
            c = byid.get(g)
            if not c: continue
            ct = set(tokenize(c["text"])); intext |= qt & ct
            for name in doc["links"].get(g, []):
                r = doc["records"].get(name)
                if not r: continue
                for txt, st in [(name, r.get("name_step", -1))] + list(r.get("aliases", [])) + list(r.get("descs", [])):
                    tt = set(tokenize(txt)) & (qt - ct)
                    (early if int(st) <= c["step"] else late).update(tt)
        lo = late - early - intext
        n_late += bool(lo); n_miss += bool(qt - intext); n_early += bool(early - intext)
        if lo and len(ex) < 6: ex.append((q["query_id"], q[field][:120], sorted(lo)[:6]))
    out[field] = {"questions": len(qs), "with_word_missing_from_clue_text": n_miss, "with_early_memory_word": n_early, "with_late_only_word": n_late, "examples": ex}
    print(field, json.dumps(out[field])[:1200])
(registry.RESULTS / "T2" / "dqa_late_terms.json").write_text(json.dumps(out, indent=1))
