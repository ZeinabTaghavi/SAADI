"""Target 2 diagnostic (dev only): which query words could only be matched through LATE record fields of the
records linked to the gold chunk, and what live minus frozen gives on those queries (S1 scoring)."""
import json, sys
from collections import Counter
import numpy as np
from v2 import state, registry, splits, evalx, metrics as M
from v2.scorer import tokenize
from v2.hop import STOP

s1 = json.loads((registry.RESULTS / "primary.json").read_text())["s1_method"]
out = {}
for ds in ("musique_32k", "qasper_64k", "novelhopqa", "probe_p1b"):
    part = "all" if ds.startswith("probe") else "dev"
    qs = M.select(ds, part, cells=(1, 2, 3)) if ds.startswith("probe") else M.select(ds, "dev")
    docs = state.load_documents(ds, sorted({q["doc_id"] for q in qs}))
    rows = []
    for q in qs:
        doc = docs[q["doc_id"]]
        byid = {c["id"]: c for c in doc["chunks"]}
        gold = list(q["gold"]) or [c for g in q["groups"] for c in g]
        qt = {t for t in tokenize(q["question"]) if t not in STOP and len(t) > 2}
        late, early, intext = set(), set(), set()
        for g in gold:
            c = byid.get(g)
            if not c:
                continue
            ct = set(tokenize(c["text"]))
            intext |= qt & ct
            for name in doc["links"].get(g, []):
                r = doc["records"].get(name)
                if not r:
                    continue
                fields = [(name, r.get("name_step", -1))] + list(r.get("aliases", [])) + list(r.get("descs", []))
                for txt, st in fields:
                    tt = set(tokenize(txt)) & (qt - ct)
                    (early if int(st) <= c["step"] else late).update(tt)
        rows.append({"qid": q["query_id"], "late_only": sorted(late - early - intext), "early": sorted(early - intext), "missing": sorted(qt - intext)})
    lmf_all = M.compare(("S1", s1), ("S1", s1.replace("live", "frozen")), ds, qs)
    ids = frozenset(r["qid"] for r in rows if r["late_only"])
    sub = [q for q in qs if q["query_id"] in ids]
    lmf_late = M.compare(("S1", s1), ("S1", s1.replace("live", "frozen")), ds, sub) if sub else None
    out[ds] = {"queries": len(qs), "with_missing_word": sum(bool(r["missing"]) for r in rows), "with_early_memory_word": sum(bool(r["early"]) for r in rows),
               "with_late_only_word": len(ids), "lmf_all": round(lmf_all["diff"], 2), "lmf_late_only": (round(lmf_late["diff"], 2), round(lmf_late["lo"], 2), round(lmf_late["hi"], 2)) if lmf_late else None,
               "hr_live_late": round(lmf_late["a"], 1) if lmf_late else None, "hr_frozen_late": round(lmf_late["b"], 1) if lmf_late else None,
               "examples": [(r["qid"], r["late_only"][:5]) for r in rows if r["late_only"]][:4]}
    print(ds, json.dumps(out[ds]), flush=True)
(registry.RESULTS / "T2").mkdir(exist_ok=True)
(registry.RESULTS / "T2" / "diag_late_terms.json").write_text(json.dumps(out, indent=1))
