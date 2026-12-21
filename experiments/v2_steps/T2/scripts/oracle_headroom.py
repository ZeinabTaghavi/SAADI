"""Target 2, idea 1 (dev only): oracle headroom of the stateful part under S1 scoring, and live minus frozen
by gold-chunk position (fifths of the document, fixed in advance).
Oracle: frozen records for every chunk, except that the gold chunks get their live records. The HR@10 gain of the
oracle over frozen is the most any scoring of these records could win from information learned later."""
import json, sys
import numpy as np
sys.path.insert(0, "experiments/v2_steps/S2/scripts")
from s2 import s1_setting
from v2 import state, registry, metrics as M, evalx
from v2.scorer import DocIndex, active_fields, query_terms, rank

w1, spec = s1_setting(); fields = active_fields(w1); idf = ("text",)
res = {}
for ds in ("musique_32k", "qasper_64k", "novelhopqa", "probe_p1b"):
    qs = M.select(ds, "all", cells=(1, 2, 3)) if ds.startswith("probe") else M.select(ds, "dev")
    docs = state.load_documents(ds, sorted({q["doc_id"] for q in qs}))
    H = {"live": [], "frozen": [], "oracle": []}; pos = []; dids = []
    cache = {}
    for q in qs:
        d = q["doc_id"]
        if d not in cache:
            cache = {d: (DocIndex(docs[d], records="live", desc_mode=spec["desc_mode"]), DocIndex(docs[d], records="frozen", desc_mode=spec["desc_mode"]))}
        L, F = cache[d]
        qt = query_terms(q["question"])
        sl = L.components(qt, fields, idf).chunk_scores(w1); sf = F.components(qt, fields, idf).chunk_scores(w1)
        gold = set(q["gold"]) | {c for g in q["groups"] for c in g}
        gi = np.array([c in gold for c in L.chunk_ids])
        so = np.where(gi, np.maximum(sl, sf), sf)
        for k, s in (("live", sl), ("frozen", sf), ("oracle", so)):
            H[k].append(float(evalx.hit(q, [L.chunk_ids[i] for i in rank(s, 10)], 10)))
        idxs = [i for i, c in enumerate(L.chunk_ids) if c in gold]
        pos.append(min(4, int(5 * (min(idxs) if idxs else 0) / max(1, len(L.chunk_ids))))); dids.append(d)
    unit = [q["query_id"] for q in qs] if ds.startswith("probe") else dids
    r = {"n": len(qs), "hr_live": 100 * np.mean(H["live"]), "hr_frozen": 100 * np.mean(H["frozen"]), "hr_oracle": 100 * np.mean(H["oracle"]),
         "oracle_minus_frozen": evalx.cluster_bootstrap_diff(H["oracle"], H["frozen"], unit), "live_minus_frozen": evalx.cluster_bootstrap_diff(H["live"], H["frozen"], unit),
         "by_fifth": {}}
    for b in range(5):
        ix = [i for i, p in enumerate(pos) if p == b]
        if ix:
            r["by_fifth"][b + 1] = {"n": len(ix), "live_minus_frozen": round(100 * (np.mean([H["live"][i] for i in ix]) - np.mean([H["frozen"][i] for i in ix])), 2),
                                    "oracle_minus_frozen": round(100 * (np.mean([H["oracle"][i] for i in ix]) - np.mean([H["frozen"][i] for i in ix])), 2)}
    res[ds] = r
    print(ds, f"n={r['n']} live {r['hr_live']:.1f} frozen {r['hr_frozen']:.1f} oracle {r['hr_oracle']:.1f} | oracle-frozen {evalx.fmt_diff(r['oracle_minus_frozen'])} | live-frozen {evalx.fmt_diff(r['live_minus_frozen'])} | by fifth {r['by_fifth']}", flush=True)
(registry.RESULTS / "T2/oracle_headroom.json").write_text(json.dumps(res, indent=1, default=float))
