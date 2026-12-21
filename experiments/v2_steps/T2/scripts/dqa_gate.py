"""Target 2, F2 gate on the DetectiveQA dev build (rule fixed in results/v2_steps/T2/loop.md before the build).
Methods, all with settings frozen on the old dev data (no tuning here): BM25, summary-only, S1 live, S1 frozen,
S1 oracle (frozen everywhere, live records on the gold chunks), BM25 + RM3 (text), S1 + RM3.
Metrics: clue recall@10 (primary) and hit@10; queries = question text (primary) and question + options (secondary).
Intervals: bootstrap over novels (10,000 resamples, seed 42)."""
import argparse, json, sys
import numpy as np
sys.path.insert(0, "experiments/v2_steps/S2/scripts")
from s2 import rm3_terms, s1_setting
from v2 import registry, state, evalx
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize

ap = argparse.ArgumentParser(); ap.add_argument("--part", default="dev"); a = ap.parse_args()
st = f"dqa_{a.part}"
w1, spec = s1_setting(); fields = active_fields(w1); idf = ("text",)
prim = json.loads((registry.RESULTS / "primary.json").read_text())["settings"]
p2 = json.loads((registry.RESULTS / "S2/primary_S2.json").read_text())["settings"]
wsum = prim["summary_only_idftext"]
qs = [q for q in state.load_queries(st) if q["gold"]]
docs = state.load_documents(st)
M = ("bm25", "summary_only", "s1_live", "s1_frozen", "s1_oracle", "rm3_text", "rm3_s1")
res = {qk: {m: {"recall": [], "hit": []} for m in M} for qk in ("question", "question_options")}
rows = []
cache = {}
for q in qs:
    d = q["doc_id"]
    if d not in cache:
        doc = docs[d]
        cache = {d: (DocIndex(doc, records="live", desc_mode=spec["desc_mode"]), DocIndex(doc, records="frozen", desc_mode=spec["desc_mode"]), DocIndex(doc, records="none"))}
    L, F, N = cache[d]
    gold = set(q["gold"]); gi = np.array([c in gold for c in L.chunk_ids])
    for qk in ("question", "question_options"):
        text = q[qk]; qt = query_terms(text); qtok = set(tokenize(text))
        s = {}
        s["bm25"] = N.components(qt, ("text",)).chunk_scores({"text": 1.0})
        s["summary_only"] = N.components(qt, active_fields(wsum), idf).chunk_scores(wsum)
        s["s1_live"] = L.components(qt, fields, idf).chunk_scores(w1)
        s["s1_frozen"] = F.components(qt, fields, idf).chunk_scores(w1)
        s["s1_oracle"] = np.where(gi, s["s1_live"], s["s1_frozen"])
        q2 = dict(qt); [q2.__setitem__(t, p2["rm3_text"]["lam"] * v) for t, v in rm3_terms(N, s["bm25"], qtok, p2["rm3_text"]["fb"])]
        s["rm3_text"] = N.components(q2, ("text",)).chunk_scores({"text": 1.0})
        q3 = dict(qt); [q3.__setitem__(t, p2["rm3_s1"]["lam"] * v) for t, v in rm3_terms(L, s["s1_live"], qtok, p2["rm3_s1"]["fb"])]
        s["rm3_s1"] = L.components(q3, fields, idf).chunk_scores(w1)
        for m in M:
            top = {L.chunk_ids[i] for i in rank(s[m], 10)}
            res[qk][m]["recall"].append(len(top & gold) / len(gold)); res[qk][m]["hit"].append(float(bool(top & gold)))
    rows.append(d)
out = {"state": st, "n_questions": len(qs), "n_novels": len(set(rows)), "results": {}}
for qk in res:
    for met in ("recall", "hit"):
        r = {m: round(100 * float(np.mean(res[qk][m][met])), 2) for m in M}
        r["oracle_minus_frozen"] = evalx.cluster_bootstrap_diff(res[qk]["s1_oracle"][met], res[qk]["s1_frozen"][met], rows)
        r["live_minus_frozen"] = evalx.cluster_bootstrap_diff(res[qk]["s1_live"][met], res[qk]["s1_frozen"][met], rows)
        r["s1_live_minus_bm25"] = evalx.cluster_bootstrap_diff(res[qk]["s1_live"][met], res[qk]["bm25"][met], rows)
        r["s1_live_minus_rm3_text"] = evalx.cluster_bootstrap_diff(res[qk]["s1_live"][met], res[qk]["rm3_text"][met], rows)
        out["results"][f"{qk}/{met}@10"] = r
        print(qk, met, {m: r[m] for m in M}, "| oracle-frozen", evalx.fmt_diff(r["oracle_minus_frozen"]), "| live-frozen", evalx.fmt_diff(r["live_minus_frozen"]), flush=True)
g = out["results"]["question/recall@10"]["oracle_minus_frozen"]
out["gate"] = {"rule": "oracle - frozen recall@10 >= +3.0 and 95% lower bound > 0 (question only)", "value": g, "pass": g["diff"] >= 3.0 and g["lo"] > 0}
print("GATE", out["gate"])
(registry.RESULTS / "T2" / f"{st}_gate.json").write_text(json.dumps(out, indent=1))
