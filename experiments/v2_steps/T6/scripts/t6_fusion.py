"""Target 6, CPU ideas on dev (test once by --part test after hashing): CR + RM3 (the control every RM3 comparison
needs), union headroom of CR + RM3 and S1 + RM3, and RRF fusions (k = 60, no tuning):
  rrf_cr_s1:   RRF(CR + RM3, S1 + RM3)        the memory added to CR
  rrf_cr_bm25: RRF(CR + RM3, BM25 + RM3)      ensemble control (no memory)
RM3 everywhere: fb 10, 8 terms, lambda as fixed in S2 (0.25 on S1; 0.5 on text-only rankings)."""
import argparse, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, "experiments/v2_steps/S2/scripts")
from s2 import rm3_terms, s1_setting
from v2 import registry, state, metrics as M, evalx, runs
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize

W1, SPEC = s1_setting(); F = active_fields(W1); IDF = ("text",)
P2 = json.loads((registry.RESULTS / "S2/primary_S2.json").read_text())["settings"]
K = 60

def rrf(*rankings):
    s = defaultdict(float)
    for r in rankings:
        for i, c in enumerate(r[:200]):
            s[c] += 1.0 / (K + i + 1)
    return [c for c, _ in sorted(s.items(), key=lambda kv: -kv[1])]

def job(args):
    ds, d, qlist = args
    doc = state.load_documents(ds, [d])[d]
    L = DocIndex(doc, records="live", desc_mode=SPEC["desc_mode"]); N = DocIndex(doc, records="none")
    out = defaultdict(dict)
    for q in qlist:
        qt = query_terms(q["question"]); qtok = set(tokenize(q["question"]))
        ids = L.chunk_ids
        s_cr = N.components(qt, ("crtext",)).chunk_scores({"crtext": 1.0})
        q2 = dict(qt); [q2.__setitem__(t, P2["rm3_text"]["lam"] * v) for t, v in rm3_terms(N, s_cr, qtok, P2["rm3_text"]["fb"])]
        cr_rm3 = [N.chunk_ids[i] for i in rank(N.components(q2, ("crtext",)).chunk_scores({"crtext": 1.0}), 200)]
        s_b = N.components(qt, ("text",)).chunk_scores({"text": 1.0})
        q3 = dict(qt); [q3.__setitem__(t, P2["rm3_text"]["lam"] * v) for t, v in rm3_terms(N, s_b, qtok, P2["rm3_text"]["fb"])]
        bm_rm3 = [N.chunk_ids[i] for i in rank(N.components(q3, ("text",)).chunk_scores({"text": 1.0}), 200)]
        s_1 = L.components(qt, F, IDF).chunk_scores(W1)
        q4 = dict(qt); [q4.__setitem__(t, P2["rm3_s1"]["lam"] * v) for t, v in rm3_terms(L, s_1, qtok, P2["rm3_s1"]["fb"])]
        s1_rm3 = [ids[i] for i in rank(L.components(q4, F, IDF).chunk_scores(W1), 200)]
        qid = q["query_id"]
        out["cr"][qid] = [N.chunk_ids[i] for i in rank(s_cr, 200)]
        out["cr_rm3"][qid] = cr_rm3; out["bm25_rm3"][qid] = bm_rm3; out["s1_rm3"][qid] = s1_rm3
        out["rrf_cr_s1"][qid] = rrf(cr_rm3, s1_rm3); out["rrf_cr_bm25"][qid] = rrf(cr_rm3, bm_rm3)
    return dict(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="dev"); a = ap.parse_args()
    if a.part == "test":
        assert (registry.RESULTS / "T6/primary_T6.json").exists(), "hash the dev choice first"
    res = {}
    for ds in ("musique_32k", "qasper_64k", "novelhopqa", "loogle"):
        qs = M.select(ds, a.part); by = defaultdict(list)
        for q in qs: by[q["doc_id"]].append(q)
        merged = defaultdict(dict)
        with ProcessPoolExecutor(int(registry.os.environ.get("V2_WORKERS", "12"))) as ex:
            for o in ex.map(job, [(ds, d, l) for d, l in sorted(by.items())]):
                for m, r in o.items(): merged[m].update(r)
        if a.part == "test":  # test: the CR + RM3 control and the union diagnostic only (RRF is not a candidate setting)
            merged = {m: merged[m] for m in ("cr", "cr_rm3", "s1_rm3", "bm25_rm3")}
        H = {m: [float(evalx.hit(q, merged[m][q["query_id"]], 10)) for q in qs] for m in merged}
        H["union_cr_s1"] = [max(x, y) for x, y in zip(H["cr_rm3"], H["s1_rm3"])]
        H["union_cr_bm25"] = [max(x, y) for x, y in zip(H["cr_rm3"], H["bm25_rm3"])]  # step 0 controls: is the S1 union special?
        H["union_crrm3_cr"] = [max(x, y) for x, y in zip(H["cr_rm3"], H["cr"])]
        docs = [q["doc_id"] for q in qs]
        r = {"n": len(qs), "hr": {m: round(100 * np.mean(h), 2) for m, h in H.items()},
             "vs": {f"{x}-{y}": evalx.cluster_bootstrap_diff(H[x], H[y], docs) for x, y in [z for z in [("s1_rm3", "cr_rm3"), ("rrf_cr_s1", "cr_rm3"), ("rrf_cr_bm25", "cr_rm3"), ("rrf_cr_s1", "rrf_cr_bm25"), ("union_cr_s1", "cr_rm3"), ("cr_rm3", "cr"), ("union_cr_s1", "union_cr_bm25"), ("union_cr_s1", "union_crrm3_cr")] if z[0] in H and z[1] in H]}}
        res[ds] = r
        print(a.part, ds, r["hr"], flush=True)
        for k, v in r["vs"].items(): print("   ", k, evalx.fmt_diff(v), flush=True)
        if a.part == "test":
            for m, rows in merged.items(): runs.save_run("T6", ds, m, rows, {"settings": "primary_T6.json"})
    (registry.RESULTS / "T6" / f"fusion_{a.part}.json").write_text(json.dumps(res, indent=1, default=float))

if __name__ == "__main__":
    main()
