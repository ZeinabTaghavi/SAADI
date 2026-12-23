"""Target 6, pre-registered non-inferiority against Contextual Retrieval + RM3 (judge round 3, score 7/10).
  --margins: fix the margins on dev and write results/v2_steps/T6/primary_T6_noninf.json (hashed and committed before any
             S6 test number exists). delta_d = 0.5 x the lower 95% bound (documents resampled) of CR+RM3 minus BM25+RM3 on
             dev: keep at least half of CR's conservatively estimated gain. Family: MuSiQue-32K and QASPER-64K; NovelHopQA
             is descriptive only (CR shows no gain over BM25 there, so delta would be about 0 and the test meaningless).
  --evaluate SYSTEM: test, one-sided: H0 diff <= -delta; p = share of document resamples with mean <= -delta;
             Holm over the family; non-inferior if Holm p < 0.05. SYSTEM is a saved run (step/method). S1 + RM3 is
             reported as exploratory only, because its test numbers were already seen."""
import argparse, hashlib, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "experiments/v2_steps/T6/scripts")
from v2 import runs, registry, metrics as M, evalx
OUT = registry.RESULTS / "T6"
FAMILY = ("musique_32k", "qasper_64k")

def boot(a, b, docs, seed=evalx.SEED, n=evalx.N_BOOT):
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    g = defaultdict(list)
    for i, x in enumerate(docs): g[x].append(i)
    k = sorted(g); s = np.array([d[g[x]].sum() for x in k]); c = np.array([len(g[x]) for x in k], float)
    idx = np.random.default_rng(seed).integers(0, len(k), size=(n, len(k)))
    return d.mean(), s[idx].sum(1) / c[idx].sum(1)

def margins():
    from t6_fusion import job
    res = {}
    for ds in FAMILY + ("novelhopqa",):
        qs = M.select(ds, "dev"); by = defaultdict(list)
        for q in qs: by[q["doc_id"]].append(q)
        merged = defaultdict(dict)
        for o in map(job, [(ds, d, l) for d, l in sorted(by.items())]):
            for m, r in o.items(): merged[m].update(r)
        h = {m: [float(evalx.hit(q, merged[m][q["query_id"]], 10)) for q in qs] for m in ("cr_rm3", "bm25_rm3")}
        mean, means = boot(h["cr_rm3"], h["bm25_rm3"], [q["doc_id"] for q in qs])
        lo = float(np.percentile(means, 2.5))
        res[ds] = {"cr_rm3_minus_bm25_rm3_dev": round(float(mean), 2), "lower95": round(lo, 2), "delta": round(max(0.0, 0.5 * lo), 2)}
        print(ds, res[ds], flush=True)
    obj = {"step": "T6 non-inferiority against CR + RM3 (pre-registered)", "family": list(FAMILY), "descriptive": ["novelhopqa", "loogle"],
           "margins": {ds: res[ds]["delta"] for ds in FAMILY}, "dev_basis": res,
           "rule": "one-sided, H0: system - CR+RM3 <= -delta; p = share of 10,000 document resamples (seed 42) with mean <= -delta; Holm over the family; non-inferior where Holm p < 0.05",
           "primary_system": "S6 + RM3 (S6 state, S1 weights, RM3 fb 10, 8 terms, lambda 0.25); S6-ctx + RM3 replaces it only if built and adopted on dev",
           "exploratory": "S1 + RM3 (its test numbers were seen before this file)",
           "claims": {"all non-inferior": "matches CR + RM3 within delta", "interval wider than delta": "inconclusive", "none ahead": "no setting is ahead of CR + RM3 on real data"}}
    txt = json.dumps(obj, indent=1, sort_keys=True); (OUT / "primary_T6_noninf.json").write_text(txt)
    print("sha256", hashlib.sha256(txt.encode()).hexdigest())

def evaluate(ref, label):
    pr = json.loads((OUT / "primary_T6_noninf.json").read_text()); out = {}
    for ds in FAMILY + ("novelhopqa", "loogle"):
        if ds not in FAMILY and not runs.exists(ref[0], ds, ref[1]):
            continue  # descriptive datasets the system was not built on (S6: MuSiQue-32K and QASPER-64K only)
        qs = M.select(ds, "test")
        a = M.hits(ref[0], ds, ref[1], qs); b = M.hits("T6", ds, "cr_rm3", qs)
        mean, means = boot(a, b, [q["doc_id"] for q in qs])
        r = {"diff": round(float(mean), 2), "lower95_one_sided": round(float(np.percentile(means, 5)), 2)}
        if ds in FAMILY:
            dl = pr["margins"][ds]; r["delta"] = dl; r["p"] = float((means <= -dl).mean())
        out[ds] = r
    ps = {ds: out[ds]["p"] for ds in FAMILY}
    for ds, p in evalx.holm(ps).items():
        out[ds]["holm_p"] = p; out[ds]["non_inferior"] = p < 0.05
    print(label, json.dumps(out)); return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--margins", action="store_true"); ap.add_argument("--evaluate", nargs=2, metavar=("STEP", "METHOD")); ap.add_argument("--label", default="")
    a = ap.parse_args()
    if a.margins: margins()
    if a.evaluate:
        res = evaluate(tuple(a.evaluate), a.label)
        f = OUT / "noninf_test.json"; allr = json.loads(f.read_text()) if f.exists() else {}
        allr[a.label or "/".join(a.evaluate)] = res; f.write_text(json.dumps(allr, indent=1))
