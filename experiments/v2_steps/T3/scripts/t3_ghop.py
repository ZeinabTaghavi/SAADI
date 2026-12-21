"""Target 3: G-hop (S2b plus a specificity gate on pivots) and the fixed stack S1 + RM3 + hop (dev grid; test once by --apply).
G-hop gate: (a) the pivot form (placeholder tokens FIGREF/TABREF/SECREF stripped) is a record form in at most k
documents of the split part (k a count: with 12-16 papers a percentage is too coarse, round-3 judge); (b) its rarest token has chunk-text idf >= the median idf of the document's chunk-text tokens.
Stack: RM3 terms from the plain S1 ranking (fb 10, 8 terms, 0.25 * v/max) plus the hop terms (0.25), one query.
Variants on dev: ghop k in {1, 2}; stack with S2b; stack with the chosen G-hop. Controls: S1, S1 + RM3, S2b."""
import argparse, json, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, "experiments/v2_steps/S2/scripts")
from s2 import rm3_terms, s1_setting
from v2 import registry, state, splits, metrics as M, evalx, runs
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize
from v2.hop import build_graph, expansions, expanded_terms, form_tokens

W1, SPEC = s1_setting(); FIELDS = active_fields(W1); IDF = ("text",)
P2 = json.loads((registry.RESULTS / "S2/primary_S2.json").read_text())["settings"]["rm3_s1"]
PB = json.loads((registry.RESULTS / "S2/primary_S2b.json").read_text())["setting"]
OWN = ("alias_of_pivot", "named_in_pivot_desc")
PLACE = re.compile(r"(fig|tab|sec)ref\\d*|inlineform\\d*|displayform\\d*")
DATASETS = ("musique_32k", "qasper_64k", "novelhopqa", "loogle")

def clean(ft):
    return tuple(t for t in ft if not PLACE.fullmatch(t))

def form_df(ds, part):
    """number of documents of the split part holding a record with this (cleaned) form."""
    parts = splits.doc_partition(ds); df = Counter(); n = 0
    for d, doc in state.load_documents(ds, sorted(k for k, v in parts.items() if v == part)).items():
        n += 1; seen = set()
        for name, r in doc["records"].items():
            for t in [name, *[a for a, _ in r.get("aliases", [])]]:
                f = clean(form_tokens(t))
                if f: seen.add(f)
        df.update(seen)
    return df, n

def job(args):
    ds, d, qlist, variants, dfn = args
    df, ndocs = dfn
    doc = state.load_documents(ds, [d])[d]
    idx = DocIndex(doc, records="live", desc_mode=SPEC["desc_mode"]); g = build_graph(doc)
    cdf = Counter()
    for tf in idx.ctf["text"]: cdf.update(tf.keys())
    idf = {t: np.log(1 + idx.n / c) for t, c in cdf.items()}; med = float(np.median(list(idf.values()))) if idf else 0.0
    out = defaultdict(dict); stats = Counter()
    for q in qlist:
        qtok = set(tokenize(q["question"])); qt0 = query_terms(q["question"])
        s0 = idx.components(qt0, FIELDS, IDF).chunk_scores(W1)
        rm3 = rm3_terms(idx, s0, qtok, P2["fb"])
        out["s1"][q["query_id"]] = [idx.chunk_ids[i] for i in rank(s0, 200)]
        for v in variants:
            if v["gate"] is None:
                ok = None
            else:
                p = v["gate"]
                def ok(rec, pform, p=p):
                    f = clean(pform)
                    if not f: return False
                    if df.get(f, 0) > p: return False
                    return max(idf.get(t, 0.0) for t in f) >= med
            exps = expansions(g, q["question"], max_names=PB["n"], max_reach=PB["R"], kinds=OWN, pivot_ok=ok)
            stats[(v["name"], "fired")] += bool(exps)
            qt, _ = expanded_terms(q["question"], exps, PB["lam"])
            if v["stack"]:
                for t, w in rm3: qt[t] = qt.get(t, 0.0) + P2["lam"] * w
            s = idx.components(qt, FIELDS, IDF).chunk_scores(W1)
            out[v["name"]][q["query_id"]] = [idx.chunk_ids[i] for i in rank(s, 200)]
        q3 = dict(qt0)
        for t, w in rm3: q3[t] = P2["lam"] * w
        out["s1_rm3"][q["query_id"]] = [idx.chunk_ids[i] for i in rank(idx.components(q3, FIELDS, IDF).chunk_scores(W1), 200)]
    return dict(out), dict(stats)

VARIANTS = [{"name": "s2b", "gate": None, "stack": False}, {"name": "ghop_k1", "gate": 1, "stack": False}, {"name": "ghop_k2", "gate": 2, "stack": False},
            {"name": "stack_s2b", "gate": None, "stack": True}, {"name": "stack_ghop_k1", "gate": 1, "stack": True}, {"name": "stack_ghop_k2", "gate": 2, "stack": True}]

def run(part, only=None):
    res = {}
    variants = [v for v in VARIANTS if not only or v["name"] in only]
    for ds in DATASETS:
        qs = M.select(ds, part); by = defaultdict(list)
        for q in qs: by[q["doc_id"]].append(q)
        dfn = form_df(ds, part); merged = defaultdict(dict); stats = Counter()
        with ProcessPoolExecutor(int(registry.os.environ.get("V2_WORKERS", "12"))) as ex:
            for o, st in ex.map(job, [(ds, d, l, variants, dfn) for d, l in sorted(by.items())]):
                for m, r in o.items(): merged[m].update(r)
                stats.update(st)
        docs = [q["doc_id"] for q in qs]
        H = {m: [float(evalx.hit(q, merged[m][q["query_id"]], 10)) for q in qs] for m in merged}
        r = {"n": len(qs), "hr": {m: round(100 * np.mean(h), 2) for m, h in H.items()}, "fired": {k[0]: v for k, v in stats.items() if k[1] == "fired"}}
        r["vs"] = {f"{a}-{b}": evalx.cluster_bootstrap_diff(H[a], H[b], docs) for a, b in [x for x in
                   [("ghop_k1", "s1"), ("ghop_k2", "s1"), ("ghop_k1", "s2b"), ("ghop_k2", "s2b"), ("s2b", "s1"),
                    ("stack_s2b", "s1_rm3"), ("stack_ghop_k1", "s1_rm3"), ("stack_ghop_k2", "s1_rm3"), ("stack_s2b", "s2b"), ("s1_rm3", "s1"), ("stack_s2b", "s1")] if x[0] in H and x[1] in H]}
        res[ds] = r
        print(part, ds, r["hr"], "fired", r["fired"], flush=True)
        for k, v in r["vs"].items(): print("   ", k, evalx.fmt_diff(v), flush=True)
        if part == "test":
            for m, rows in merged.items():
                runs.save_run("T3", ds, m, rows, {"settings": "primary_T3.json"})
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="dev"); ap.add_argument("--only", default=""); a = ap.parse_args()
    if a.part == "test":
        assert (registry.RESULTS / "T3/primary_T3.json").exists(), "hash the dev choice first"
    out = run(a.part, set(a.only.split(",")) - {""})
    (registry.RESULTS / "T3" / f"ghop_{a.part}.json").write_text(json.dumps(out, indent=1, default=float))
