"""Target 3: query-time feedback from the memory vs RM3 (dev only unless --apply).
Expansions, all added at lam to the S1 query, all with the same token budget T:
  rm3      RM3 from the S1 top 10 chunk texts (weights v/max)
  mrf_all  memory feedback: records linked to the S1 top 10, f(e) = sum_r w_r log(N/|links(e)|);
           tokens of the top records' name, aliases and best-matching description, ranked by f(e) * idf
  mrf_out  mrf_all restricted to tokens absent from the top-10 text (analysis only)
  rnd_out  control: random document tokens absent from the top-10 text, idf matched to mrf_out (seeded)
  mrf_shuf mrf_all with record contents shuffled across the document's records (links kept; seeded)
  mrf_frz  mrf_all from frozen records (record content as known at each feedback chunk's step)
Precheck: share of added tokens found in the gold chunks' text, per expansion."""
import argparse, json, random, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, "experiments/v2_steps/S2/scripts")
from s2 import s1_setting
from v2 import registry, state, metrics as M, evalx
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize
from v2.hop import STOP

W1, SPEC = s1_setting(); FIELDS = active_fields(W1); IDF = ("text",)
FB = 10; TOPREC = 5

def idf_of(idx):
    df = Counter()
    for tf in idx.ctf["text"]:
        df.update(tf.keys())
    return {t: np.log(1 + idx.n / c) for t, c in df.items()}, np.log(1 + idx.n)

def rm3(idx, s, qtok, T):
    top = rank(s, FB); w = np.maximum(s[top], 0)
    if w.sum() <= 0: return []
    w = w / w.sum(); p = Counter()
    for wi, i in zip(w, top):
        tf = idx.ctf["text"][i]; L = max(1, sum(tf.values()))
        for t, f in tf.items():
            if t not in qtok and len(t) >= 3 and t not in STOP:
                p[t] += wi * f / L
    best = p.most_common(T)
    return [(t, v / best[0][1]) for t, v in best] if best else []

def mrf(doc, idx, s, qtok, T, idf, idf0, view="live", contents=None, out_only=False):
    top = rank(s, FB); w = np.maximum(s[top], 0)
    if w.sum() <= 0: return []
    w = w / w.sum(); recs = doc["records"]; links = doc["links"]
    nlinks = Counter(n for names in links.values() for n in names)
    toptext = set().union(*[set(idx.ctf["text"][i]) for i in top])
    f, cut = Counter(), {}
    for wi, i in zip(w, top):
        c = doc["chunks"][i]
        for n in links.get(c["id"], []):
            if n in recs:
                f[n] += wi * np.log(idx.n / max(1, nlinks[n]))
                cut[n] = max(cut.get(n, -1), c["step"])
    score = Counter()
    for n, fe in f.most_common(TOPREC):
        r = (contents or recs)[n] if contents is None else contents[n]
        lim = 10**9 if view == "live" else cut[n]
        forms = [n if contents is None else r["_name"]] + [a for a, st in r["aliases"] if st <= lim]
        descs = [d for d, st in r["descs"] if st <= lim]
        # best description: the one sharing most tokens with the query (ties: the first)
        best = max(descs, key=lambda d: len(set(tokenize(d)) & qtok), default="")
        for t in tokenize(" ".join(forms) + " " + best):
            if t in qtok or len(t) < 3 or t in STOP: continue
            if out_only and t in toptext: continue
            score[t] = max(score[t], fe * idf.get(t, idf0))
    best = score.most_common(T)
    return [(t, v / best[0][1]) for t, v in best] if best else []

def shuffled_contents(doc, seed):
    names = sorted(doc["records"]); perm = names[:]; random.Random(seed).shuffle(perm)
    return {a: dict(doc["records"][b], _name=b) for a, b in zip(names, perm)}

def rnd_out(idx, s, qtok, ref, idf, idf0, seed):
    """random tokens absent from the top-10 text, each idf-matched (nearest unused) to a token of ref."""
    top = rank(s, FB); toptext = set().union(*[set(idx.ctf["text"][i]) for i in top])
    pool = sorted(t for t in idf if t not in toptext and t not in qtok and len(t) >= 3 and t not in STOP)
    if not pool: return []
    rng = random.Random(seed); out, used = [], set()
    arr = np.array([idf[t] for t in pool])
    for t, v in ref:
        target = idf.get(t, idf0); order = np.argsort(np.abs(arr - target))[:20]
        cand = [pool[j] for j in order if pool[j] not in used]
        if cand:
            pick = rng.choice(cand[:5]); used.add(pick); out.append((pick, v))
    return out

def job(args):
    ds, d, qlist, T, lam = args
    doc = state.load_documents(ds, [d])[d]
    L = DocIndex(doc, records="live", desc_mode=SPEC["desc_mode"])
    idf, idf0 = idf_of(L); shuf = shuffled_contents(doc, 42)
    rows = []
    for q in qlist:
        qt = query_terms(q["question"]); qtok = set(tokenize(q["question"]))
        s = L.components(qt, FIELDS, IDF).chunk_scores(W1)
        gold = set(q["gold"]) | {c for g in q["groups"] for c in g}
        gtext = set().union(*[set(L.ctf["text"][L.pos[c]]) for c in gold if c in L.pos]) if gold else set()
        exps = {"rm3": rm3(L, s, qtok, T), "mrf_all": mrf(doc, L, s, qtok, T, idf, idf0),
                "mrf_out": mrf(doc, L, s, qtok, T, idf, idf0, out_only=True),
                "mrf_shuf": mrf(doc, L, s, qtok, T, idf, idf0, contents=shuf), "mrf_frz": mrf(doc, L, s, qtok, T, idf, idf0, view="frozen")}
        exps["rnd_out"] = rnd_out(L, s, qtok, exps["mrf_out"], idf, idf0, hash(q["query_id"]) % 10**6)
        exps["rm3+mrf_all"] = exps["rm3"] + [(t, v) for t, v in exps["mrf_all"] if t not in dict(exps["rm3"])]
        r = {"qid": q["query_id"], "doc": d, "base": float(evalx.hit(q, [L.chunk_ids[i] for i in rank(s, 10)], 10))}
        for k, e in exps.items():
            q2 = dict(qt)
            for t, v in e: q2[t] = q2.get(t, 0) + lam * v
            s2 = L.components(q2, FIELDS, IDF).chunk_scores(W1)
            r[k] = float(evalx.hit(q, [L.chunk_ids[i] for i in rank(s2, 10)], 10))
            r[k + "_n"] = len(e); r[k + "_ingold"] = sum(t in gtext for t, _ in e)
        rows.append(r)
    return rows

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--T", type=int, default=8); ap.add_argument("--lam", type=float, default=0.25)
    ap.add_argument("--datasets", default="qasper_64k,musique_32k,novelhopqa"); ap.add_argument("--part", default="dev"); a = ap.parse_args()
    assert a.part == "dev", "test is printed once, by a separate hashed command"
    out = {}
    for ds in a.datasets.split(","):
        qs = M.select(ds, "dev"); by = {}
        for q in qs: by.setdefault(q["doc_id"], []).append(q)
        rows = []
        with ProcessPoolExecutor(int(registry.os.environ.get("V2_WORKERS", "12"))) as ex:
            for r in ex.map(job, [(ds, d, l, a.T, a.lam) for d, l in sorted(by.items())]): rows += r
        keys = ["rm3", "mrf_all", "mrf_out", "rnd_out", "mrf_shuf", "mrf_frz", "rm3+mrf_all"]
        docs = [r["doc"] for r in rows]
        res = {"n": len(rows), "S1": round(100 * np.mean([r["base"] for r in rows]), 2)}
        for k in keys:
            n = sum(r[k + "_n"] for r in rows); g = sum(r[k + "_ingold"] for r in rows)
            res[k] = {"hr": round(100 * np.mean([r[k] for r in rows]), 2), "tokens_per_q": round(n / len(rows), 2), "share_in_gold": round(g / max(1, n), 3),
                      "vs_S1": evalx.cluster_bootstrap_diff([r[k] for r in rows], [r["base"] for r in rows], docs),
                      "vs_rm3": evalx.cluster_bootstrap_diff([r[k] for r in rows], [r["rm3"] for r in rows], docs)}
        out[ds] = res
        print(ds, "S1", res["S1"], " | ".join(f"{k}: {res[k]['hr']} (in gold {res[k]['share_in_gold']}, vs S1 {evalx.fmt_diff(res[k]['vs_S1'])}, vs RM3 {evalx.fmt_diff(res[k]['vs_rm3'])})" for k in keys), flush=True)
    (registry.RESULTS / "T3").mkdir(exist_ok=True)
    (registry.RESULTS / "T3" / f"feedback_dev_T{a.T}_lam{a.lam}.json").write_text(json.dumps(out, indent=1, default=float))

if __name__ == "__main__":
    main()
