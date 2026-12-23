"""S7 second loop, round 3 (offline only, no reader call): chunk-level evidence classifier on dev.
Candidates: S2b's top 30 chunks per question. Label: chunk is a gold evidence chunk (dev only, training and diagnostics).
Feature sets (both share the base: log rank, number of distinct question content terms in the chunk):
  memory: links to question-matched records (count), links to an S2b hop record (0/1), shares a linked record with the rank-1 chunk (0/1)
  string: capitalised spans of the question found in the chunk (count), capitalised spans shared with the rank-1 chunk (count)
Logistic regression, 7-fold cross-validation grouped by document (14 dev documents). Measures: out-of-fold AUC; packed by
predicted probability to 1,500 and 3,000 tokens against rank truncation at the same length: answer string kept, all
evidence in context, non-gold share of words. Reader-run gate (fixed before the run, loop2.md): memory AUC >= string AUC
+ 0.03, and at 1.5K answer kept >= rank truncation + 5 points, and non-gold share <= truncation - 10 points."""
import json, math, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "S2/scripts"))
sys.argv_orig = list(sys.argv); sys.argv = sys.argv[:1]
import s7
import c5_common as cc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from v2 import registry
from v2.scorer import tokenize
from v2.hop import build_graph, expansions, form_tokens, usable

PB = json.loads((registry.RESULTS / "S2/primary_S2b.json").read_text())["setting"]; OWN = ("alias_of_pivot", "named_in_pivot_desc")
CAP = re.compile(r"\b([A-Z][\w'-]+(?:\s+(?:of|the|de|and)?\s*[A-Z][\w'-]+)*)")
K = 30

def caps(t):
    return {m.group(1).lower() for m in CAP.finditer(t) if len(m.group(1)) > 2}

def main():
    strict = "--strict" in sys.argv_orig
    docs, qs, gold, rk = s7.load("dev"); P = s7.Packer(s7.tok()); G = {}
    norm = lambda t: " " + " ".join(cc.normalize_answer(t).split()) + " "
    rows, meta = [], []
    for q in qs:
        d = docs[q["doc_id"]]; ids, pos, text = s7.order_of(d); ev = set(s7.evidence(q))
        if q["doc_id"] not in G: G[q["doc_id"]] = build_graph(d)
        qt = set(tokenize(q["question"])) - s7.STOP
        qrec = {n for n, r in d["records"].items() if any(set(f) & qt for f in [form_tokens(n)] + [form_tokens(a) for a, _ in r.get("aliases", [])] if usable(f))}
        hrec = {e.get("record") for e in expansions(G[q["doc_id"]], q["question"], max_names=PB["n"], max_reach=PB["R"], kinds=OWN)} - {None}
        cand = [c for c in rk["s2b"][q["query_id"]] if c in pos][:K]
        r1 = set(d["links"].get(cand[0], [])); qc = caps(q["question"]); c1 = caps(text[cand[0]])
        bpos = {c: j for j, c in enumerate(rk["bm25"][q["query_id"]][:200])}
        for i, c in enumerate(cand):
            L = set(d["links"].get(c, [])); ct = set(tokenize(text[c])); cc_ = caps(text[c])
            base = [math.log(bpos.get(c, 200) + 1), len(ct & qt)] if strict else [math.log(i + 1), len(ct & qt)]
            mem = [len(L & qrec), float(bool(L & hrec)), float(bool(i > 0 and L & r1))]
            st = [len(qc & cc_) + sum(1 for s in qc if s in text[c].lower()), float(i > 0) * len(c1 & cc_)]
            rows.append((base, mem, st, float(c in ev))); meta.append((q["query_id"], q["doc_id"], c, i))
    y = np.array([r[3] for r in rows]); grp = [m[1] for m in meta]
    X = {"base": np.array([r[0] for r in rows]), "memory": np.array([r[0] + r[1] for r in rows]), "string": np.array([r[0] + r[2] for r in rows]),
         "both": np.array([r[0] + r[1] + r[2] for r in rows])}
    oof = {}; nf = len(set(grp)) if strict else 7
    for k, x in X.items():
        p = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=nf).split(x, y, grp):
            m = LogisticRegression(max_iter=2000).fit(x[tr], y[tr]); p[te] = m.predict_proba(x[te])[:, 1]
        oof[k] = p
    res = {"n_questions": len(qs), "n_candidates": len(y), "positives": int(y.sum()), "auc": {k: round(roc_auc_score(y, p), 4) for k, p in oof.items()}}
    res["auc"]["rank_only"] = round(roc_auc_score(y, -np.array([m[3] for m in meta])), 4)
    print("AUC", res["auc"], flush=True)
    if strict:
        qid = np.array([m[0] for m in meta]); uq = sorted(set(qid)); idx = {u: np.where(qid == u)[0] for u in uq}
        rng = np.random.default_rng(42); diffs = []
        for _ in range(2000):
            sel = np.concatenate([idx[uq[j]] for j in rng.integers(0, len(uq), len(uq))])
            if y[sel].min() == y[sel].max(): continue
            diffs.append(roc_auc_score(y[sel], oof["both"][sel]) - roc_auc_score(y[sel], oof["string"][sel]))
        res["auc_both_minus_string"] = {"diff": round(res["auc"]["both"] - res["auc"]["string"], 4), "lo": round(float(np.percentile(diffs, 2.5)), 4), "hi": round(float(np.percentile(diffs, 97.5)), 4)}
        print("AUC string+memory - string", res["auc_both_minus_string"], flush=True)
    byq = {}
    for j, (qid, did, c, i) in enumerate(meta): byq.setdefault(qid, []).append(j)
    pack = {}
    for budget in (1500, 3000):
        for k in ("rank", "memory", "string", "both"):
            ans, cov, ng, tok = [], [], [], []
            for q in qs:
                d = docs[q["doc_id"]]; text = s7.order_of(d)[2]; ev = set(s7.evidence(q)); js = byq[q["query_id"]]
                order = sorted(js, key=lambda j: (meta[j][3] if k == "rank" else -oof[k][j], meta[j][3]))
                used, inctx = 0, []
                for j in order:
                    c = meta[j][2]; n = P.n(text[c])
                    if used + n > budget: continue
                    inctx.append(c); used += n
                t = " ".join(text[c] for c in inctx); g = [norm(x) for x in gold[q["query_id"]] if x.strip()]
                ans.append(any(x in norm(t) for x in g)); cov.append(bool(ev) and ev <= set(inctx)); tok.append(used)
                ng.append(1 - sum(len(text[c].split()) for c in inctx if c in ev) / max(1, len(t.split())))
            pack[f"{k}_{budget}"] = {"answer_kept": round(100 * np.mean(ans), 1), "all_evidence": round(100 * np.mean(cov), 1), "non_gold_share": round(100 * np.mean(ng), 1), "tokens": round(float(np.mean(tok)))}
            print(f"{k:7s} {budget}: {pack[f'{k}_{budget}']}", flush=True)
    res["pack"] = pack
    if strict:
        b, r = pack["both_1500"], pack["rank_1500"]
        res["gate"] = {"auc_lo_above_0": bool(res["auc_both_minus_string"]["lo"] > 0), "full_chain_both_minus_rank_1500": round(b["all_evidence"] - r["all_evidence"], 1)}
        res["gate"]["pass"] = bool(res["gate"]["auc_lo_above_0"] and res["gate"]["full_chain_both_minus_rank_1500"] >= 5)
        print("STRICT GATE", res["gate"], flush=True)
        (registry.RESULTS / "S7" / "cls_gate_strict_dev.json").write_text(json.dumps(res, indent=1)); return
    m, s, r = pack["memory_1500"], pack["string_1500"], pack["rank_1500"]
    res["gate"] = {"auc_memory_minus_string": round(res["auc"]["memory"] - res["auc"]["string"], 4),
                   "answer_kept_memory_minus_rank_1500": round(m["answer_kept"] - r["answer_kept"], 1),
                   "non_gold_share_memory_minus_rank_1500": round(m["non_gold_share"] - r["non_gold_share"], 1)}
    res["gate"]["pass"] = bool(res["gate"]["auc_memory_minus_string"] >= 0.03 and res["gate"]["answer_kept_memory_minus_rank_1500"] >= 5 and res["gate"]["non_gold_share_memory_minus_rank_1500"] <= -10)
    print("GATE", res["gate"], flush=True)
    (registry.RESULTS / "S7" / "cls_gate_dev.json").write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
