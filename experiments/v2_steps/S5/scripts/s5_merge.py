"""S5 merge test (CPU): what index-time identity merges do to retrieval on the 7 NovelHopQA dev books, S1 scoring.
Design fixed in results/v2_steps/S5/loop.md before any number. Arms: A0 no merge; A1 check v3 YES; A2 Qwen3.5-27B label S
(a label-defined bound); A3 all candidates; A4 placebo: as many D-labelled pairs as A2 has, matched on link counts.
Writes results/v2_steps/S5/merge_test.json. Arms whose inputs are missing are skipped."""
import json, random, sys
from collections import defaultdict
from copy import deepcopy
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "S2/scripts"))
from s2 import s1_setting
from v2 import registry, state, evalx, metrics as M
from v2.scorer import DocIndex, active_fields, query_terms, rank

OUT = registry.RESULTS / "S5"; CAP = 4
W1, SPEC = s1_setting(); F = active_fields(W1); IDF = ("text",)

def read(name, key):
    f = OUT / name
    return {json.loads(l)["pair_id"]: json.loads(l)[key] for l in f.open()} if f.exists() else None

def merged_docs(docs, pairs):
    """union-find per book (components capped at CAP records, pairs in id order); canonical = earliest first link"""
    out = {}
    for b, d in docs.items():
        step_of = {c["id"]: c["step"] for c in d["chunks"]}
        first = defaultdict(lambda: 10 ** 9)
        for cid, ns in d["links"].items():
            for n in ns: first[n] = min(first[n], step_of.get(cid, 10 ** 9))
        par = {n: n for n in d["records"]}; size = {n: 1 for n in d["records"]}
        def find(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for p in sorted((p for p in pairs if p["book"] == b), key=lambda p: p["pair_id"]):
            if p["x"] not in par or p["y"] not in par: continue
            a, c = find(p["x"]), find(p["y"])
            if a == c or size[a] + size[c] > CAP: continue
            if (first[a], a) > (first[c], c): a, c = c, a
            par[c] = a; size[a] += size[c]
        nd = deepcopy(d); R = nd["records"]
        canon = {n: find(n) for n in R}
        for n, cn in canon.items():
            if n == cn: continue
            r, rc = R[n], R[cn]
            rc.setdefault("aliases", []).append([n, r.get("name_step", -1)])
            rc["aliases"] += r.get("aliases", [])
            rc["descs"] = sorted(rc.get("descs", []) + r.get("descs", []), key=lambda x: int(x[1]))
        for n, cn in canon.items():
            if n != cn: del R[n]
        nd["links"] = {cid: list(dict.fromkeys(canon.get(n, n) for n in ns)) for cid, ns in d["links"].items()}
        out[b] = nd
    return out

def score(docs, qs):
    hit, gr = {}, {}
    for b, d in docs.items():
        idx = DocIndex(d, records="live", desc_mode=SPEC["desc_mode"])
        for q in (q for q in qs if q["doc_id"] == b):
            r = [idx.chunk_ids[i] for i in rank(idx.components(query_terms(q["question"]), F, IDF).chunk_scores(W1), 200)]
            hit[q["query_id"]] = float(evalx.hit(q, r, 10)); gr[q["query_id"]] = evalx.gold_rank(q, r)
    return hit, gr

def signflip_p(d, n=10000, seed=42):
    d = np.asarray(d, float); obs = d.mean()
    if not d.any(): return 1.0
    s = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, d.size))
    return float((np.abs((s * d).mean(1)) >= abs(obs) - 1e-12).mean())  # two-sided

def main():
    split = json.loads((registry.RESULTS / "splits/novelhopqa.json").read_text())
    docs = state.load_documents("novelhopqa", split["dev"])
    pairs = [json.loads(l) for l in (OUT / "dev_pairs.jsonl").open()]
    qs = M.select("novelhopqa", "dev"); touched = set(json.loads((OUT / "dev_touched.json").read_text())["touched"])
    chk = read("check_answers_v3_dev.jsonl", "answer"); lab = read("labels_provisional_dev.jsonl", "label")
    arms = {"A0": [], "A3": pairs}
    if chk: arms["A1"] = [p for p in pairs if chk.get(p["pair_id"]) == "YES"]
    if lab:
        arms["A2"] = [p for p in pairs if lab.get(p["pair_id"]) == "S"]
        # placebo: as many D-labelled pairs as A2, nearest in summed link count (seed 42)
        nl = {b: defaultdict(int) for b in docs}
        for b, d in docs.items():
            for ns in d["links"].values():
                for n in ns: nl[b][n] += 1
        L = lambda p: nl[p["book"]][p["x"]] + nl[p["book"]][p["y"]]
        pool = [p for p in pairs if lab.get(p["pair_id"]) == "D"]; random.Random(42).shuffle(pool); used = set(); a4 = []
        for p in sorted(arms["A2"], key=lambda p: p["pair_id"]):
            cand = [q for q in pool if q["pair_id"] not in used and q["book"] == p["book"]] or [q for q in pool if q["pair_id"] not in used]
            if not cand: break
            best = min(cand, key=lambda q: abs(L(q) - L(p))); used.add(best["pair_id"]); a4.append(best)
        arms["A4"] = a4
    res = {"n_pairs": len(pairs), "arm_pairs": {k: len(v) for k, v in arms.items()}, "n_touched": len(touched), "questions": len(qs)}
    H, G = {}, {}
    for k, v in arms.items():
        md = merged_docs(docs, v); H[k], G[k] = score(md, qs)
        res.setdefault("records_after", {})[k] = sum(len(d["records"]) for d in md.values())
        print(k, "pairs", len(v), "records", res["records_after"][k], "HR@10 all", round(100 * np.mean(list(H[k].values())), 2), flush=True)
    for sub, ids in (("touched", [q for q in qs if q["query_id"] in touched]), ("all", qs)):
        res[sub] = {"hr": {k: round(100 * np.mean([H[k][q["query_id"]] for q in ids]), 2) for k in H}}
        for a, b in (("A1", "A0"), ("A2", "A0"), ("A3", "A0"), ("A4", "A0"), ("A2", "A4")):
            if a in H and b in H:
                x = [H[a][q["query_id"]] for q in ids]; y = [H[b][q["query_id"]] for q in ids]
                bs = evalx.cluster_bootstrap_diff(x, y, [q["doc_id"] for q in ids])
                gshift = float(np.mean([np.log(G[b][q["query_id"]]) - np.log(G[a][q["query_id"]]) for q in ids]))
                res[sub][f"{a}-{b}"] = {"diff": bs["diff"], "boot_lo": bs["lo"], "boot_hi": bs["hi"], "signflip_p": signflip_p(np.array(x) - np.array(y)),
                                        "n10": int(sum(u > v for u, v in zip(x, y))), "n01": int(sum(u < v for u, v in zip(x, y))), "mean_log_rank_gain": round(gshift, 4)}
                print(sub, f"{a}-{b}", evalx.fmt_diff(bs), "signflip p", round(res[sub][f'{a}-{b}']["signflip_p"], 3), "+/-", res[sub][f"{a}-{b}"]["n10"], res[sub][f"{a}-{b}"]["n01"], "log-rank gain", round(gshift, 3), flush=True)
    (OUT / "merge_test.json").write_text(json.dumps(res, indent=1, default=float))

if __name__ == "__main__":
    main()
