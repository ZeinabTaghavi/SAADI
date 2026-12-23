"""S6 scoring: S1 (live and frozen) and S2b on the window-500 state against the same scoring on the v1 state
(tied 100). --part check: the free check on 2 dev documents per dataset (gate below); --part test: the test split
(printed once). Gate (fixed before the check build): mapping located every window (misses <= 2%), and S1 on the check
questions is no more than 5 points below S1 on the v1 state (the plan's keep rule is 3 points on test; 5 allows for
the 165 check questions)."""
import argparse, json, sys
import numpy as np
sys.path.insert(0, "experiments/v2_steps/S2/scripts")
from s2 import s1_setting, rm3_terms
from v2 import registry, state, evalx, runs
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize
from v2.hop import build_graph, expansions, expanded_terms

W1, SPEC = s1_setting(); F = active_fields(W1); IDF = ("text",)
PB = json.loads((registry.RESULTS / "S2/primary_S2b.json").read_text())["setting"]
RM = json.loads((registry.RESULTS / "S2/primary_S2.json").read_text())["settings"]["rm3_s1"]
OWN = ("alias_of_pivot", "named_in_pivot_desc")

def score(st, qs, keep=None):
    """hits per method; with keep (a dict), also the top-200 rankings per method and query."""
    docs = state.load_documents(st, sorted({q["doc_id"] for q in qs}))
    H = {k: [] for k in ("s1_live", "s1_frozen", "s2b_live", "s1_rm3")}
    def put(k, q, ids):
        H[k].append((q["query_id"], float(evalx.hit(q, ids, 10))))
        if keep is not None: keep.setdefault(k, {})[q["query_id"]] = ids[:200]
    for d, doc in docs.items():
        L = DocIndex(doc, records="live", desc_mode=SPEC["desc_mode"]); Fz = DocIndex(doc, records="frozen", desc_mode=SPEC["desc_mode"]); g = build_graph(doc)
        for q in [q for q in qs if q["doc_id"] == d]:
            qt = query_terms(q["question"])
            for k, idx, qq in (("s1_live", L, qt), ("s1_frozen", Fz, qt)):
                put(k, q, [idx.chunk_ids[i] for i in rank(idx.components(qq, F, IDF).chunk_scores(W1), 200)])
            qh, _ = expanded_terms(q["question"], expansions(g, q["question"], max_names=PB["n"], max_reach=PB["R"], kinds=OWN), PB["lam"])
            put("s2b_live", q, [L.chunk_ids[i] for i in rank(L.components(qh, F, IDF).chunk_scores(W1), 200)])
            s1 = L.components(qt, F, IDF).chunk_scores(W1); q4 = dict(qt)
            for t, v in rm3_terms(L, s1, set(tokenize(q["question"])), RM["fb"]): q4[t] = RM["lam"] * v
            put("s1_rm3", q, [L.chunk_ids[i] for i in rank(L.components(q4, F, IDF).chunk_scores(W1), 200)])
    return {k: dict(v) for k, v in H.items()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="check")
    ap.add_argument("--variant", default="s6", choices=["s6", "s6u"], help="s6u: stored replies re-parsed without the entity cap (primary_S6u.json)")
    a = ap.parse_args(); V = a.variant; prim = "primary_S6.json" if V == "s6" else "primary_S6u.json"
    out = {}
    for ds in ("musique_32k", "qasper_64k"):
        st = f"{V}_{ds}" + ("_check" if a.part == "check" else "")
        if not (registry.state_dir(st) / "queries.json.gz").exists():
            continue
        qs = [q for q in state.load_queries(st) if evalx.eligible(q)]
        if a.part == "test":
            assert (registry.RESULTS / "S6" / prim).exists(), f"hash {prim} first"
            want = {q["query_id"] for q in __import__("v2.metrics", fromlist=["select"]).select(ds, "test")}
            qs = [q for q in qs if q["query_id"] in want]
        keep = {}
        w = score(st, qs, keep); t = score(ds, qs)
        if a.part == "test":
            for k, rows in keep.items():
                runs.save_run("S6", ds, f"{V}_" + k, rows, {"state": st, "settings": prim})
        ids = [q["query_id"] for q in qs]; dd = [q["doc_id"] for q in qs]
        r = {"n": len(qs)}
        for k in w:
            a_ = [w[k][i] for i in ids]; b_ = [t[k][i] for i in ids]
            r[k] = {"w500": 100 * np.mean(a_), "tied100": 100 * np.mean(b_), "diff": evalx.cluster_bootstrap_diff(a_, b_, dd)}
        r["live_minus_frozen_w500"] = evalx.cluster_bootstrap_diff([w["s1_live"][i] for i in ids], [w["s1_frozen"][i] for i in ids], dd)
        ms = json.loads((registry.RESULTS / "S6" / f"map_stats_{st}.json").read_text())
        r["map"] = ms
        if a.part == "check":
            r["gate"] = {"locate_ok": bool(ms["window_locate_misses"] <= 0.02 * ms["windows"]), "s1_drop_ok": bool(r["s1_live"]["w500"] >= r["s1_live"]["tied100"] - 5.0)}
        out[ds] = r
        print(st, {k: (round(v["w500"], 1), round(v["tied100"], 1), evalx.fmt_diff(v["diff"])) for k, v in r.items() if isinstance(v, dict) and "w500" in v}, "| live-frozen w500", evalx.fmt_diff(r["live_minus_frozen_w500"]), "|", r.get("gate"), flush=True)
    (registry.RESULTS / "S6" / (f"scores_{a.part}.json" if V == "s6" else f"scores_{V}_{a.part}.json")).write_text(json.dumps(out, indent=1, default=float))
    if a.part == "check" and V == "s6":
        ok = bool(out) and all(all(v["gate"].values()) for v in out.values())
        (registry.RESULTS / "S6" / "gate.json").write_text(json.dumps({"pass": ok, "per_dataset": {k: v["gate"] for k, v in out.items()}}, indent=1))
        print("S6 GATE", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 3)

if __name__ == "__main__":
    main()
