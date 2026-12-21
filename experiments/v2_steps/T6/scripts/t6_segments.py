"""Target 6 diagnostic: NovelHopQA books longer than CR's window (262K tokens, the indexing model's limit). The saved CR run
split 7 of 16 books into 2-3 segments; a chunk's CR context saw only its segment. Subsets are fixed from the CR run and
the gold labels only (never from outcomes):
  seg_cross:  the question's gold chunks lie in two or more CR segments
  seg_within: segmented book, all gold chunks in one segment
  unseg:      book fits CR's window
--part dev scores the subsets; --part test only counts them unless primary_T6_seg.json exists."""
import argparse, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "experiments/v2_steps/T6/scripts")
from t6_fusion import job
from v2 import registry, metrics as M, evalx, runs

def segments():
    seg = {}
    with open("outputs/rebuttal/C1_contextual_retrieval/novelhopqa/contexts.jsonl") as f:
        for line in f:
            r = json.loads(line); seg[r["chunk_id"]] = (r["segment"], r["n_segments"])
    return seg

def subset(q, seg):
    gold = set(q["gold"]) | {c for grp in q["groups"] for c in grp}
    g = [seg[c] for c in gold if c in seg]
    if not g or g[0][1] == 1:
        return "unseg"
    return "seg_cross" if len({s for s, _ in g}) > 1 else "seg_within"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="dev"); a = ap.parse_args()
    seg = segments(); qs = M.select("novelhopqa", a.part)
    sub = {q["query_id"]: subset(q, seg) for q in qs}
    counts = {s: sum(v == s for v in sub.values()) for s in ("unseg", "seg_within", "seg_cross")}
    print(a.part, "subset sizes", counts, flush=True)
    out = {"counts": counts}
    if a.part == "test" and not (registry.RESULTS / "T6/primary_T6_seg.json").exists():
        (registry.RESULTS / "T6" / "segments_test_counts.json").write_text(json.dumps(out, indent=1)); return
    by = defaultdict(list)
    for q in qs: by[q["doc_id"]].append(q)
    merged = defaultdict(dict)
    for o in map(job, [("novelhopqa", d, l) for d, l in sorted(by.items())]):
        for m, r in o.items(): merged[m].update(r)
    for s in counts:
        qq = [q for q in qs if sub[q["query_id"]] == s]
        if not qq: continue
        H = {m: [float(evalx.hit(q, merged[m][q["query_id"]], 10)) for q in qq] for m in ("cr", "cr_rm3", "s1_rm3", "bm25_rm3")}
        docs = [q["doc_id"] for q in qq]
        out[s] = {"n": len(qq), "hr": {m: round(100 * np.mean(h), 2) for m, h in H.items()},
                  "s1_rm3-cr_rm3": evalx.cluster_bootstrap_diff(H["s1_rm3"], H["cr_rm3"], docs),
                  "cr_rm3-bm25_rm3": evalx.cluster_bootstrap_diff(H["cr_rm3"], H["bm25_rm3"], docs)}
        print(a.part, s, out[s]["n"], out[s]["hr"], "| S1+RM3 - CR+RM3", evalx.fmt_diff(out[s]["s1_rm3-cr_rm3"]), "| CR+RM3 - BM25+RM3", evalx.fmt_diff(out[s]["cr_rm3-bm25_rm3"]), flush=True)
    (registry.RESULTS / "T6" / f"segments_{a.part}.json").write_text(json.dumps(out, indent=1, default=float))

if __name__ == "__main__":
    main()
