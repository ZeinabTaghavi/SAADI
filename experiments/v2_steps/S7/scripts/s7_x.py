"""Score the exploratory S7 controls (dev_x / test_x, added after the dev results, not in primary_S7.json):
placebo note (random records, s2b_rnote_3000) and question-matched CR note (cr_qnote_3000), against the main
conditions of the same split. Writes results/v2_steps/S7/scores_{part}.json."""
import argparse, gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from v2 import registry, evalx

CACHE = registry.CACHE / "S7"; OUT = registry.RESULTS / "S7"
PAIRS = [("s2b_rnote_3000", "s2b_nb_3000"), ("s2b_note_3000", "s2b_rnote_3000"),
         ("cr_qnote_3000", "cr_nb_3000"), ("s2b_note_3000", "cr_qnote_3000"),
         ("s2b_note_3000", "s2b_nb_3000"), ("cr_note_3000", "cr_nb_3000")]

def load(part):
    A = defaultdict(dict)
    for l in gzip.open(CACHE / f"answers_{part}.jsonl.gz", "rt"):
        r = json.loads(l); A[r["condition"]][r["query_id"]] = r
    return A

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["dev_x", "test_x"]); a = ap.parse_args()
    A = load(a.part[:-2]); A.update(load(a.part)); qids = sorted(A["s2b_rnote_3000"])
    assert set(qids) == set(A["s2b_nb_3000"]), "question sets differ"
    doc = [A["s2b_nb_3000"][i]["doc_id"] for i in qids]; res = {"part": a.part, "n": len(qids), "f1": {}, "diff": {}}
    for c in sorted({x for p in PAIRS for x in p}):
        res["f1"][c] = round(100 * np.mean([A[c][i]["f1"] for i in qids]), 2)
    for x, y in PAIRS:
        bs = evalx.cluster_bootstrap_diff([A[x][i]["f1"] for i in qids], [A[y][i]["f1"] for i in qids], doc)
        res["diff"][f"{x} - {y}"] = bs; print(f"{a.part} {x:15s} - {y:15s} {evalx.fmt_diff(bs)}", flush=True)
    print(a.part, "F1", res["f1"])
    (OUT / f"scores_{a.part}.json").write_text(json.dumps(res, indent=1, default=float))

if __name__ == "__main__":
    main()
