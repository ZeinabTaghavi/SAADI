"""Note leakage audit (S7): for each question, is a gold answer string in a note but in no chunk shown? Splits the
note gain by where the answer is. Same code for dev and test (dev was run from a scratch copy of this script).
Writes results/v2_steps/S7/note_audit_{part}.json."""
import argparse, gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s7
import c5_common as cc

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["dev", "test"]); a = ap.parse_args()
    sys.argv = ["x"]
    docs, qs, gold, rk = s7.load(a.part); P = s7.Packer(s7.tok())
    A = defaultdict(dict)
    for l in gzip.open(s7.CACHE / f"answers_{a.part}.jsonl.gz", "rt"):
        r = json.loads(l); A[r["condition"]][r["query_id"]] = r
    norm = lambda t: " " + " ".join(cc.normalize_answer(t).split()) + " "
    out = {}
    for nc, bc, sysn, note in (("s2b_note_3000", "s2b_nb_3000", "s2b", "mem"), ("cr_note_3000", "cr_nb_3000", "cr", "cr")):
        groups = defaultdict(list); nlen = []
        for q in qs:
            d = docs[q["doc_id"]]; text = s7.order_of(d)[2]
            units, _ = s7.pack(q, d, rk[sysn][q["query_id"]], 3000, "nb", P, note=note)
            notes = " ".join(u["text"][: len(u["text"]) - len(" ".join(text[x] for x in u["chunks"]))] for u in units)
            chunks = " ".join(text[x] for u in units for x in u["chunks"])
            base, _ = s7.pack(q, d, rk[sysn][q["query_id"]], 3000, "nb", P); base_t = " ".join(u["text"] for u in base)
            g = [norm(x) for x in gold[q["query_id"]] if x.strip()]
            in_note = any(x in norm(notes) for x in g); in_chunks = any(x in norm(chunks) for x in g); in_base = any(x in norm(base_t) for x in g)
            nlen.append(P.n(notes) if notes.strip() else 0)
            k = "answer in a note, not in any chunk shown" if in_note and not in_chunks else ("answer in a shown chunk" if in_chunks else "answer nowhere in context")
            groups[k].append(q["query_id"]); groups["all"].append(q["query_id"])
            groups["answer in the no-note context" if in_base else "answer not in the no-note context"].append(q["query_id"])
        print(a.part, nc, "vs", bc, "| note tokens per context", round(float(np.mean(nlen))))
        out.setdefault(nc, {})["note_tokens_per_context"] = round(float(np.mean(nlen)))
        for k, ids in groups.items():
            dd = [A[nc][i]["f1"] - A[bc][i]["f1"] for i in ids]
            print(f"   {k:42s} n {len(ids):3d}  F1 with note {100*np.mean([A[nc][i]['f1'] for i in ids]):5.1f}  without {100*np.mean([A[bc][i]['f1'] for i in ids]):5.1f}  diff {100*np.mean(dd):+6.2f}")
            out[nc][k] = {"n": len(ids), "diff": round(100 * float(np.mean(dd)), 2)}
    (s7.OUT / f"note_audit_{a.part}.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
