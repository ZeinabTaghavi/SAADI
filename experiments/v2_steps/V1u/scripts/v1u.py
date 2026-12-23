"""V1u (rule: results/v2_steps/V1u/primary_V1u.json): re-parse the stored v1 replies without the 5-entity cap.
  validate --ds X [--n 2]   cap 5 must reproduce the stored v1 state on the first n documents of each split
  extract  --ds X           write state v1u_<ds> (all documents; same queries and CR contexts as the v1 state)"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "S6/scripts"))
from s6_reparse import patched, fold_case
from v2 import registry, state

N_UNCAPPED = 1000

def build(ds, doc_id, n):
    cr = state.load_cr_contexts(registry.cr_contexts(ds)).get(doc_id, {})
    with patched(n):
        w = state.extract_document(registry.real_index_json(ds), doc_id, verify=False, cr=cr)
    return fold_case(w)

def _cmp(args):
    ds, d = args
    w = build(ds, d, 5); ref = state.load_documents(ds, [d])[d]
    same_rec = set(w["records"]) == set(ref["records"])
    rec_diff = sum(1 for n in ref["records"] if n in w["records"] and (sorted(map(tuple, w["records"][n]["aliases"])) != sorted(map(tuple, ref["records"][n]["aliases"])) or sorted(map(tuple, w["records"][n]["descs"])) != sorted(map(tuple, ref["records"][n]["descs"]))))
    link_diff = sum(1 for c in ref["links"] if sorted(ref["links"][c]) != sorted(w["links"].get(c, [])))
    return d, same_rec, len(ref["records"]), len(w["records"]), rec_diff, link_diff

def _ext(args):
    ds, d = args
    w = build(ds, d, N_UNCAPPED); state.save_document(f"v1u_{ds}", w)
    return d, len(w["records"]), sum(len(v) for v in w["links"].values())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["validate", "extract"]); ap.add_argument("--ds", required=True); ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args(); W = int(registry.os.environ.get("V2_WORKERS", "12"))
    qs = state.load_queries(a.ds)
    if a.cmd == "validate":
        sp = json.loads((registry.RESULTS / "splits" / f"{a.ds}.json").read_text())
        docs = sp["dev"][: a.n] + sp["test"][: a.n]
        with ProcessPoolExecutor(min(W, len(docs))) as ex:
            res = list(ex.map(_cmp, [(a.ds, d) for d in docs]))
        for r in res: print(a.ds, "validate cap 5:", r[0], "same record names", r[1], "records", r[2], r[3], "records with other aliases/descs", r[4], "chunks with other links", r[5], flush=True)
        ok = all(r[1] and r[4] == 0 and r[5] == 0 for r in res)
        (registry.RESULTS / "V1u" / f"validate_{a.ds}.json").write_text(json.dumps({"ok": ok, "docs": res}, indent=1)); print(a.ds, "VALIDATION", "PASS" if ok else "DIFFERENT")
    else:
        docs = sorted({q["doc_id"] for q in qs}); state.save_queries(f"v1u_{a.ds}", qs)
        with ProcessPoolExecutor(W) as ex:
            res = list(ex.map(_ext, [(a.ds, d) for d in docs]))
        ref = state.load_documents(a.ds, docs)
        st = {"docs": len(res), "records": sum(r[1] for r in res), "links": sum(r[2] for r in res),
              "v1_records": sum(len(ref[d]["records"]) for d in docs), "v1_links": sum(sum(len(v) for v in ref[d]["links"].values()) for d in docs)}
        (registry.RESULTS / "V1u" / f"extract_{a.ds}.json").write_text(json.dumps(st, indent=1)); print(a.ds, "extract", st, flush=True)

if __name__ == "__main__":
    main()
