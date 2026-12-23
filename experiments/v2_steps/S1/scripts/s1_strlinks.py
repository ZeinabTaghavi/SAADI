"""S1 + string links (rule in results/v2_steps/S1/primary_S1s.json): link each chunk to every record whose usable name or
alias form occurs in its text (all tokens present); frozen view: only forms known at the chunk's step; forms in more
than 5% of the document's chunks skipped. Scoring = S1 (primary.json). --part dev | test (test needs the keep rule on dev)."""
import argparse, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "S2/scripts"))
from s2 import s1_setting
from v2 import registry, state, evalx, runs, metrics as M
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize
from v2.hop import form_tokens, usable

W1, SPEC = s1_setting(); F = active_fields(W1); IDF = ("text",); FREQ = 0.05
DATASETS = ("musique_32k", "qasper_64k", "novelhopqa", "loogle")

def aug_links(d, view):
    chunks = d["chunks"]; n = len(chunks); step = [int(c["step"]) for c in chunks]
    inv = defaultdict(set)
    for i, c in enumerate(chunks):
        for t in set(tokenize(c["text"])): inv[t].add(i)
    links = {c["id"]: list(d["links"].get(c["id"], [])) for c in chunks}; added = 0
    for name, r in d["records"].items():
        forms = [(form_tokens(name), int(r.get("name_step", -1)))] + [(form_tokens(a), int(s)) for a, s in r.get("aliases", [])]
        best = {}
        for ft, st in forms:
            if usable(ft): best[ft] = min(st, best.get(ft, 10 ** 9))
        hit = {}
        for ft, st in best.items():
            sets = [inv.get(t, set()) for t in ft]
            cs = set.intersection(*sets) if sets else set()
            if not cs or len(cs) > FREQ * n: continue
            for i in cs: hit[i] = min(st, hit.get(i, 10 ** 9))
        for i, st in hit.items():
            if view == "frozen" and st > step[i]: continue
            cid = chunks[i]["id"]
            if name not in links[cid]: links[cid].append(name); added += 1
    return links, added

def job(args):
    ds, doc_id, qs = args
    d = state.load_documents(ds, [doc_id])[doc_id]; out = defaultdict(dict); stats = {}
    for view in ("live", "frozen"):
        L, added = aug_links(d, view); stats[view] = added
        for tag, lk in (("base", None), ("str", L)):
            idx = DocIndex(d, records=view, desc_mode=SPEC["desc_mode"], links_override=lk)
            for q in qs:
                out[f"{tag}_{view}"][q["query_id"]] = [idx.chunk_ids[i] for i in rank(idx.components(query_terms(q["question"]), F, IDF).chunk_scores(W1), 200)]
    stats["links"] = sum(len(v) for v in d["links"].values())
    return dict(out), stats

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="dev"); a = ap.parse_args()
    if a.part == "test":
        dv = json.loads((registry.RESULTS / "S1/strlinks_dev.json").read_text())
        assert dv["keep"], "keep rule failed on dev: no test print"
    res = {}
    for ds in DATASETS:
        qs = M.select(ds, a.part); by = defaultdict(list)
        for q in qs: by[q["doc_id"]].append(q)
        R = defaultdict(dict); added = {"live": 0, "frozen": 0, "links": 0}
        with ProcessPoolExecutor(int(registry.os.environ.get("V2_WORKERS", "12"))) as ex:
            for o, st in ex.map(job, [(ds, d, l) for d, l in sorted(by.items())]):
                for m, r in o.items(): R[m].update(r)
                for k in added: added[k] += st[k]
        docs = [q["doc_id"] for q in qs]; H = {m: [float(evalx.hit(q, R[m][q["query_id"]], 10)) for q in qs] for m in R}
        r = {"n": len(qs), "links_added": added, "hr": {m: round(100 * np.mean(v), 2) for m, v in H.items()}}
        for view in ("live", "frozen"):
            bs = evalx.cluster_bootstrap_diff(H[f"str_{view}"], H[f"base_{view}"], docs); r[f"diff_{view}"] = bs
        r["str_live_minus_frozen"] = evalx.cluster_bootstrap_diff(H["str_live"], H["str_frozen"], docs)
        res[ds] = r
        print(ds, a.part, "links", added["links"], "+live", added["live"], "+frozen", added["frozen"], "| HR@10", r["hr"],
              "| str - base live", evalx.fmt_diff(r["diff_live"]), "frozen", evalx.fmt_diff(r["diff_frozen"]), "| str live - frozen", evalx.fmt_diff(r["str_live_minus_frozen"]), flush=True)
        if a.part == "test":
            for m in ("str_live", "str_frozen"): runs.save_run("S1s", ds, m, R[m], {"settings": "primary_S1s.json"})
    if a.part == "dev":
        d = [res[ds]["diff_live"]["diff"] for ds in DATASETS]
        res["keep"] = bool(sum(x > 0 for x in d) >= 2 and min(d) >= -0.5)
        print("KEEP" if res["keep"] else "NOT KEPT", [round(x, 2) for x in d])
    (registry.RESULTS / "S1" / f"strlinks_{a.part}.json").write_text(json.dumps(res, indent=1, default=float))

if __name__ == "__main__":
    main()
