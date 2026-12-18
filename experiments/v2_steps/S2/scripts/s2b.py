#!/usr/bin/env python3
"""S2b: a gated hop (query time, no rebuild, no LLM).

Problem: on real data the hop adds 5 to 8 names per query, most of them neighbours of main
         characters; it is neutral on S1 and, on MuSiQue-32K's bridge list, live falls below frozen.
Idea:    add names only from pivots whose record links to few chunks (max_reach R), cap the names
         (n), optionally only the pivot's own other forms and names inside its descriptions (kinds).
Test:    dev grid; the S2 rule (beat BM25 + RM3 on MuSiQue-32K dev, interval above zero) plus: never
         more than 0.5 below S1 on any dev dataset, and above S2 on mean dev HR@10.
Subcommands: grid --state S | select | apply --state S
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2 import s1_setting  # noqa: E402

from v2 import evalx, metrics as M, registry, runs, splits, state
from v2.hop import build_graph, expanded_terms, expansions
from v2.registry import PROBE_STATES, REAL_DATASETS, RESULTS
from v2.scorer import DocIndex, active_fields, rank

STEP = "S2b"
OUT = RESULTS / "S2"
PRIMARY = OUT / "primary_S2b.json"
WORKERS = int(os.environ.get("V2_WORKERS", "10"))
KINDS = {"all": None, "own": ("alias_of_pivot", "named_in_pivot_desc")}
GRID = [{"lam": l, "R": R, "n": n, "kinds": k} for l, R, n, k in itertools.product((0.25, 0.5, 1.0), (2, 5, 20, 0), (2, 4, 8), ("all", "own"))]  # R=0: no gate


def skey(p):
    return f"lam={p['lam']:g},R={p['R']},n={p['n']},kinds={p['kinds']}"


def log(m):
    print(f"[S2b {time.strftime('%H:%M:%S')}] {m}", flush=True)


def _job(args):
    st, doc_id, qlist, mode, plist, records = args
    w1, spec = s1_setting()
    doc = state.read_state(registry.state_dir(st) / f"{doc_id}.json.gz")
    g = build_graph(doc)
    idf_fields = ("text",) if spec["idf"] == "text" else None
    fields = active_fields(w1)
    out: dict = {}
    for rec in records:
        idx = DocIndex(doc, records=rec, desc_mode=spec["desc_mode"])
        steps = np.array([doc["chunks"][i]["step"] for i in idx.pair_chunk])
        for q in qlist:
            for p in plist:
                exps = expansions(g, q["question"], max_names=p["n"], max_reach=p["R"] or None, kinds=KINDS[p["kinds"]])
                qt, avail = expanded_terms(q["question"], exps, p["lam"])
                comp = idx.components(qt, fields, idf_fields)
                mask = None
                if rec == "frozen" and avail:
                    av = np.array([avail.get(t, -10**9) for t in comp.terms])
                    mask = (av[None, :] <= steps[:, None]).astype(float)
                ranked = [idx.chunk_ids[i] for i in rank(comp.chunk_scores(w1, term_mask=mask))]
                m = f"s2b_{rec}"
                if mode == "grid":
                    out.setdefault(m, {}).setdefault(skey(p), {})[q["query_id"]] = evalx.gold_rank(q, ranked)
                else:
                    out.setdefault(m, {})[q["query_id"]] = ranked[:200]
    return out


def _by_doc(qs):
    o = {}
    for q in qs:
        o.setdefault(q["doc_id"], []).append(q)
    return o


def cmd_grid(a):
    parts = splits.doc_partition(a.state)
    qs = [q for q in state.load_queries(a.state) if evalx.eligible(q) and parts.get(q["doc_id"]) == "dev"]
    merged = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_job, [(a.state, d, l, "grid", GRID, ("live",)) for d, l in sorted(_by_doc(qs).items())]):
            for k, r in out["s2b_live"].items():
                merged.setdefault(k, {}).update(r)
    (registry.runs_dir(STEP) / f"{a.state}__dev_grid.json").write_text(json.dumps(merged))
    log(f"grid {a.state}: {len(qs)} dev queries, {len(GRID)} settings")
    return 0


def cmd_select(_a):
    grids = {ds: json.loads((registry.runs_dir(STEP) / f"{ds}__dev_grid.json").read_text()) for ds in REAL_DATASETS}
    s1m = json.loads((RESULTS / "primary.json").read_text())["s1_method"]
    s1dev = {ds: M.summary("S1", ds, s1m, M.select(ds, "dev"))["hr10"] for ds in REAL_DATASETS}
    s2dev = json.loads((OUT / "primary_S2.json").read_text())["dev_per_dataset_hr10"]["s2_s1_hop_live"]
    rows = []
    for p in GRID:
        hr = {ds: 100 * float(np.mean([r <= 10 for r in grids[ds][skey(p)].values()])) for ds in REAL_DATASETS}
        mrr = float(np.mean([np.mean([1 / r if r <= 10 else 0 for r in grids[ds][skey(p)].values()]) for ds in REAL_DATASETS]))
        rows.append({"setting": p, "hr10": hr, "mean": float(np.mean(list(hr.values()))), "mrr": mrr})
    rows.sort(key=lambda r: (-round(r["mean"], 9), -round(r["mrr"], 9), skey(r["setting"])))
    best = rows[0]
    dev_mq = M.select("musique_32k", "dev")
    hop = grids["musique_32k"][skey(best["setting"])]
    rm3 = json.loads((registry.runs_dir("S2") / "musique_32k__dev_grid.json").read_text())["ranks"]["rm3_text"]
    rm3k = ",".join(f"{k}={v:g}" for k, v in sorted(json.loads((OUT / "primary_S2.json").read_text())["settings"]["rm3_text"].items()))
    vs_rm3 = evalx.cluster_bootstrap_diff([float(hop[q["query_id"]] <= 10) for q in dev_mq], [float(rm3[rm3k][q["query_id"]] <= 10) for q in dev_mq], [q["doc_id"] for q in dev_mq])
    vs_s1 = {ds: best["hr10"][ds] - s1dev[ds] for ds in REAL_DATASETS}
    keep = bool(vs_rm3["lo"] > 0 and min(vs_s1.values()) >= -0.5 and best["mean"] > float(np.mean(list(s2dev.values()))))
    primary = {"step": "S2b gated hop", "setting": best["setting"], "dev_hr10": best["hr10"], "dev_mean": best["mean"], "s1_dev": s1dev, "s2_dev": s2dev,
               "vs_s1_dev": vs_s1, "vs_rm3_musique_dev": vs_rm3, "keep": keep, "top5": [(skey(r["setting"]), round(r["mean"], 2)) for r in rows[:5]],
               "rule": "max mean dev HR@10 over the grid (ties MRR@10); keep: beats BM25 + RM3 on MuSiQue-32K dev (interval above zero), never more than 0.5 below S1 on dev, mean dev above S2"}
    if PRIMARY.exists():
        if json.loads(PRIMARY.read_text())["setting"] != best["setting"]:
            raise SystemExit("rerun selects a different S2b setting than the hashed file")
        log("primary_S2b.json exists and is reproduced")
        return 0
    PRIMARY.write_text(json.dumps(primary, indent=1))
    (OUT / "primary_S2b.json.sha256").write_text(f"{runs.sha256_file(PRIMARY)}  primary_S2b.json\n")
    log(f"best {skey(best['setting'])}: dev " + " ".join(f"{best['hr10'][d]:.1f}" for d in REAL_DATASETS) + f" mean {best['mean']:.2f} (S2 {np.mean(list(s2dev.values())):.2f}, S1 {np.mean(list(s1dev.values())):.2f}); vs S1 {({d: round(v, 2) for d, v in vs_s1.items()})}; keep={keep}")
    log(f"top 5: {primary['top5']}")
    return 0


def cmd_apply(a):
    want = (OUT / "primary_S2b.json.sha256").read_text().split()[0]
    assert runs.sha256_file(PRIMARY) == want, "primary_S2b.json changed"
    p = json.loads(PRIMARY.read_text())["setting"]
    qs = [q for q in state.load_queries(a.state) if evalx.eligible(q)]
    merged: dict = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_job, [(a.state, d, l, "apply", [p], ("live", "frozen")) for d, l in sorted(_by_doc(qs).items())]):
            for m, r in out.items():
                merged.setdefault(m, {}).update(r)
    for m, r in merged.items():
        runs.save_run(STEP, a.state, m, r, {"setting": p, "primary_S2b_sha256": want})
    log(f"apply {a.state}: {len(qs)} queries")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("grid"); x.add_argument("--state", required=True, choices=list(REAL_DATASETS))
    sub.add_parser("select")
    x = sub.add_parser("apply"); x.add_argument("--state", required=True, choices=[*REAL_DATASETS, *PROBE_STATES])
    a = ap.parse_args(argv)
    return {"grid": cmd_grid, "select": cmd_select, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
