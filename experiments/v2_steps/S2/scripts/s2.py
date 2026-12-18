#!/usr/bin/env python3
"""S2: one hop through the memory at query time (no rebuild, no LLM), on two bases, with RM3 controls.

Methods (one switch each):
  s2_s1_hop_live      S1 scoring (primary.json) + hop names at weight lambda                 (S2 on S1)
  s2_s1_hop_frozen    S1 scoring on frozen records + hop names, each chunk only gets the names
                      whose record fields existed at its step; own lambda                    (control)
  s2_s1_hop_frozen_lw same at the live lambda                                                (control)
  s2_v1_hop_live      v1 fusion (repository code) with the hop names appended to the query
                      string (v1's scorer takes a string, so the names enter at weight 1)    (S2 on v1)
  rm3_text            BM25 on chunk text + RM3 (8 terms, the hop's budget)                   (plan control)
  rm3_s1              S1 scoring + RM3 terms from the S1 first pass                          (same-base control)
Bases without the hop come from S0 (v1_live, bm25) and S1 (S1 method).
Subcommands: grid --state S | select | apply --state S | report.  Hashed file: results/v2_steps/S2/primary_S2.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v2 import evalx, registry, runs, splits, state
from v2.hop import MAX_NAMES, STOP, build_graph, expanded_terms, expansions
from v2.registry import PROBE_STATES, REAL_DATASETS, RESULTS
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize

STEP = "S2"
OUT = RESULTS / "S2"
PRIMARY = OUT / "primary_S2.json"
WORKERS = int(os.environ.get("V2_WORKERS", "10"))
DEPTH = 200
LAMBDAS = (0.25, 0.5, 1.0)
FB_DOCS = (5, 10)
RM3_TERMS = MAX_NAMES

GRIDS = {
    "s2_s1_hop_live": [{"lam": l} for l in LAMBDAS],
    "s2_s1_hop_frozen": [{"lam": l} for l in LAMBDAS],
    "s2_v1_hop_live": [{"lam": 1.0}],
    "rm3_text": [{"lam": l, "fb": f} for l in LAMBDAS for f in FB_DOCS],
    "rm3_s1": [{"lam": l, "fb": f} for l in LAMBDAS for f in FB_DOCS],
}


def skey(p: dict) -> str:
    return ",".join(f"{k}={v:g}" for k, v in sorted(p.items()))


def log(msg: str) -> None:
    print(f"[S2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def s1_setting() -> tuple[dict, dict]:
    pr = json.loads((RESULTS / "primary.json").read_text())
    m = pr["s1_method"]
    spec = pr["variants"][m]
    return pr["settings"][m], spec


def rm3_terms(idx: DocIndex, scores: np.ndarray, qtok: set[str], fb: int) -> list[tuple[str, float]]:
    top = rank(scores, fb)
    s = np.maximum(scores[top], 0)
    if s.sum() <= 0:
        return []
    w = s / s.sum()
    p: Counter = Counter()
    for wi, i in zip(w, top):
        tf = idx.ctf["text"][i]
        L = max(1, sum(tf.values()))
        for t, f in tf.items():
            if t in qtok or len(t) < 3 or t in STOP:
                continue
            p[t] += wi * f / L
    best = p.most_common(RM3_TERMS)
    if not best:
        return []
    mx = best[0][1]
    return [(t, v / mx) for t, v in best]


def _job(args):
    st, doc_id, qlist, mode, plan = args
    doc = state.read_state(registry.state_dir(st) / f"{doc_id}.json.gz")
    w1, spec = s1_setting()
    g = build_graph(doc)
    idx_live = DocIndex(doc, records="live", desc_mode=spec["desc_mode"])
    idx_frz = DocIndex(doc, records="frozen", desc_mode=spec["desc_mode"])
    idx_none = DocIndex(doc, records="none")
    idf_fields = ("text",) if spec["idf"] == "text" else None
    fields = active_fields(w1)
    step_of_pair = {}
    v1_doc = None
    out: dict = {}
    for q in qlist:
        exps = expansions(g, q["question"])
        qtok = set(tokenize(q["question"]))
        for method, plist in plan.items():
            res = out.setdefault(method, {})
            for p in plist:
                if method in ("s2_s1_hop_live", "s2_s1_hop_frozen", "s2_s1_hop_frozen_lw"):
                    qt, avail = expanded_terms(q["question"], exps, p["lam"])
                    idx = idx_live if method == "s2_s1_hop_live" else idx_frz
                    comp = idx.components(qt, fields, idf_fields)
                    mask = None
                    if idx is idx_frz and avail:
                        steps = np.array([doc["chunks"][i]["step"] for i in idx.pair_chunk])
                        av = np.array([avail.get(t, -10**9) for t in comp.terms])
                        mask = (av[None, :] <= steps[:, None]).astype(float)
                    s = comp.chunk_scores(w1, term_mask=mask)
                    ids = idx.chunk_ids
                elif method == "s2_v1_hop_live":
                    from v2.v1 import load_document_v1, v1_query

                    if v1_doc is None:
                        if st in REAL_DATASETS:
                            v1_doc = load_document_v1(registry.real_index_json(st), doc_id, verify=False)
                        else:
                            ps = PROBE_STATES[st]
                            v1_doc = load_document_v1(ps.index_json, doc_id, ledger_dir=ps.ledger_dir, verify=False)
                    qstr = q["question"] + " " + " ".join(" ".join(e["tokens"]) for e in exps)
                    ranked = v1_query(*v1_doc, qstr, depth=10**6)["rank"]["live"]
                    if mode == "grid":
                        res.setdefault(skey(p), {})[q["query_id"]] = evalx.gold_rank(q, ranked)
                    else:
                        res[q["query_id"]] = ranked[:DEPTH]
                    continue
                elif method == "rm3_text":
                    qt0 = query_terms(q["question"])
                    s0 = idx_none.components(qt0, ("text",)).chunk_scores({"text": 1.0})
                    qt = dict(qt0)
                    for t, v in rm3_terms(idx_none, s0, qtok, p["fb"]):
                        qt[t] = p["lam"] * v
                    s = idx_none.components(qt, ("text",)).chunk_scores({"text": 1.0})
                    ids = idx_none.chunk_ids
                elif method == "rm3_s1":
                    qt0 = query_terms(q["question"])
                    s0 = idx_live.components(qt0, fields, idf_fields).chunk_scores(w1)
                    qt = dict(qt0)
                    for t, v in rm3_terms(idx_live, s0, qtok, p["fb"]):
                        qt[t] = p["lam"] * v
                    s = idx_live.components(qt, fields, idf_fields).chunk_scores(w1)
                    ids = idx_live.chunk_ids
                else:
                    raise ValueError(method)
                ranked = [ids[i] for i in rank(s)]
                if mode == "grid":
                    res.setdefault(skey(p), {})[q["query_id"]] = evalx.gold_rank(q, ranked)
                else:
                    res[q["query_id"]] = ranked[:DEPTH]
        if mode == "apply":
            out.setdefault("_expansions", {})[q["query_id"]] = [{"name": " ".join(e["tokens"]), "kind": e["kind"], "avail": e["avail"], "pivot": e["pivot"]} for e in exps]
    return out


def _by_doc(qs):
    out: dict = {}
    for q in qs:
        out.setdefault(q["doc_id"], []).append(q)
    return out


def cmd_grid(a) -> int:
    st = a.state
    parts = splits.doc_partition(st)
    qs = [q for q in state.load_queries(st) if evalx.eligible(q) and parts.get(q["doc_id"]) == "dev"]
    t0 = time.time()
    merged: dict = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_job, [(st, d, ql, "grid", GRIDS) for d, ql in sorted(_by_doc(qs).items())]):
            for m, per in out.items():
                for k, r in per.items():
                    merged.setdefault(m, {}).setdefault(k, {}).update(r)
    (registry.runs_dir(STEP) / f"{st}__dev_grid.json").write_text(json.dumps({"state": st, "n": len(qs), "ranks": merged}))
    log(f"grid {st}: {len(qs)} dev queries in {time.time() - t0:.0f} s")
    return 0


def _dev(ranks):
    r = list(ranks.values())
    return 100.0 * float(np.mean([x <= 10 for x in r])), float(np.mean([1.0 / x if x <= 10 else 0.0 for x in r]))


def check_primary() -> dict:
    want = (OUT / "primary_S2.json.sha256").read_text().split()[0]
    if runs.sha256_file(PRIMARY) != want:
        raise SystemExit("primary_S2.json changed after hashing; refusing")
    return json.loads(PRIMARY.read_text())


def cmd_select(_a) -> int:
    grids = {ds: json.loads((registry.runs_dir(STEP) / f"{ds}__dev_grid.json").read_text())["ranks"] for ds in REAL_DATASETS}
    choice = {}
    for m, plist in GRIDS.items():
        rows = []
        for p in plist:
            per = {ds: _dev(grids[ds][m][skey(p)]) for ds in REAL_DATASETS}
            rows.append({"setting": p, "mean_dev_hr10": float(np.mean([x[0] for x in per.values()])), "mean_dev_mrr10": float(np.mean([x[1] for x in per.values()])), "per_dataset_hr10": {d: x[0] for d, x in per.items()}})
        rows.sort(key=lambda r: (-round(r["mean_dev_hr10"], 9), -round(r["mean_dev_mrr10"], 9), sum(r["setting"].values())))
        choice[m] = rows[0]
    choice["s2_s1_hop_frozen_lw"] = {"setting": choice["s2_s1_hop_live"]["setting"]}
    # keep rule (plan, decided on dev): the hop beats BM25 + RM3 on MuSiQue-32K with a 95% interval above zero
    from v2 import metrics as M

    dev_mq = M.select("musique_32k", "dev")
    hop = grids["musique_32k"]["s2_s1_hop_live"][skey(choice["s2_s1_hop_live"]["setting"])]
    rm3 = grids["musique_32k"]["rm3_text"][skey(choice["rm3_text"]["setting"])]
    diff = evalx.cluster_bootstrap_diff([float(hop[q["query_id"]] <= 10) for q in dev_mq], [float(rm3[q["query_id"]] <= 10) for q in dev_mq], [q["doc_id"] for q in dev_mq])
    s1_base = json.loads((registry.runs_dir("S1") / "musique_32k__dev_grid.json").read_text())["ranks"][json.loads((RESULTS / "primary.json").read_text())["s1_method"]]
    s1k = ",".join(f"{k}={v:g}" for k, v in sorted(s1_setting()[0].items()))
    vs_s1 = evalx.cluster_bootstrap_diff([float(hop[q["query_id"]] <= 10) for q in dev_mq], [float(s1_base[s1k][q["query_id"]] <= 10) for q in dev_mq], [q["doc_id"] for q in dev_mq])
    primary = {
        "step": "S2",
        "rule": "per method: max mean dev HR@10 over the four real datasets; ties: mean dev MRR@10, then smaller parameter sum",
        "settings": {m: c["setting"] for m, c in choice.items()},
        "dev_mean_hr10": {m: c.get("mean_dev_hr10") for m, c in choice.items()},
        "dev_per_dataset_hr10": {m: c.get("per_dataset_hr10") for m, c in choice.items()},
        "keep_rule": {"rule": "on dev: S1 + hop above BM25 + RM3 on MuSiQue-32K with the 95% interval above zero (documents resampled)", "hop_minus_rm3_text_musique_dev": diff, "hop_minus_s1_musique_dev": vs_s1, "keep": diff["lo"] > 0},
        "max_pivots": 3, "max_names": MAX_NAMES, "rm3_terms": RM3_TERMS,
        "dev_grid_files_sha256": {ds: runs.sha256_file(registry.runs_dir(STEP) / f"{ds}__dev_grid.json") for ds in REAL_DATASETS},
    }
    if PRIMARY.exists():
        if check_primary()["settings"] != primary["settings"]:
            raise SystemExit("rerun selected different S2 settings than the hashed file; refusing")
        log("primary_S2.json exists and the dev selection reproduces it")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    PRIMARY.write_text(json.dumps(primary, indent=1, sort_keys=True))
    (OUT / "primary_S2.json.sha256").write_text(f"{runs.sha256_file(PRIMARY)}  primary_S2.json\n")
    for m, c in choice.items():
        log(f"{m:22s} {skey(c['setting']):18s} mean dev {c.get('mean_dev_hr10', float('nan')):.2f}  " + (" ".join(f"{c['per_dataset_hr10'][d]:.1f}" for d in REAL_DATASETS) if "per_dataset_hr10" in c else ""))
    log(f"keep rule (dev, MuSiQue-32K): hop - RM3 {diff['diff']:+.1f} [{diff['lo']:+.1f}, {diff['hi']:+.1f}]; hop - S1 {vs_s1['diff']:+.1f} -> {'KEEP' if diff['lo'] > 0 else 'drop'}")
    return 0


def cmd_apply(a) -> int:
    st = a.state
    pr = check_primary()
    qs = [q for q in state.load_queries(st) if evalx.eligible(q)]
    plan = {m: [p] for m, p in pr["settings"].items()}
    merged: dict = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_job, [(st, d, ql, "apply", plan) for d, ql in sorted(_by_doc(qs).items())]):
            for m, rows in out.items():
                merged.setdefault(m, {}).update(rows)
    exps = merged.pop("_expansions", {})
    for m, rows in merged.items():
        runs.save_run(STEP, st, m, rows, {"setting": pr["settings"][m], "primary_S2_sha256": runs.sha256_file(PRIMARY)})
    (registry.runs_dir(STEP) / f"{st}__expansions.json").write_text(json.dumps(exps))
    log(f"apply {st}: {len(qs)} queries, {len(merged)} methods; queries with a pivot {sum(1 for v in exps.values() if v)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("grid"); p.add_argument("--state", required=True, choices=list(REAL_DATASETS))
    sub.add_parser("select")
    p = sub.add_parser("apply"); p.add_argument("--state", required=True, choices=[*REAL_DATASETS, *PROBE_STATES])
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "report":
        from s2_report import main as rm

        check_primary()
        return rm()
    return {"grid": cmd_grid, "select": cmd_select, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
