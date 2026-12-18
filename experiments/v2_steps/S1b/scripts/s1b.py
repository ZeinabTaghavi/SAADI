#!/usr/bin/env python3
"""S1b: query-time variants of S1 (no rebuild, no LLM). Each variant is one switch on top of the S1 method
(best-description items, chunk-text idf), searched on dev with the S1 weight grid x its own parameter grid,
and run on live and frozen records by the same code.

  comp     complementary credit: record fields score only for query words the chunk text does not match
  link     link strength: record fields of a chunk that does not name the record are scaled by gamma
  qadapt   query-adaptive memory weight: record fields x a if the query names a ledger record, x b if not
  entity   entity-first: top-R records for the query, their chunks first ranked by text, then the rest by S1
  wide     S1 with a wider weight grid (S1's best weights sat on the grid edge)

Subcommands: grid --state S | select | apply --state S | report   (same contract as S1; separate hashed file
results/v2_steps/S1b/primary_S1b.json, written before any S1b test number).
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

from v2 import evalx, registry, runs, splits, state
from v2.registry import PROBE_STATES, REAL_DATASETS, RESULTS
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize

STEP = "S1b"
OUT = RESULTS / "S1b"
PRIMARY = OUT / "primary_S1b.json"
WORKERS = int(os.environ.get("V2_WORKERS", "10"))
DEPTH = 200
STOP = set("the a an of and or to in on at by for with from he she it they his her him them its their mr mrs miss sir lady lord old young".split())

S1_GRID = [{"text": 1.0, "name": n, "desc": d, "sum": s} for n, d, s in itertools.product((0.5, 1.0, 2.0), (0.25, 0.5, 1.0), (0.15, 0.3, 0.6))]
WIDE_GRID = [{"text": 1.0, "name": n, "desc": d, "sum": s} for n, d, s in itertools.product((0.5, 1.0, 2.0), (0.0, 0.1, 0.25), (0.6, 1.0, 1.5))]
PARAMS = {
    "comp": [{}],
    "link": [{"gamma": g} for g in (0.0, 0.25, 0.5)],
    "qadapt": [{"a": a, "b": b} for a, b in ((1.0, 0.0), (1.0, 0.5), (1.5, 0.5), (2.0, 0.5), (1.5, 1.0), (2.0, 1.0))],
    "entity": [{"R": r} for r in (1, 2, 3, 5)],
    "wide": [{}],
}
VARIANTS = list(PARAMS)


def settings_for(variant: str) -> list[dict]:
    grid = WIDE_GRID if variant == "wide" else S1_GRID
    return [{"w": w, "p": p} for w in grid for p in PARAMS[variant]]


def skey(s: dict) -> str:
    return ";".join([",".join(f"{k}={v:g}" for k, v in sorted(s["w"].items())), ",".join(f"{k}={v:g}" for k, v in sorted(s["p"].items()))])


def log(msg: str) -> None:
    print(f"[S1b {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def query_names_record(idx: DocIndex, qtok: set[str]) -> bool:
    for forms in idx.rec_name_sets.values():
        for fs in forms:
            if fs and fs <= qtok and all(len(t) >= 3 and t not in STOP for t in fs):
                return True
    return False


def score_one(idx: DocIndex, comps, qtok: set[str], variant: str, s: dict) -> list[int]:
    w, p = s["w"], s["p"]
    fields = active_fields(w)
    comp = comps(fields)
    if variant in ("wide",):
        return list(rank(comp.chunk_scores(w)))
    if variant == "comp":
        return list(rank(comp.chunk_scores(w, comp=True)))
    if variant == "link":
        scale = np.where(idx.pair_named, 1.0, p["gamma"])
        return list(rank(comp.chunk_scores(w, rec_scale=scale)))
    if variant == "qadapt":
        f = p["a"] if query_names_record(idx, qtok) else p["b"]
        return list(rank(comp.chunk_scores(w, rec_scale=np.full(idx.n_pairs, f))))
    if variant == "entity":
        # record relevance (record fields only), cached per (w_name, w_desc); chunks of the top-R records
        # first, ordered by chunk-text BM25; then every other chunk in S1 order
        key = ("entity", w.get("name", 0.0), w.get("desc", 0.0))
        cache = comps.cache
        if key not in cache:
            tfp = sum(comp.X[k] * w[k] for k in ("name", "desc") if w.get(k) and k in comp.X)
            if isinstance(tfp, (int, float)):
                cache[key] = []
            else:
                pair = ((1.5 + 1.0) * tfp / (1.5 + tfp)) @ comp.wid
                rid = idx.pair_rec_id
                best = np.full(len(idx.rec_list), -1.0)
                np.maximum.at(best, rid[rid >= 0], pair[rid >= 0])
                order = [r for r in np.argsort(-best, kind="stable") if best[r] > 0]
                cache[key] = order
        top = cache[key][: p["R"]]
        cand = sorted(set().union(*[idx.rec_chunks[r] for r in top])) if top else []
        if ("text_only",) not in cache:
            cache[("text_only",)] = comps(("text",)).chunk_scores({"text": 1.0})
        text = cache[("text_only",)]
        cs = set(cand)
        first = sorted(cand, key=lambda i: (-text[i], i))
        return first + [i for i in rank(comp.chunk_scores(w)) if i not in cs]
    raise ValueError(variant)


def _job(args):
    st, doc_id, qlist, mode, plan = args  # plan: {(variant, records): [settings]}
    doc = state.read_state(registry.state_dir(st) / f"{doc_id}.json.gz")
    out: dict = {}
    for (variant, records), slist in plan.items():
        idx = DocIndex(doc, records=records, desc_mode="best_item")
        idx.rec_list = sorted({r for r in idx.pair_rec if r is not None})
        rpos = {r: i for i, r in enumerate(idx.rec_list)}
        idx.pair_rec_id = np.array([rpos[r] if r is not None else -1 for r in idx.pair_rec], dtype=int)
        idx.rec_chunks = [set() for _ in idx.rec_list]
        for j, r in enumerate(idx.pair_rec):
            if r is not None:
                idx.rec_chunks[rpos[r]].add(idx.pair_chunk[j])
        name = f"s1b_{variant}_{records}"
        res = out.setdefault(name, {})
        for q in qlist:
            qt = query_terms(q["question"])
            qtok = set(qt)
            cache: dict = {}

            def comps(fields, _qt=qt, _cache=cache):
                if fields not in _cache:
                    _cache[fields] = idx.components(_qt, fields, ("text",))
                return _cache[fields]

            comps.cache = cache

            for s in slist:
                order = score_one(idx, comps, qtok, variant, s)
                ranked = [idx.chunk_ids[i] for i in order]
                if mode == "grid":
                    res.setdefault(skey(s), {})[q["query_id"]] = evalx.gold_rank(q, ranked)
                else:
                    res[q["query_id"]] = ranked[:DEPTH]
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
    plan = {(v, r): settings_for(v) for v in VARIANTS for r in ("live", "frozen")}
    t0 = time.time()
    merged: dict = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_job, [(st, d, ql, "grid", plan) for d, ql in sorted(_by_doc(qs).items())]):
            for m, per in out.items():
                for k, r in per.items():
                    merged.setdefault(m, {}).setdefault(k, {}).update(r)
    (registry.runs_dir(STEP) / f"{st}__dev_grid.json").write_text(json.dumps({"state": st, "n": len(qs), "ranks": merged}))
    log(f"grid {st}: {len(qs)} dev queries, {sum(len(v) for v in merged.values())} settings in {time.time() - t0:.0f} s")
    return 0


def _dev(ranks):
    r = list(ranks.values())
    return 100.0 * float(np.mean([x <= 10 for x in r])), float(np.mean([1.0 / x if x <= 10 else 0.0 for x in r]))


def cmd_select(_a) -> int:
    from v2 import metrics as M

    grids = {ds: json.loads((registry.runs_dir(STEP) / f"{ds}__dev_grid.json").read_text())["ranks"] for ds in REAL_DATASETS}
    v1_dev = {ds: M.summary("S0", ds, "v1_live", M.select(ds, "dev"))["hr10"] for ds in REAL_DATASETS}
    choice, report = {}, {}
    for v in VARIANTS:
        for rec in ("live", "frozen"):
            m = f"s1b_{v}_{rec}"
            rows = []
            for s in settings_for(v):
                k = skey(s)
                per = {ds: _dev(grids[ds][m][k]) for ds in REAL_DATASETS}
                rows.append({"setting": s, "key": k, "mean_dev_hr10": float(np.mean([x[0] for x in per.values()])), "mean_dev_mrr10": float(np.mean([x[1] for x in per.values()])), "per_dataset_hr10": {d: x[0] for d, x in per.items()}})
            rows.sort(key=lambda r: (-round(r["mean_dev_hr10"], 9), -round(r["mean_dev_mrr10"], 9), sum(r["setting"]["w"].values())))
            choice[m] = rows[0]
            if rec == "live":
                diffs = {ds: rows[0]["per_dataset_hr10"][ds] - v1_dev[ds] for ds in REAL_DATASETS}
                report[m] = {"diff_vs_v1_dev": diffs, "above": sum(d > 0 for d in diffs.values()), "worst": min(diffs.values()), "keep": sum(d > 0 for d in diffs.values()) >= 2 and min(diffs.values()) >= -0.5}
        # frozen twin at the live weights
        lm = f"s1b_{v}_live"
        choice[f"s1b_{v}_frozen_lw"] = {"setting": choice[lm]["setting"], "key": choice[lm]["key"]}
    passing = sorted([m for m in report if report[m]["keep"]], key=lambda m: -choice[m]["mean_dev_hr10"])
    primary = {
        "step": "S1b",
        "rule": "per variant: max mean dev HR@10 over the four real datasets (ties: mean dev MRR@10, smaller weight sum); S1b = the best variant that passes the keep rule on dev",
        "settings": {m: c["setting"] for m, c in choice.items()},
        "dev_mean_hr10": {m: c.get("mean_dev_hr10") for m, c in choice.items()},
        "dev_per_dataset_hr10": {m: c.get("per_dataset_hr10") for m, c in choice.items()},
        "keep_rule": report,
        "s1b_method": passing[0] if passing else None,
        "dev_grid_files_sha256": {ds: runs.sha256_file(registry.runs_dir(STEP) / f"{ds}__dev_grid.json") for ds in REAL_DATASETS},
    }
    if PRIMARY.exists():
        stored = check_primary()
        if stored["settings"] != primary["settings"]:
            raise SystemExit("rerun selected different S1b settings than the hashed file; refusing")
        log("primary_S1b.json exists and the dev selection reproduces it")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    PRIMARY.write_text(json.dumps(primary, indent=1, sort_keys=True))
    (OUT / "primary_S1b.json.sha256").write_text(f"{runs.sha256_file(PRIMARY)}  primary_S1b.json\n")
    for m in report:
        c = choice[m]
        log(f"{m:18s} {c['key']:52s} mean {c['mean_dev_hr10']:.2f}  " + " ".join(f"{report[m]['diff_vs_v1_dev'][d]:+.2f}" for d in REAL_DATASETS) + f"  {'KEEP' if report[m]['keep'] else 'drop'}")
    log(f"S1b method: {primary['s1b_method']}; sha256 {runs.sha256_file(PRIMARY)}")
    return 0


def check_primary() -> dict:
    want = (OUT / "primary_S1b.json.sha256").read_text().split()[0]
    if runs.sha256_file(PRIMARY) != want:
        raise SystemExit("primary_S1b.json changed after hashing; refusing")
    return json.loads(PRIMARY.read_text())


def cmd_apply(a) -> int:
    st = a.state
    pr = check_primary()
    qs = [q for q in state.load_queries(st) if evalx.eligible(q)]
    merged: dict = {}
    for m, s in pr["settings"].items():
        v, rec = m[len("s1b_"):].split("_", 1)
        rec_view = "frozen" if rec.startswith("frozen") else "live"
        plan = {(v, rec_view): [s]}
        with ProcessPoolExecutor(WORKERS) as ex:
            for out in ex.map(_job, [(st, d, ql, "apply", plan) for d, ql in sorted(_by_doc(qs).items())]):
                for _, rows in out.items():
                    merged.setdefault(m, {}).update(rows)
    for m, rows in merged.items():
        runs.save_run(STEP, st, m, rows, {"setting": pr["settings"][m], "primary_S1b_sha256": runs.sha256_file(PRIMARY)})
    log(f"apply {st}: {len(qs)} queries, {len(merged)} methods")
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
        from s1b_report import main as rm

        check_primary()
        return rm()
    return {"grid": cmd_grid, "select": cmd_select, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
