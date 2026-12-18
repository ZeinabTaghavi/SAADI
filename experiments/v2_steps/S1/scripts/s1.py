#!/usr/bin/env python3
"""S1: per-word field scoring (BM25F) and its controls. CPU only, no LLM call, no rebuild.

Subcommands, in the order run_all.sh calls them:
  grid --state S      dev queries of a real dataset: every method x every grid point -> gold ranks
  select              pick one setting per method on dev (rule in S1_REPORT.md), write and hash primary.json
  apply --state S     every method at its primary.json setting, all queries of S (refuses if the hash differs)
  report              S1 numbers, table rows

Methods (one switch each; the S1 change is bm25f_live):
  bm25f_live      text + name/aliases + descriptions + level-1 summary, final records       (S1)
  bm25f_frozen    same fields, records as of each chunk's step (own dev weights)            (control)
  bm25f_frozen_lw same, at bm25f_live's weights                                             (control)
  summary_only    text + level-1 summary                                                    (control)
  cr_field        text + Contextual Retrieval context as a field                            (control)
  rrf_v1          weighted reciprocal rank fusion of v1's text, memory and summary channels (control)
Fixed rows come from S0: v1 fusion (v1_live), BM25 (bm25), Contextual Retrieval standard (cr).
"""

from __future__ import annotations

import argparse
import gzip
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
from v2.scorer import DocIndex, active_fields, query_terms, rank

STEP = "S1"
OUT = RESULTS / "S1"
PRIMARY = RESULTS / "primary.json"
WORKERS = int(os.environ.get("V2_WORKERS", "10"))
DEPTH = 200

W_NAME = (0.5, 1.0, 2.0)
W_DESC = (0.25, 0.5, 1.0)
W_SUM = (0.15, 0.3, 0.6)
W_CTX = (0.25, 0.5, 1.0, 2.0)
RRF_K = 60


def bm25f_grid():
    return [{"text": 1.0, "name": n, "desc": d, "sum": s} for n, d, s in itertools.product(W_NAME, W_DESC, W_SUM)]


# S1 design variants (switches): desc_mode in {concat (plan), item (best single description)},
# idf in {fields (plan: df over every active field), text (df over chunk text only)}.
VARIANTS = {"": ("concat", "fields"), "_item": ("best_item", "fields"), "_idftext": ("concat", "text"), "_item_idftext": ("best_item", "text")}
METHODS: dict[str, dict] = {}
for suffix, (dm, idf) in VARIANTS.items():
    METHODS[f"bm25f_live{suffix}"] = {"records": "live", "desc_mode": dm, "idf": idf, "grid": bm25f_grid()}
    METHODS[f"bm25f_frozen{suffix}"] = {"records": "frozen", "desc_mode": dm, "idf": idf, "grid": bm25f_grid()}
for suffix, idf in (("", "fields"), ("_idftext", "text")):
    METHODS[f"summary_only{suffix}"] = {"records": "none", "desc_mode": "concat", "idf": idf, "grid": [{"text": 1.0, "sum": s} for s in W_SUM]}
    METHODS[f"cr_field{suffix}"] = {"records": "none", "desc_mode": "concat", "idf": idf, "grid": [{"text": 1.0, "ctx": c} for c in W_CTX], "needs_cr": True}
METHODS["rrf_v1"] = {"records": None, "grid": [{"text": 1.0, "memory": m, "summary": s} for m, s in itertools.product(W_NAME, W_SUM)]}
LIVE_VARIANTS = [f"bm25f_live{s}" for s in VARIANTS]


def wkey(w: dict) -> str:
    return ",".join(f"{k}={v:g}" for k, v in sorted(w.items()))


def log(msg: str) -> None:
    print(f"[S1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- scoring
def _channels(st: str) -> dict:
    p = registry.runs_dir("S0") / f"{st}__v1_channels.json.gz"
    with gzip.open(p, "rt") as h:
        return json.load(h)


def rrf_scores(ch: dict, chunk_ids: list[str], w: dict) -> np.ndarray:
    """Weighted RRF over v1's live channels; a chunk missing from a channel gets nothing from it."""
    pos = {c: i for i, c in enumerate(chunk_ids)}
    score = np.zeros(len(chunk_ids))
    for j, name in enumerate(("text", "memory", "summary")):
        vals = [(c, v[j]) for c, v in ch.items() if v[j] is not None]
        vals.sort(key=lambda cv: (-float(cv[1]), pos[cv[0]]))
        for r, (c, _) in enumerate(vals, start=1):
            score[pos[c]] += w[name] / (RRF_K + r)
    return score


def _doc_job(args):
    """All methods x weight settings on one document. mode='grid' returns gold ranks, 'apply' rankings."""
    st, doc_id, qlist, mode, settings = args
    doc = state.read_state(registry.state_dir(st) / f"{doc_id}.json.gz")
    channels = None
    indexes: dict[str, DocIndex] = {}
    out: dict = {}
    for method, wlist in settings.items():
        spec = METHODS[method.replace("_lw", "")]
        if spec.get("needs_cr") and not doc.get("cr"):
            continue
        rec = spec["records"]
        ikey = (rec, spec.get("desc_mode", "concat"))
        if rec is not None and ikey not in indexes:
            indexes[ikey] = DocIndex(doc, records=rec, desc_mode=ikey[1])
        if rec is None and channels is None:
            channels = _channels_for(st, [q["query_id"] for q in qlist])
        res = out.setdefault(method, {})
        for q in qlist:
            qt = query_terms(q["question"])
            comps: dict = {}
            for w in wlist:
                if rec is None:
                    s = rrf_scores(channels[q["query_id"]]["live"], [c["id"] for c in doc["chunks"]], w)
                    ids = [c["id"] for c in doc["chunks"]]
                else:
                    idx = indexes[ikey]
                    fields = active_fields(w)
                    idf_fields = ("text",) if spec["idf"] == "text" else None
                    if fields not in comps:
                        comps[fields] = idx.components(qt, fields, idf_fields)
                    s = comps[fields].chunk_scores(w)
                    ids = idx.chunk_ids
                order = rank(s)
                ranked = [ids[i] for i in order]
                if mode == "grid":
                    res.setdefault(wkey(w), {})[q["query_id"]] = evalx.gold_rank(q, ranked)
                else:
                    res[q["query_id"]] = ranked[:DEPTH]
    return out


_CH_CACHE: dict = {}


def _channels_for(st: str, qids: list[str]) -> dict:
    if st not in _CH_CACHE:
        _CH_CACHE[st] = _channels(st)
    return {q: _CH_CACHE[st][q] for q in qids}


def _by_doc(qs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for q in qs:
        out.setdefault(q["doc_id"], []).append(q)
    return out


# ----------------------------------------------------------------------------- grid (dev)
def cmd_grid(a) -> int:
    st = a.state
    qs = [q for q in state.load_queries(st) if evalx.eligible(q)]
    parts = splits.doc_partition(st)
    qs = [q for q in qs if parts.get(q["doc_id"]) == "dev"]
    settings = {m: spec["grid"] for m, spec in METHODS.items()}
    t0 = time.time()
    merged: dict = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_doc_job, [(st, d, ql, "grid", settings) for d, ql in sorted(_by_doc(qs).items())]):
            for m, per_w in out.items():
                for k, ranks in per_w.items():
                    merged.setdefault(m, {}).setdefault(k, {}).update(ranks)
    path = registry.runs_dir(STEP) / f"{st}__dev_grid.json"
    path.write_text(json.dumps({"state": st, "n_dev_queries": len(qs), "ranks": merged}))
    log(f"grid {st}: {len(qs)} dev queries, {sum(len(v) for v in merged.values())} settings in {time.time() - t0:.0f} s")
    return 0


# ----------------------------------------------------------------------------- select
def _dev_metrics(ranks: dict[str, int]) -> tuple[float, float]:
    r = list(ranks.values())
    return 100.0 * float(np.mean([x <= 10 for x in r])), float(np.mean([1.0 / x if x <= 10 else 0.0 for x in r]))


def cmd_select(_a) -> int:
    grids = {ds: json.loads((registry.runs_dir(STEP) / f"{ds}__dev_grid.json").read_text()) for ds in REAL_DATASETS}
    choice, table = {}, {}
    for m, spec in METHODS.items():
        rows = []
        for w in spec["grid"]:
            k = wkey(w)
            per_ds = {ds: _dev_metrics(grids[ds]["ranks"][m][k]) for ds in REAL_DATASETS if k in grids[ds]["ranks"].get(m, {})}
            if len(per_ds) < len(REAL_DATASETS):
                continue
            hr10 = float(np.mean([v[0] for v in per_ds.values()]))
            mrr = float(np.mean([v[1] for v in per_ds.values()]))
            rows.append({"weights": w, "key": k, "mean_dev_hr10": hr10, "mean_dev_mrr10": mrr, "per_dataset_hr10": {ds: v[0] for ds, v in per_ds.items()}})
        rows.sort(key=lambda r: (-round(r["mean_dev_hr10"], 9), -round(r["mean_dev_mrr10"], 9), sum(r["weights"].values())))
        choice[m] = rows[0]
        table[m] = rows
    # the S1 design: the live variant with the best mean dev HR@10 (same rule); its frozen twin is the control
    ranked_variants = sorted(LIVE_VARIANTS, key=lambda m: (-round(choice[m]["mean_dev_hr10"], 9), -round(choice[m]["mean_dev_mrr10"], 9)))
    s1_method = ranked_variants[0]
    frozen_twin = s1_method.replace("live", "frozen")
    choice[frozen_twin + "_lw"] = {"weights": choice[s1_method]["weights"], "key": choice[s1_method]["key"], "note": f"frozen records at {s1_method}'s weights"}
    # keep rule of the plan, on dev: bm25f_live vs the v1 fusion
    from v2 import metrics as M

    keep_rows = {}
    for ds in REAL_DATASETS:
        dev = M.select(ds, "dev")
        v1 = M.summary("S0", ds, "v1_live", dev)["hr10"]
        s1 = _dev_metrics(grids[ds]["ranks"][s1_method][choice[s1_method]["key"]])[0]
        keep_rows[ds] = {"v1_dev_hr10": v1, "s1_dev_hr10": s1, "diff": s1 - v1}
    above = sum(1 for r in keep_rows.values() if r["diff"] > 0)
    worst = min(r["diff"] for r in keep_rows.values())
    keep = above >= 2 and worst >= -0.5
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev_grid.json").write_text(json.dumps(table, indent=1))
    primary = {
        "step": "S1",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rule": "one setting per method for all four real datasets: max mean dev HR@10 (MuSiQue-32K, QASPER-64K, NovelHopQA, LooGLE); ties: mean dev MRR@10, then smaller weight sum",
        "bm25": {"k1": 1.5, "b": 0.75, "tokenizer": "saadi.indexing.retriever_adapters.bm25._tokenize"},
        "rrf_k": RRF_K,
        "settings": {m: c["weights"] for m, c in choice.items()},
        "dev_mean_hr10": {m: c.get("mean_dev_hr10") for m, c in choice.items()},
        "keep_rule": {"rule": "on dev, the S1 method's HR@10 above the v1 fusion on >= 2 datasets and not more than 0.5 below on any", "per_dataset": keep_rows, "datasets_above": above, "worst_diff": worst, "keep": keep},
        "s1_method": s1_method,
        "s1_frozen_control": frozen_twin,
        "s1_variant_ranking_on_dev": [{"method": m, "mean_dev_hr10": choice[m]["mean_dev_hr10"]} for m in ranked_variants],
        "variants": {m: {k: v for k, v in METHODS[m].items() if k != "grid"} for m in METHODS},
        "s1_switch": {"scoring": "bm25f", "method": s1_method, "on_by_default": keep},
        "dev_grid_files_sha256": {ds: runs.sha256_file(registry.runs_dir(STEP) / f"{ds}__dev_grid.json") for ds in REAL_DATASETS},
    }
    if PRIMARY.exists():
        # a rerun must reproduce the hashed selection, never overwrite it
        stored = check_primary()
        if stored["settings"] != primary["settings"] or stored["s1_method"] != primary["s1_method"]:
            raise SystemExit("rerun selected different settings than the hashed primary.json; refusing to continue")
        log(f"primary.json exists and the dev selection reproduces it (sha256 {runs.sha256_file(PRIMARY)})")
        return 0
    PRIMARY.write_text(json.dumps(primary, indent=1, sort_keys=True))
    digest = runs.sha256_file(PRIMARY)
    (RESULTS / "primary.json.sha256").write_text(f"{digest}  primary.json\n")
    log(f"primary.json written, sha256 {digest}")
    for m, c in choice.items():
        log(f"  {m}: {c['key']}  mean dev HR@10 {c.get('mean_dev_hr10', float('nan')):.2f}")
    log(f"  keep rule on dev: above v1 on {above} of 4, worst {worst:+.2f} -> {'KEEP' if keep else 'DROP'}")
    return 0


def check_primary() -> dict:
    want = (RESULTS / "primary.json.sha256").read_text().split()[0]
    have = runs.sha256_file(PRIMARY)
    if want != have:
        raise SystemExit(f"primary.json changed after it was hashed ({have} != {want}); refusing to compute test numbers")
    return json.loads(PRIMARY.read_text())


# ----------------------------------------------------------------------------- apply
def cmd_apply(a) -> int:
    st = a.state
    primary = check_primary()
    qs = [q for q in state.load_queries(st) if evalx.eligible(q)]
    settings = {m: [w] for m, w in primary["settings"].items()}
    if st not in REAL_DATASETS:
        settings.pop("cr_field", None)  # no Contextual Retrieval contexts were built for the probe books
    merged: dict = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_doc_job, [(st, d, ql, "apply", settings) for d, ql in sorted(_by_doc(qs).items())]):
            for m, rows in out.items():
                merged.setdefault(m, {}).update(rows)
    for m, rows in merged.items():
        runs.save_run(STEP, st, m, rows, {"weights": primary["settings"][m], "primary_sha256": runs.sha256_file(PRIMARY)})
    log(f"apply {st}: {len(qs)} queries, methods {sorted(merged)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("grid")
    p.add_argument("--state", required=True, choices=list(REAL_DATASETS))
    sub.add_parser("select")
    p = sub.add_parser("apply")
    p.add_argument("--state", required=True, choices=[*REAL_DATASETS, *PROBE_STATES])
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "report":
        from s1_report import main as report_main

        check_primary()
        return report_main()
    return {"grid": cmd_grid, "select": cmd_select, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
