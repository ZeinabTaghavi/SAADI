#!/usr/bin/env python3
"""S1b, learned fusion: fit the field weights with a small model on dev instead of a grid.

Problem: S1's grid is coarse and its best weights sat on the grid edge.
Idea:    per (query, chunk), features = BM25F score of each field alone (text; best pair's name;
         best pair's descriptions; summary) and the S1 score, z-scored within the query; a logistic
         regression on gold vs other chunks, one model pooled over the four datasets (each dataset
         weighted equally), regularisation chosen by cross-validation grouped by document.
Test:    out-of-fold dev HR@10 per dataset (5 folds, grouped by document) under the S1 keep rule;
         the final model is fit on all dev, written to primary_learned.json and hashed before any test.

Subcommands: features --state S | cv | apply --state S
"""

from __future__ import annotations

import argparse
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

STEP = "S1b"
OUT = RESULTS / "S1b"
PRIMARY = OUT / "primary_learned.json"
WORKERS = int(os.environ.get("V2_WORKERS", "10"))
FEATS = ("s1", "text", "name", "desc", "sum")
CS = (0.001, 0.01, 0.1, 1.0, 10.0)
DEPTH = 200


def log(m):
    print(f"[S1b-learned {time.strftime('%H:%M:%S')}] {m}", flush=True)


def s1_setting():
    pr = json.loads((RESULTS / "primary.json").read_text())
    m = pr["s1_method"]
    return pr["settings"][m], pr["variants"][m]


def features(idx: DocIndex, question: str, w1: dict, spec: dict) -> np.ndarray:
    qt = query_terms(question)
    idf_fields = ("text",) if spec["idf"] == "text" else None
    comp = idx.components(qt, ("text", "name", "desc", "sum"), idf_fields)
    cols = [comp.chunk_scores(w1)]
    for f in FEATS[1:]:
        cols.append(comp.chunk_scores({f: 1.0}))
    X = np.stack(cols, 1)
    mu, sd = X.mean(0), X.std(0)
    return (X - mu) / np.where(sd > 0, sd, 1.0)


def _feat_job(args):
    st, doc_id, qlist, records = args
    w1, spec = s1_setting()
    doc = state.read_state(registry.state_dir(st) / f"{doc_id}.json.gz")
    idx = DocIndex(doc, records=records, desc_mode=spec["desc_mode"])
    out = {}
    for q in qlist:
        X = features(idx, q["question"], w1, spec)
        gold = set(q["gold"]) | {c for g in q["groups"] for c in g}
        y = np.array([c in gold for c in idx.chunk_ids], dtype=np.int8)
        out[q["query_id"]] = (X.astype(np.float32), y, list(idx.chunk_ids))
    return doc_id, out


def _by_doc(qs):
    o = {}
    for q in qs:
        o.setdefault(q["doc_id"], []).append(q)
    return o


def load_dev():
    data = {}
    for ds in REAL_DATASETS:
        parts = splits.doc_partition(ds)
        qs = [q for q in state.load_queries(ds) if evalx.eligible(q) and parts.get(q["doc_id"]) == "dev"]
        with ProcessPoolExecutor(WORKERS) as ex:
            for doc_id, out in ex.map(_feat_job, [(ds, d, l, "live") for d, l in sorted(_by_doc(qs).items())]):
                for qid, v in out.items():
                    data[(ds, qid)] = (doc_id, v, next(q for q in qs if q["query_id"] == qid))
        log(f"features {ds}: {len(qs)} dev queries")
    return data


def fit(keys, data, C):
    from sklearn.linear_model import LogisticRegression

    Xs, ys, ws = [], [], []
    per_ds = {}
    for k in keys:
        per_ds[k[0]] = per_ds.get(k[0], 0) + 1
    for k in keys:
        _, (X, y, _), _ = data[k]
        Xs.append(X)
        ys.append(y)
        # each query weighs the same within its dataset; each dataset weighs the same overall
        ws.append(np.full(len(y), 1.0 / (len(y) * per_ds[k[0]])))
    X, y, w = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)
    m = LogisticRegression(C=C, max_iter=2000, random_state=registry.SEED)
    m.fit(X, y, sample_weight=w * len(y))
    return m


def gold_ranks(keys, data, coef):
    out = {}
    for k in keys:
        _, (X, y, ids), q = data[k]
        s = X @ coef
        ranked = [ids[i] for i in rank(s)]
        out[k] = evalx.gold_rank(q, ranked)
    return out


def cmd_cv(_a) -> int:
    from sklearn.model_selection import GroupKFold

    data = load_dev()
    keys = sorted(data)
    groups = [f"{k[0]}|{data[k][0]}" for k in keys]
    res = {}
    for C in CS:
        oof = {}
        for tr, te in GroupKFold(n_splits=5).split(keys, groups=groups):
            m = fit([keys[i] for i in tr], data, C)
            oof.update(gold_ranks([keys[i] for i in te], data, m.coef_[0]))
        hr = {ds: 100 * float(np.mean([oof[k] <= 10 for k in keys if k[0] == ds])) for ds in REAL_DATASETS}
        res[C] = {"hr10": hr, "mean": float(np.mean(list(hr.values()))), "oof": {f"{k[0]}|{k[1]}": int(v) for k, v in oof.items()}}
        log(f"C={C:g}: out-of-fold dev HR@10 " + " ".join(f"{hr[d]:.2f}" for d in REAL_DATASETS) + f" mean {res[C]['mean']:.2f}")
    best = max(CS, key=lambda c: (round(res[c]["mean"], 9), -c))
    final = fit(keys, data, best)
    # keep rule against v1 dev (the same rule as S1): above v1 on >= 2 datasets, never more than 0.5 below
    from v2 import metrics as M

    v1dev = {ds: M.summary("S0", ds, "v1_live", M.select(ds, "dev"))["hr10"] for ds in REAL_DATASETS}
    s1m = json.loads((RESULTS / "primary.json").read_text())["s1_method"]
    s1dev = {ds: M.summary("S1", ds, s1m, M.select(ds, "dev"))["hr10"] for ds in REAL_DATASETS} if runs.exists("S1", "loogle", s1m) else None
    diff = {ds: res[best]["hr10"][ds] - v1dev[ds] for ds in REAL_DATASETS}
    keep = bool(sum(d > 0 for d in diff.values()) >= 2 and min(diff.values()) >= -0.5)
    diff = {d: float(v) for d, v in diff.items()}
    primary = {"step": "S1b learned fusion", "features": FEATS, "C": best, "coef": final.coef_[0].tolist(), "intercept": float(final.intercept_[0]),
               "cv": {str(c): {"hr10": res[c]["hr10"], "mean": res[c]["mean"]} for c in CS}, "v1_dev_hr10": v1dev, "s1_dev_hr10": s1dev, "diff_vs_v1_dev": diff, "keep": keep,
               "rule": "C by max mean out-of-fold dev HR@10 (5 folds grouped by document); keep: above v1 on >= 2 datasets, never more than 0.5 below"}
    if PRIMARY.exists():
        old = json.loads(PRIMARY.read_text())
        if old["C"] != best or not np.allclose(old["coef"], primary["coef"], atol=1e-6):
            raise SystemExit("rerun gives a different learned model than the hashed file; refusing")
        log("primary_learned.json exists and is reproduced")
        return 0
    PRIMARY.write_text(json.dumps(primary, indent=1))
    (OUT / "primary_learned.json.sha256").write_text(f"{runs.sha256_file(PRIMARY)}  primary_learned.json\n")
    log(f"C={best}; coef {dict(zip(FEATS, np.round(final.coef_[0], 3)))}; diff vs v1 dev {({d: round(v, 2) for d, v in diff.items()})}; keep={keep}")
    return 0


def _apply_job(args):
    st, doc_id, qlist, coef = args
    w1, spec = s1_setting()
    doc = state.read_state(registry.state_dir(st) / f"{doc_id}.json.gz")
    out = {"learned_live": {}, "learned_frozen": {}}
    for rec in ("live", "frozen"):
        idx = DocIndex(doc, records=rec, desc_mode=spec["desc_mode"])
        for q in qlist:
            s = features(idx, q["question"], w1, spec) @ np.asarray(coef)
            out[f"learned_{rec}"][q["query_id"]] = [idx.chunk_ids[i] for i in rank(s, DEPTH)]
    return out


def cmd_apply(a) -> int:
    want = (OUT / "primary_learned.json.sha256").read_text().split()[0]
    if runs.sha256_file(PRIMARY) != want:
        raise SystemExit("primary_learned.json changed after hashing")
    pr = json.loads(PRIMARY.read_text())
    qs = [q for q in state.load_queries(a.state) if evalx.eligible(q)]
    merged = {"learned_live": {}, "learned_frozen": {}}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_apply_job, [(a.state, d, l, pr["coef"]) for d, l in sorted(_by_doc(qs).items())]):
            for m, r in out.items():
                merged[m].update(r)
    for m, r in merged.items():
        runs.save_run(STEP, a.state, m, r, {"primary_learned_sha256": want})
    log(f"apply {a.state}: {len(qs)} queries")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cv")
    p = sub.add_parser("apply"); p.add_argument("--state", required=True, choices=[*REAL_DATASETS, *PROBE_STATES])
    a = ap.parse_args(argv)
    return {"cv": cmd_cv, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
