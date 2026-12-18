#!/usr/bin/env python3
"""S0: baseline and guards (no rebuild, no GPU, no LLM call).

Subcommands, in the order run_all.sh calls them:
  inputs              check that every input of the plan exists; write S0/inputs.json
  splits              write results/v2_steps/splits/<dataset>.json (seeded hash by document)
  extract --state S   compact state + frozen view of one saved state -> cache/states/S/
  v1 --state S        v1 fusion through the repository code (live, frozen, no memory) + the
                      repository text channel (Vanilla); checks the saved v1 rankings hit by hit
  engine --state S    the v2 engine: Vanilla (text field only) must equal the repository's
                      text channel; Contextual Retrieval (context + chunk text, one field)
  report              S0 tables, report, TABLE.md rows

States: musique_32k, qasper_64k, novelhopqa, loogle (paper's saved v1 caches),
probe_v1 (run 0 build of the bridge probe), probe_p1b (run 1b build, p1b_ledger).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from v2 import evalx, registry, runs, splits, state
from v2.registry import PROBE_STATES, REAL_DATASETS, REPO, RESULTS

STEP = "S0"
OUT = RESULTS / "S0"
WORKERS = int(os.environ.get("V2_WORKERS", "16"))


def log(msg: str) -> None:
    print(f"[S0 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- inputs
def cmd_inputs(_a) -> int:
    rows = []

    def check(what: str, path: Path, needed: bool = True):
        ok = Path(path).exists()
        rows.append({"input": what, "path": str(Path(path).relative_to(REPO)) if str(path).startswith(str(REPO)) else str(path), "exists": ok, "needed": needed})

    for ds in REAL_DATASETS:
        check(f"v1 state {ds}: index.json", registry.real_index_json(ds))
        check(f"v1 state {ds}: saved BM25 rankings", registry.real_saved_results(ds))
        check(f"Contextual Retrieval contexts {ds}", registry.cr_contexts(ds))
    for key, st in PROBE_STATES.items():
        check(f"probe state {key}: index.json", st.index_json)
        if st.ledger_dir:
            check(f"probe state {key}: ledger", st.ledger_dir)
    check("probe personas (frozen spec)", registry.PROBE_PERSONAS)
    check("run 1b per-persona results", registry.P1B_PER_PERSONA)
    check("run 0 per-persona results", registry.RUN0_PER_PERSONA)
    check("E2b bridge-query list (November)", registry.E2B_PER_QUERY)
    check("paper reference metrics", REPO / "outputs/saadi/reference/expected_metrics.json")
    # run 1b raw replies: raw_model_text in every step row of the 10 books
    ns = PROBE_STATES["probe_p1b"].index_json.parent
    n_rows = n_raw = 0
    for book in splits.probe_books():
        p = ns / book / "steps_index.jsonl"
        if p.exists():
            with p.open() as h:
                for line in h:
                    n_rows += 1
                    n_raw += bool(json.loads(line).get("raw_model_text"))
    rows.append({"input": "run 1b raw LLM replies (raw_model_text per step)", "path": str(ns.relative_to(REPO)) + "/<book>/steps_index.jsonl", "exists": n_raw == n_rows and n_rows > 0, "needed": True, "detail": f"{n_raw} of {n_rows} step rows"})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inputs.json").write_text(json.dumps(rows, indent=1))
    missing = [r for r in rows if r["needed"] and not r["exists"]]
    for r in rows:
        log(f"{'OK     ' if r['exists'] else 'MISSING'} {r['input']}  {r.get('detail', '')}")
    if missing:
        log(f"{len(missing)} inputs missing; stopping")
        return 2
    return 0


# ----------------------------------------------------------------------------- splits
def cmd_splits(_a) -> int:
    for ds in REAL_DATASETS:
        qs = state.real_queries(registry.real_saved_results(ds))
        s = splits.make_split(ds, [q["doc_id"] for q in qs])
        n_q = {part: sum(1 for q in qs if q["doc_id"] in set(s[part])) for part in ("dev", "test")}
        s["n_queries"] = n_q
        path = splits.split_path(ds)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = json.loads(path.read_text())
            if old["dev"] != s["dev"] or old["test"] != s["test"]:
                raise SystemExit(f"{path} exists with a different split; refusing to overwrite")
        path.write_text(json.dumps(s, indent=1))
        log(f"split {ds}: {len(s['dev'])} dev / {len(s['test'])} test documents; {n_q['dev']} / {n_q['test']} queries")
    return 0


# ----------------------------------------------------------------------------- extract
def _extract_one(args):
    st, doc_id = args
    if st in REAL_DATASETS:
        cr = state.load_cr_contexts(registry.cr_contexts(st)).get(doc_id, {})
        doc = state.extract_document(registry.real_index_json(st), doc_id, verify=True, cr=cr)
    else:
        ps = PROBE_STATES[st]
        ledger = None
        if ps.ledger_dir:
            from saadi.ledger.ledger import LedgerStore

            ledger = LedgerStore(ps.ledger_dir).doc(doc_id)
        doc = state.extract_document(ps.index_json, doc_id, ledger=ledger, verify=ledger is None)
    state.save_document(st, doc)
    return doc_id, len(doc["chunks"]), len(doc["records"]), doc.get("cr_missing", 0)


def _queries(st: str) -> list[dict]:
    if st in REAL_DATASETS:
        return state.real_queries(registry.real_saved_results(st))
    return state.probe_queries(registry.PROBE_PERSONAS)


def cmd_extract(a) -> int:
    st = a.state
    qs = _queries(st)
    docs = sorted({q["doc_id"] for q in qs})
    state.save_queries(st, qs)
    stats = []
    with ProcessPoolExecutor(WORKERS) as ex:
        for r in ex.map(_extract_one, [(st, d) for d in docs]):
            stats.append(r)
    n_chunks = sum(r[1] for r in stats)
    log(f"extract {st}: {len(docs)} documents, {n_chunks} chunks, {sum(r[2] for r in stats)} linked records, {len(qs)} queries, CR contexts missing for {sum(r[3] for r in stats)} chunks")
    (OUT / "extract").mkdir(parents=True, exist_ok=True)
    (OUT / "extract" / f"{st}.json").write_text(json.dumps({"state": st, "docs": len(docs), "chunks": n_chunks, "queries": len(qs), "per_doc": stats}, indent=1))
    return 0


# ----------------------------------------------------------------------------- v1
def _v1_doc(args):
    st, doc_id, questions = args
    from v2.v1 import load_document_v1, v1_query

    if st in REAL_DATASETS:
        idx, frozen = load_document_v1(registry.real_index_json(st), doc_id, verify=True)
    else:
        ps = PROBE_STATES[st]
        idx, frozen = load_document_v1(ps.index_json, doc_id, ledger_dir=ps.ledger_dir, verify=ps.ledger_dir is None)
    order = [c.chunk_id for c in idx.chunk_pool]
    pos = {c: i for i, c in enumerate(order)}
    out = []
    for qid, question in questions:
        r = v1_query(idx, frozen, question, channels=True)
        text = {cid: v[0] for cid, v in r["channels"]["live"].items()}
        vanilla = sorted(order, key=lambda c: (-float(text.get(c) or 0.0), pos[c]))
        out.append((qid, r["rank"], vanilla[:200], r["channels"]))
    return doc_id, out


def cmd_v1(a) -> int:
    st = a.state
    qs = state.load_queries(st)
    by_doc: dict[str, list] = {}
    for q in qs:
        by_doc.setdefault(q["doc_id"], []).append((q["query_id"], q["question"]))
    ranks = {"live": {}, "frozen": {}, "no_memory": {}}
    vanilla, channels = {}, {}
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        for doc_id, rows in ex.map(_v1_doc, [(st, d, by_doc[d]) for d in sorted(by_doc)]):
            for qid, rk, van, ch in rows:
                for v in ranks:
                    ranks[v][qid] = rk[v]
                vanilla[qid] = van
                channels[qid] = ch
    for v, rows in ranks.items():
        runs.save_run(STEP, st, f"v1_{v}", rows, {"code": "saadi.indexing.retrieval_methods.mbr, published settings", "view": v})
    runs.save_run(STEP, st, "vanilla_repo", vanilla, {"code": "repository text channel (BM25 on chunk text)"})
    # channel scores are kept for the S1 RRF control
    import gzip
    import io

    with gzip.GzipFile(registry.runs_dir(STEP) / f"{st}__v1_channels.json.gz", "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8") as h:
        json.dump(channels, h)
    log(f"v1 {st}: {len(qs)} queries in {time.time() - t0:.0f} s")
    # reproduction check against the saved per-query rankings (real data)
    if st in REAL_DATASETS:
        same = sum(1 for q in qs if ranks["live"][q["query_id"]][:10] == q["saved_top10"])
        log(f"v1 {st}: live top-10 equal to the saved paper ranking for {same} of {len(qs)} queries")
        (OUT / "repro").mkdir(parents=True, exist_ok=True)
        (OUT / "repro" / f"{st}.json").write_text(json.dumps({"state": st, "queries": len(qs), "top10_equal_saved": same}, indent=1))
    return 0


# ----------------------------------------------------------------------------- engine
def _engine_doc(args):
    st, doc_id, qlist = args
    from v2.scorer import DocIndex, query_terms, rank

    doc = state.read_state(registry.state_dir(st) / f"{doc_id}.json.gz")
    idx = DocIndex(doc, records="none")
    out = {"vanilla": {}, "cr": {}}
    for qid, question in qlist:
        qt = query_terms(question)
        comp = idx.components(qt, ("text",))
        out["vanilla"][qid] = [idx.chunk_ids[i] for i in rank(comp.chunk_scores({"text": 1.0}), 200)]
        if idx.has_cr:
            comp = idx.components(qt, ("crtext",))
            out["cr"][qid] = [idx.chunk_ids[i] for i in rank(comp.chunk_scores({"crtext": 1.0}), 200)]
    return out


def cmd_engine(a) -> int:
    st = a.state
    qs = state.load_queries(st)
    by_doc: dict[str, list] = {}
    for q in qs:
        by_doc.setdefault(q["doc_id"], []).append((q["query_id"], q["question"]))
    res = {"vanilla": {}, "cr": {}}
    with ProcessPoolExecutor(WORKERS) as ex:
        for out in ex.map(_engine_doc, [(st, d, by_doc[d]) for d in sorted(by_doc)]):
            for k in res:
                res[k].update(out[k])
    runs.save_run(STEP, st, "bm25", res["vanilla"], {"code": "v2.scorer, field text only"})
    if res["cr"]:
        runs.save_run(STEP, st, "cr", res["cr"], {"code": "v2.scorer, field crtext = context + chunk text (C1's indexed text)"})
    # guard: the engine's Vanilla equals the repository's text channel
    repo = runs.load_run(STEP, st, "vanilla_repo")["rankings"]
    qd = {q["query_id"]: q for q in qs}
    same10 = sum(1 for q in res["vanilla"] if res["vanilla"][q][:10] == repo[q][:10])
    hits_same = sum(1 for q in res["vanilla"] if evalx.hit(qd[q], res["vanilla"][q], 10) == evalx.hit(qd[q], repo[q], 10))
    log(f"engine {st}: Vanilla top-10 identical to the repository text channel for {same10} of {len(qs)} queries; HR@10 hit equal for {hits_same}")
    (OUT / "engine").mkdir(parents=True, exist_ok=True)
    (OUT / "engine" / f"{st}.json").write_text(json.dumps({"state": st, "queries": len(qs), "vanilla_top10_equal_repo": same10, "vanilla_hit10_equal_repo": hits_same}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inputs")
    sub.add_parser("splits")
    for name in ("extract", "v1", "engine"):
        p = sub.add_parser(name)
        p.add_argument("--state", required=True, choices=[*REAL_DATASETS, *PROBE_STATES])
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "report":
        from s0_report import main as report_main

        return report_main()
    return {"inputs": cmd_inputs, "splits": cmd_splits, "extract": cmd_extract, "v1": cmd_v1, "engine": cmd_engine}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
