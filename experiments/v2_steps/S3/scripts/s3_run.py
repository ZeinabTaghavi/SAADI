"""S3 run and report: every method on the original and the swapped question of each alias-swap item.

Settings come only from the hashed files (primary.json for S1, primary_S2.json for S2 and RM3);
nothing is chosen here. Real-text states: the saved v1 NovelHopQA state (probe books, original text).
The p1b ledger exists only on the probe build (modified books: the same text with the persona
sentences inserted, so chunk boundaries move). For the p1b rows the gold chunks are mapped to the
probe build's chunk that holds most of their 8-word shingles, and p1b is compared with the run-0
build of the same modified books (probe_v1) under the same mapping.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "S2" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2 import evalx, registry, runs, state, table
from v2.hop import build_graph, expanded_terms, expansions
from v2.registry import PROBE_STATES, RESULTS
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize

STEP = "S3"
OUT = RESULTS / "S3"
WORKERS = int(os.environ.get("V2_WORKERS", "10"))
DEPTH = 200
STATES = ("novelhopqa", "probe_v1", "probe_p1b")


def settings() -> dict:
    p1 = json.loads((RESULTS / "primary.json").read_text())
    want = (RESULTS / "primary.json.sha256").read_text().split()[0]
    assert runs.sha256_file(RESULTS / "primary.json") == want, "primary.json changed"
    p2 = json.loads((RESULTS / "S2" / "primary_S2.json").read_text())
    want2 = (RESULTS / "S2" / "primary_S2.json.sha256").read_text().split()[0]
    assert runs.sha256_file(RESULTS / "S2" / "primary_S2.json") == want2, "primary_S2.json changed"
    m = p1["s1_method"]
    p2b = json.loads((RESULTS / "S2" / "primary_S2b.json").read_text())
    assert runs.sha256_file(RESULTS / "S2" / "primary_S2b.json") == (RESULTS / "S2" / "primary_S2b.json.sha256").read_text().split()[0], "primary_S2b.json changed"
    return {"w1": p1["settings"][m], "spec": p1["variants"][m], "hop_lam": p2["settings"]["s2_s1_hop_live"]["lam"], "s2b": p2b["setting"],
            "rm3": p2["settings"]["rm3_text"], "rm3_s1": p2["settings"]["rm3_s1"]}


def _shingles(ws: list[str], n: int = 8) -> set:
    return {tuple(ws[i : i + n]) for i in range(max(1, len(ws) - n + 1))}


def gold_map(src_doc: dict, dst_doc: dict) -> dict[str, str]:
    """original chunk id -> probe-build chunk id holding most of its 8-word shingles."""
    from s3 import words

    inv = defaultdict(list)
    for c in dst_doc["chunks"]:
        for s in _shingles(words(c["text"])):
            inv[s].append(c["id"])
    out = {}
    for c in src_doc["chunks"]:
        cnt = Counter(cid for s in _shingles(words(c["text"])) for cid in inv.get(s, ()))
        if cnt:
            out[c["id"]] = cnt.most_common(1)[0][0]
    return out


def _job(args):
    st, doc_id, items = args
    from s2 import rm3_terms
    from s2b import KINDS

    S = settings()
    doc = state.read_state(registry.state_dir(st) / f"{doc_id}.json.gz")
    spec, w1 = S["spec"], S["w1"]
    idf_fields = ("text",) if spec["idf"] == "text" else None
    fields = active_fields(w1)
    idx_none = DocIndex(doc, records="none")
    idx_live = DocIndex(doc, records="live", desc_mode=spec["desc_mode"])
    idx_frz = DocIndex(doc, records="frozen", desc_mode=spec["desc_mode"])
    g = build_graph(doc)
    from v2.v1 import load_document_v1, v1_query

    if st == "novelhopqa":
        v1doc = load_document_v1(registry.real_index_json(st), doc_id, verify=False)
    else:
        ps = PROBE_STATES[st]
        v1doc = load_document_v1(ps.index_json, doc_id, ledger_dir=ps.ledger_dir, verify=False)
    steps = np.array([doc["chunks"][i]["step"] for i in idx_frz.pair_chunk])
    out: dict = defaultdict(dict)
    for it in items:
        for side in ("original", "swapped"):
            qtext = it[side]
            qid = f"{it['item_id']}|{side}"
            qt0 = query_terms(qtext)
            qtok = set(tokenize(qtext))
            R = {}
            R["bm25"] = idx_none.components(qt0, ("text",)).chunk_scores({"text": 1.0}), idx_none
            if doc.get("cr"):
                R["cr"] = idx_none.components(qt0, ("crtext",)).chunk_scores({"crtext": 1.0}), idx_none
            qt = dict(qt0)
            for t, v in rm3_terms(idx_none, R["bm25"][0], qtok, S["rm3"]["fb"]):
                qt[t] = S["rm3"]["lam"] * v
            R["rm3_text"] = idx_none.components(qt, ("text",)).chunk_scores({"text": 1.0}), idx_none
            s1l = idx_live.components(qt0, fields, idf_fields).chunk_scores(w1)
            R["s1_live"] = s1l, idx_live
            R["s1_frozen"] = idx_frz.components(qt0, fields, idf_fields).chunk_scores(w1), idx_frz
            qt = dict(qt0)
            for t, v in rm3_terms(idx_live, s1l, qtok, S["rm3_s1"]["fb"]):
                qt[t] = S["rm3_s1"]["lam"] * v
            R["s1_rm3"] = idx_live.components(qt, fields, idf_fields).chunk_scores(w1), idx_live
            exps = expansions(g, qtext)
            qh, avail = expanded_terms(qtext, exps, S["hop_lam"])
            R["s2_live"] = idx_live.components(qh, fields, idf_fields).chunk_scores(w1), idx_live
            comp = idx_frz.components(qh, fields, idf_fields)
            mask = None
            if avail:
                av = np.array([avail.get(t, -10**9) for t in comp.terms])
                mask = (av[None, :] <= steps[:, None]).astype(float)
            R["s2_frozen"] = comp.chunk_scores(w1, term_mask=mask), idx_frz
            b = S["s2b"]
            eb = expansions(g, qtext, max_names=b["n"], max_reach=b["R"] or None, kinds=KINDS[b["kinds"]])
            qb, availb = expanded_terms(qtext, eb, b["lam"])
            R["s2b_live"] = idx_live.components(qb, fields, idf_fields).chunk_scores(w1), idx_live
            comp = idx_frz.components(qb, fields, idf_fields)
            mask = None
            if availb:
                av = np.array([availb.get(t, -10**9) for t in comp.terms])
                mask = (av[None, :] <= steps[:, None]).astype(float)
            R["s2b_frozen"] = comp.chunk_scores(w1, term_mask=mask), idx_frz
            for m, (s, idx) in R.items():
                out[m][qid] = [idx.chunk_ids[i] for i in rank(s, DEPTH)]
            v = v1_query(*v1doc, qtext)
            out["v1_live"][qid] = v["rank"]["live"][:DEPTH]
            out["v1_frozen"][qid] = v["rank"]["frozen"][:DEPTH]
            out["_names"][qid] = [" ".join(e["tokens"]) for e in exps]
    return dict(out)


def load_items() -> list[dict]:
    """Parts 1-2 (real NovelHopQA questions, code swap) and, when present, part 3 (LLM-written questions, code swap).
    Each item carries its origin and the provisional label of its alias pair (Qwen3.5-27B, not the indexing model)."""
    items = [dict(json.loads(l), origin="real") for l in (OUT / "alias_swap_items.jsonl").open()]
    p3 = OUT / "alias_swap_items_part3.jsonl"
    if p3.exists():
        items += [dict(json.loads(l), origin="part3") for l in p3.open()]
    lab_path = OUT / "alias_labels_provisional.jsonl"
    labels = {r["pair_id"]: r["label"] for r in map(json.loads, lab_path.open())} if lab_path.exists() else {}
    for it in items:
        it["pair_label"] = labels.get(it["pair_id"], "none")
    return items


def items_for_state(st: str, items: list[dict]) -> list[dict]:
    if st == "novelhopqa":
        return items
    res = []
    for d in sorted({i["doc_id"] for i in items}):
        src = state.read_state(registry.state_dir("novelhopqa") / f"{d}.json.gz")
        dst = state.read_state(registry.state_dir(st) / f"{d}.json.gz")
        gm = gold_map(src, dst)
        for it in items:
            if it["doc_id"] != d:
                continue
            j = dict(it)
            j["gold"] = [gm[g] for g in (it["gold"] or []) if g in gm]
            j["groups"] = [[gm[c] for c in grp if c in gm] for grp in (it["groups"] or [])]
            j["mapped"] = all(g in gm for g in (it["gold"] or [])) and all(c in gm for grp in (it["groups"] or []) for c in grp)
            res.append(j)
    return res


def cmd_run() -> int:
    items = load_items()
    for st in STATES:
        its = items_for_state(st, items)
        by = defaultdict(list)
        for it in its:
            by[it["doc_id"]].append(it)
        merged: dict = defaultdict(dict)
        with ProcessPoolExecutor(WORKERS) as ex:
            for out in ex.map(_job, [(st, d, l) for d, l in sorted(by.items())]):
                for m, rows in out.items():
                    merged[m].update(rows)
        names = merged.pop("_names")
        for m, rows in merged.items():
            runs.save_run(STEP, st, m, rows, {"settings": "primary.json + primary_S2.json (hashed)"})
        (registry.runs_dir(STEP) / f"{st}__items.json").write_text(json.dumps(its))
        (registry.runs_dir(STEP) / f"{st}__hop_names.json").write_text(json.dumps(names))
        print(f"[S3] run {st}: {len(its)} items, {len(merged)} methods", flush=True)
    return 0


# ---------- report ----------

LABEL = {"bm25": "BM25", "rm3_text": "BM25 + RM3", "cr": "Contextual Retrieval", "v1_live": "v1 fusion", "v1_frozen": "v1, frozen records",
         "s1_live": "S1", "s1_frozen": "S1, frozen records", "s1_rm3": "S1 + RM3", "s2_live": "S1 + hop (S2)", "s2_frozen": "S1 + hop, frozen records",
         "s2b_live": "S1 + gated hop (S2b)", "s2b_frozen": "S1 + gated hop, frozen records"}


def _hits(st, m, its, side):
    r = runs.load_run(STEP, st, m)["rankings"]
    return [float(evalx.hit(it, r[f"{it['item_id']}|{side}"], 10)) for it in its]


def drop_stats(st, m, its):
    o, s = _hits(st, m, its, "original"), _hits(st, m, its, "swapped")
    d = evalx.cluster_bootstrap_diff(o, s, [i["doc_id"] for i in its])
    return {"orig": 100 * np.mean(o), "swap": 100 * np.mean(s), "drop": d, "n": len(its)}


def drop_vs(st, a, b, its):
    """(drop of a) - (drop of b), documents resampled; negative = a loses less."""
    oa, sa = _hits(st, a, its, "original"), _hits(st, a, its, "swapped")
    ob, sb = _hits(st, b, its, "original"), _hits(st, b, its, "swapped")
    da = [x - y for x, y in zip(oa, sa)]
    db = [x - y for x, y in zip(ob, sb)]
    return evalx.cluster_bootstrap_diff(da, db, [i["doc_id"] for i in its])


def swapped_vs(st, a, b, its):
    sa, sb = _hits(st, a, its, "swapped"), _hits(st, b, its, "swapped")
    r = evalx.cluster_bootstrap_diff(sa, sb, [i["doc_id"] for i in its])
    r["mcnemar"] = evalx.mcnemar_exact([x > 0 for x in sa], [x > 0 for x in sb])
    return r


def cmd_report() -> int:
    stats = json.loads((OUT / "items_stats.json").read_text())
    md = ["# S3 numbers (generated by experiments/v2_steps/S3/scripts/s3_run.py)", "",
          f"Items: {stats['items']} (original and swapped question with the same gold chunks), {stats['distinct_questions']} distinct questions, {stats['pairs_used']} alias pairs, link position {stats['link_position']}.", ""]
    if (OUT / "items_part3_stats.json").exists():
        s3 = json.loads((OUT / "items_part3_stats.json").read_text())
        md += [f"Part 3 (LLM-written questions from a gold sentence with form A, Qwen3.5-27B non-thinking, code swap): {s3['items']} items from {s3['pairs']} pairs ({s3['generated']} questions written; {s3['reasons']}), link position {s3['link_position']}. "
               "Pair labels are provisional (Qwen3.5-27B, not the indexing model) until Zeinab's hand check.", ""]
    num: dict = {}
    for st in STATES:
        its = json.loads((registry.runs_dir(STEP) / f"{st}__items.json").read_text())
        if st != "novelhopqa":
            its = [i for i in its if i.get("mapped") and evalx.eligible(i)]
        methods = [m for m in LABEL if runs.exists(STEP, st, m)]
        title = {"novelhopqa": "Saved v1 NovelHopQA state (original books)", "probe_v1": "Probe build, run 0 (v1 profile, modified books)", "probe_p1b": "Probe build, run 1b (p1b ledger, modified books)"}[st]
        md += [f"## {title}: HR@10 original → swapped, drop [95% interval, books resampled]", ""]
        groups = [("all", its), ("link before the gold", [i for i in its if i["link_position"] == "before"]), ("link after the gold", [i for i in its if i["link_position"] == "after"]),
                  ("the two forms co-occur in a chunk before the gold", [i for i in its if i["cooccurrence_before_gold"]]),
                  ("real questions (parts 1-2)", [i for i in its if i.get("origin", "real") == "real"]), ("LLM-written (part 3)", [i for i in its if i.get("origin") == "part3"]),
                  ("pair YES, provisional", [i for i in its if i.get("pair_label") == "YES"]),
                  ("link after, pair YES, provisional", [i for i in its if i.get("pair_label") == "YES" and i["link_position"] == "after"])]
        md += ["| Method | " + " | ".join(f"{g} (n={len(x)})" for g, x in groups) + " |", "|---|" + "---|" * len(groups)]
        for m in methods:
            cells = []
            for g, x in groups:
                if not x:
                    cells.append("")
                    continue
                d = drop_stats(st, m, x)
                num.setdefault(st, {}).setdefault(m, {})[g] = d
                cells.append(f"{d['orig']:.1f} → {d['swap']:.1f} ({evalx.fmt_diff(d['drop'])})")
            md.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        md += ["", "Paired comparisons (all items):", ""]
        for a, b, kind in (("s1_live", "s1_frozen", "swapped"), ("s2_live", "s2_frozen", "swapped"), ("s2b_live", "s2b_frozen", "swapped"), ("s2b_live", "bm25", "drop"), ("v1_live", "v1_frozen", "swapped"), ("s2_live", "s1_live", "swapped"),
                           ("s2_live", "rm3_text", "swapped"), ("s2_live", "s1_rm3", "swapped"), ("s2_live", "bm25", "drop"), ("s2_live", "rm3_text", "drop"), ("s2_live", "s2_frozen", "drop"), ("s1_live", "s1_frozen", "drop")):
            if not (runs.exists(STEP, st, a) and runs.exists(STEP, st, b)):
                continue
            if kind == "swapped":
                r = swapped_vs(st, a, b, its)
                md.append(f"- swapped question, {LABEL[a]} minus {LABEL[b]}: {evalx.fmt_diff(r)} (McNemar p = {r['mcnemar']['p']:.3f})")
            else:
                r = drop_vs(st, a, b, its)
                md.append(f"- drop of {LABEL[a]} minus drop of {LABEL[b]}: {evalx.fmt_diff(r)}")
            num.setdefault(st, {}).setdefault("_paired", {})[f"{a}-{b}-{kind}"] = r
        md.append("")
    (OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=float))
    (OUT / "numbers.md").write_text("\n".join(md) + "\n")
    # alias-swap column of the results table: HR@10 on the swapped questions, and the drop from the original question
    rowmap = {"S0_v1": ("novelhopqa", "v1_live"), "S0_p1b": ("probe_p1b", "v1_live"), "S1": ("novelhopqa", "s1_live"), "S2": ("novelhopqa", "s2_live"),
              "S2b": ("novelhopqa", "s2b_live"), "C_bm25": ("novelhopqa", "bm25"), "C_frozen_S1": ("novelhopqa", "s1_frozen"), "C_rm3": ("novelhopqa", "rm3_text"),
              "C_rm3_s1": ("novelhopqa", "s1_rm3"), "C_cr": ("novelhopqa", "cr")}
    rows = table.load_rows()
    for r in rows:
        if r["id"] in rowmap:
            st, m = rowmap[r["id"]]
            d = num.get(st, {}).get(m, {}).get("real questions (parts 1-2)") or num.get(st, {}).get(m, {}).get("all")
            if d:
                r["cells"]["alias_swap"] = f"{d['swap']:.1f} (drop {evalx.fmt_diff(d['drop'])}{', probe build' if st != 'novelhopqa' else ''})"
    table.ROWS.write_text(json.dumps(rows, indent=1))
    table.render()
    print("\n".join(md))
    return 0


def main(cmd: str) -> int:
    return {"run": cmd_run, "report": cmd_report}[cmd]()
