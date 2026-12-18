#!/usr/bin/env python3
"""Dev queries that flip between v1 fusion and S1 (HR@10), both directions, with what they have in common.
Dev split only. Writes results/v2_steps/S1b/flips_<dataset>.md and .json."""
from __future__ import annotations
import json, sys
import numpy as np
from v2 import evalx, metrics as M, registry, state
from v2.registry import RESULTS
from v2.scorer import DocIndex, query_terms, rank, tokenize

ds = sys.argv[1] if len(sys.argv) > 1 else "novelhopqa"
primary = json.loads((RESULTS / "primary.json").read_text())
S1 = primary["s1_method"]; W = primary["settings"][S1]
qs = M.select(ds, "dev")
v1 = M._rankings("S0", ds, "v1_live"); s1 = M._rankings("S1", ds, S1); bm = M._rankings("S0", ds, "bm25")
docs = {}
rows = []
for q in qs:
    a, b = evalx.hit(q, v1[q["query_id"]], 10), evalx.hit(q, s1[q["query_id"]], 10)
    d = docs.setdefault(q["doc_id"], state.read_state(registry.state_dir(ds) / f"{q['doc_id']}.json.gz"))
    golds = list(q["gold"]) or [c for g in q["groups"] for c in g]
    links = [n for g in golds for n in d["links"].get(g, [])]
    ndesc = [len(d["records"][n]["descs"]) for n in links if n in d["records"]]
    reach = {}
    for cid, names in d["links"].items():
        for n in names: reach[n] = reach.get(n, 0) + 1
    qt = set(tokenize(q["question"]))
    gold_text = set(t for g in golds for c in d["chunks"] if c["id"] == g for t in tokenize(c["text"]))
    names_in_q = [n for n in d["records"] if set(tokenize(n)) and set(tokenize(n)) <= qt]
    rows.append({
        "query_id": q["query_id"], "doc": q["doc_id"], "question": q["question"], "v1": a, "s1": b, "bm25": evalx.hit(q, bm[q["query_id"]], 10),
        "rank_v1": evalx.gold_rank(q, v1[q["query_id"]]), "rank_s1": evalx.gold_rank(q, s1[q["query_id"]]),
        "q_len": len(tokenize(q["question"])), "n_gold": len(golds), "multi": not q["gold"],
        "gold_links": len(links), "gold_max_desc": max(ndesc, default=0), "gold_max_reach": max((reach.get(n, 0) for n in links), default=0),
        "q_overlap_gold_text": len(qt & gold_text) / max(1, len(qt)), "names_in_query": len(names_in_q),
    })
rows_np = {k: np.array([r[k] for r in rows], float) for k in ("q_len", "n_gold", "gold_links", "gold_max_desc", "gold_max_reach", "q_overlap_gold_text", "names_in_query")}
grp = {"lost (v1 hit, S1 miss)": [r for r in rows if r["v1"] and not r["s1"]], "gained (S1 hit, v1 miss)": [r for r in rows if r["s1"] and not r["v1"]],
       "both hit": [r for r in rows if r["v1"] and r["s1"]], "both miss": [r for r in rows if not r["v1"] and not r["s1"]]}
md = [f"# Flips between v1 fusion and S1 on {registry.LABELS[ds]} dev (HR@10)", "", f"S1 = `{S1}` at {W}; {len(qs)} dev queries.", "",
      "| group | n | query tokens | gold chunks | records linked to gold | max descriptions of a gold record | max chunks reached by a gold record | share of query tokens in gold text | record names in query | BM25 hit |", "|---|---|---|---|---|---|---|---|---|---|"]
for g, rs in grp.items():
    if not rs: md.append(f"| {g} | 0 |" + " |" * 8); continue
    m = lambda k: np.median([r[k] for r in rs])
    md.append(f"| {g} | {len(rs)} | {m('q_len'):.0f} | {np.mean([r['n_gold'] for r in rs]):.2f} | {m('gold_links'):.0f} | {m('gold_max_desc'):.0f} | {m('gold_max_reach'):.0f} | {np.mean([r['q_overlap_gold_text'] for r in rs]):.2f} | {np.mean([r['names_in_query'] for r in rs]):.2f} | {100*np.mean([r['bm25'] for r in rs]):.0f}% |")
md += ["", "Medians, except gold chunks, overlap and names (means) and BM25 hit (share).", "", "## Lost queries (v1 hit, S1 miss)", "", "| doc | question | rank v1 | rank S1 | BM25 hit |", "|---|---|---|---|---|"]
md += [f"| {r['doc']} | {r['question'][:110]} | {r['rank_v1']} | {r['rank_s1']} | {'yes' if r['bm25'] else 'no'} |" for r in grp["lost (v1 hit, S1 miss)"]]
md += ["", "## Gained queries (S1 hit, v1 miss)", "", "| doc | question | rank v1 | rank S1 | BM25 hit |", "|---|---|---|---|---|"]
md += [f"| {r['doc']} | {r['question'][:110]} | {r['rank_v1']} | {r['rank_s1']} | {'yes' if r['bm25'] else 'no'} |" for r in grp["gained (S1 hit, v1 miss)"]]
by_doc = {}
for r in rows:
    k = by_doc.setdefault(r["doc"], [0, 0, 0]); k[0] += 1; k[1] += r["v1"] and not r["s1"]; k[2] += r["s1"] and not r["v1"]
md += ["", "## Per document (dev)", "", "| doc | queries | lost | gained |", "|---|---|---|---|"] + [f"| {d} | {v[0]} | {v[1]} | {v[2]} |" for d, v in sorted(by_doc.items())]
out = RESULTS / "S1b"; out.mkdir(parents=True, exist_ok=True)
(out / f"flips_{ds}.md").write_text("\n".join(md) + "\n"); (out / f"flips_{ds}.json").write_text(json.dumps(rows, indent=1))
print("\n".join(md))
