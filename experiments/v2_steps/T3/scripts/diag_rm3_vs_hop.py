"""Target 3 diagnostic (dev only): S1 + RM3 vs S1 + hop on QASPER-64K (and MuSiQue-32K for contrast)."""
import json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "experiments/v2_steps/S2/scripts")
from s2 import rm3_terms, s1_setting
from v2 import state, registry, metrics as M, evalx
from v2.scorer import DocIndex, active_fields, query_terms, rank, tokenize
from v2.hop import build_graph, expansions, pivots

p2 = json.loads((registry.RESULTS / "S2/primary_S2.json").read_text())["settings"]
w1, spec = s1_setting(); fields = active_fields(w1); idf = ("text",)
out = {}
for ds in ("qasper_64k", "musique_32k"):
    qs = M.select(ds, "dev"); docs = state.load_documents(ds, sorted({q["doc_id"] for q in qs}))
    stats = Counter(); kinds = Counter(); rm3_words = Counter(); hop_names = Counter(); ex = []
    for q in qs:
        doc = docs[q["doc_id"]]; idx = DocIndex(doc, records="live", desc_mode=spec["desc_mode"]); g = build_graph(doc)
        qt0 = query_terms(q["question"]); s0 = idx.components(qt0, fields, idf).chunk_scores(w1)
        r0 = evalx.gold_rank(q, [idx.chunk_ids[i] for i in rank(s0)])
        terms = rm3_terms(idx, s0, set(tokenize(q["question"])), p2["rm3_s1"]["fb"])
        qt = dict(qt0); [qt.__setitem__(t, p2["rm3_s1"]["lam"] * v) for t, v in terms]
        r1 = evalx.gold_rank(q, [idx.chunk_ids[i] for i in rank(idx.components(qt, fields, idf).chunk_scores(w1))])
        pv = pivots(g, q["question"]); ex_h = expansions(g, q["question"])
        stats["pivot"] += bool(pv); stats["names_added"] += len(ex_h)
        # where do RM3 terms come from: present in gold text?
        gold = list(q["gold"]) or [c for grp in q["groups"] for c in grp]
        byid = {c["id"]: c for c in doc["chunks"]}
        gt = set().union(*[set(tokenize(byid[x]["text"])) for x in gold if x in byid]) if gold else set()
        in_gold = sum(t in gt for t, _ in terms)
        stats["rm3_terms"] += len(terms); stats["rm3_in_gold"] += in_gold
        stats["hop_names_in_gold"] += sum(any(t in gt for t in e["tokens"]) for e in ex_h)
        if r1 <= 10 < r0: stats["rm3_gain"] += 1; ex.append((q["question"][:80], [t for t, _ in terms][:8]))
        if r0 <= 10 < r1: stats["rm3_loss"] += 1
        # is gold already in the top-10 feedback set? (RM3 then pulls in its own words)
        top = set(idx.chunk_ids[i] for i in rank(s0, p2["rm3_s1"]["fb"]))
        stats["gold_in_feedback"] += bool(top & set(gold))
        for t, _ in terms: rm3_words[t] += 1
        for e in ex_h: hop_names[" ".join(e["tokens"])] += 1
    out[ds] = {"n": len(qs), **dict(stats), "top_rm3_words": rm3_words.most_common(15), "top_hop_names": hop_names.most_common(10), "gain_examples": ex[:5]}
    print(ds, json.dumps(out[ds]), flush=True)
(registry.RESULTS / "T3").mkdir(exist_ok=True)
(registry.RESULTS / "T3/diag_rm3_vs_hop.json").write_text(json.dumps(out, indent=1))
