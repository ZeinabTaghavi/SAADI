"""S7 second loop: budget-filled sentence pruning over a pool (idea A) and on a neighbour pool (idea B).
Rule (results/v2_steps/S7/primary_S7p.json): the ranking's top HEAD chunks whole; a pool of the next ranked chunks
(or neighbour units) up to POOL raw tokens, split into sentences (a sentence that starts with a pronoun or "The" stays
with its predecessor); each sentence scored by a keep-set; sentences taken by score, then chunk rank, then position,
until the budget; shown grouped by unit in rank order, document order inside a unit. No LLM call; no gold in any context.
  prep --part dev|test     write contexts_{part}_p.jsonl.gz (the S7 reader reads them: s7.py read --part {part}_p)
  gate --part dev          free diagnostics per arm (answer string kept, gold-chunk words kept), no reader call
  score --part dev|test    contrasts (reader answers of {part}_p plus the cached S7 conditions)"""
import argparse, gzip, json, random, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "S2/scripts"))
import s7
import c5_common as cc
from v2 import registry, evalx
from v2.scorer import tokenize
from v2.hop import build_graph, expansions, form_tokens, usable

PB = json.loads((registry.RESULTS / "S2/primary_S2b.json").read_text())["setting"]; OWN = ("alias_of_pivot", "named_in_pivot_desc")
SPL = re.compile(r"(?<=[.!?])\s+"); CONT = re.compile(r"^(He|She|It|They|The|His|Her|Its|This|These|Their)\b")
HEAD, POOL, BUDGET = 3, 6000, 3000
_G = {}

def keysets(q, d, pool_chunks):
    """question-matched record forms (weight 2), hop forms (weight 1), and the placebo: the same number of random records
    linked to pool chunks that are neither (seeded by question)."""
    qt = set(tokenize(q["question"])) - s7.STOP; qrec, qforms = set(), set()
    for n, r in d["records"].items():
        fs = [f for f in [form_tokens(n)] + [form_tokens(a) for a, _ in r.get("aliases", [])] if usable(f)]
        if any(set(f) & qt for f in fs): qrec.add(n); qforms.update(fs)
    if d["doc_id"] not in _G: _G[d["doc_id"]] = build_graph(d)
    hop = expansions(_G[d["doc_id"]], q["question"], max_names=PB["n"], max_reach=PB["R"], kinds=OWN)
    hforms = {tuple(e["tokens"]) for e in hop}; hrec = {e.get("record") for e in hop}
    cand = sorted({n for c in pool_chunks for n in d["links"].get(c, []) if n in d["records"] and n not in qrec and n not in hrec})
    rng = random.Random(f"42:{q['query_id']}")
    def forms_of(names):
        out = set()
        for n in names:
            r = d["records"][n]; out.update(f for f in [form_tokens(n)] + [form_tokens(a) for a, _ in r.get("aliases", [])] if usable(f))
        return out
    k1 = min(len(qrec), len(cand)); r1 = rng.sample(cand, k1); rest = [n for n in cand if n not in r1]
    k2 = min(len(hrec - {None}), len(rest)); r2 = rng.sample(rest, k2)
    return qt, qforms, hforms, forms_of(r1), forms_of(r2)

def sent_groups(text):
    out = []
    for s in [s for s in SPL.split(text) if s.strip()]:
        if out and CONT.match(s.strip()): out[-1] += " " + s
        else: out.append(s)
    return out

def score_sent(s, mode, K):
    qt, qf, hf, rf1, rf2 = K; st = set(tokenize(s)); qq = len(st & qt) >= 2
    if mode == "qterm": return 1 * qq
    a, b = (qf, hf) if mode == "mem" else (rf1, rf2)
    return 2 * any(set(f) <= st for f in a) + 1 * any(set(f) <= st for f in b) + 1 * qq

def prune_pack(q, d, ranking, P, mode, pool="plain", budget=BUDGET, pool_tokens=POOL, keep_frac=None, pool_ids=None):
    """mode: mem | rand | qterm. pool: plain (ranked chunks) or nb (each with its neighbours). keep_frac: no-refill
    variant: the pool is pool_ids (S2b plain's own chunks beyond the head) and the budget is head + keep_frac of it."""
    ids, pos, text = s7.order_of(d); taken, head = set(), []
    rk = [c for c in ranking if c in pos]
    for c in rk:
        if len(head) == HEAD: break
        head.append({"id": c, "chunks": [c], "text": text[c]}); taken.add(c)
    used = sum(P.n(u["text"]) for u in head)
    units, raw = [], 0
    for c in (pool_ids if pool_ids is not None else rk):
        if c in taken: continue
        if pool == "plain": unit = [c]
        else: i = pos[c]; unit = [x for x in ids[max(0, i - 1): i + 2] if x not in taken]
        t = " ".join(text[x] for x in unit); k = P.n(t)
        if pool_ids is None and raw + k > pool_tokens: break
        units.append({"id": c, "chunks": unit, "text": t}); taken.update(unit); raw += k
    K = keysets(q, d, [x for u in units for x in u["chunks"]])
    cand = []
    for ui, u in enumerate(units):
        for si, s in enumerate(sent_groups(u["text"])):
            cand.append((-score_sent(s, mode, K), ui, si, s, P.n(s) - 4))
    cap = budget if keep_frac is None else used + int(keep_frac * sum(P.n(u["text"]) for u in units))
    chosen = defaultdict(list)
    for sc, ui, si, s, k in sorted(cand):
        extra = k + (4 if ui not in chosen else 0)
        if used + extra > cap: continue
        chosen[ui].append((si, s)); used += extra
    out = list(head)
    for ui in sorted(chosen):
        u = units[ui]; out.append({"id": u["id"], "chunks": u["chunks"], "text": " ".join(s for _, s in sorted(chosen[ui])), "pruned": True})
    return out, used

def trunc_pack(q, d, ranking, P, target):
    """rank truncation: S2b plain cut by rank to the target token count"""
    units, used = s7.pack(q, d, ranking, 3000, "plain", P); out = []; u2 = 0
    for u in units:
        k = P.n(u["text"])
        if u2 + k > target: break
        out.append(u); u2 += k
    return out, u2

def conditions(q, d, rk, P):
    s2, cr = rk["s2b"][q["query_id"]], rk["cr"][q["query_id"]]; out = {}
    for m, tag in (("mem", "pm"), ("rand", "pr"), ("qterm", "pq")):
        out[f"s2b_{tag}"] = prune_pack(q, d, s2, P, m)[0]
    for m, tag in (("mem", "pm"), ("qterm", "pq")):
        out[f"cr_{tag}"] = prune_pack(q, d, cr, P, m)[0]
    plain, _ = s7.pack(q, d, s2, 3000, "plain", P)
    nr, nr_used = prune_pack(q, d, s2, P, "mem", pool_ids=[x for u in plain[HEAD:] for x in u["chunks"]], keep_frac=0.5)
    out["s2b_pm_norefill"] = nr; out["s2b_trunc"] = trunc_pack(q, d, s2, P, nr_used)[0]
    for m, tag in (("mem", "nbpm"), ("rand", "nbpr")):
        out[f"s2b_{tag}"] = prune_pack(q, d, s2, P, m, pool="nb")[0]
    return out

def gate(part):
    docs, qs, gold, rk = s7.load(part); P = s7.Packer(s7.tok())
    norm = lambda t: " " + " ".join(cc.normalize_answer(t).split()) + " "
    S = defaultdict(lambda: defaultdict(list))
    for q in qs:
        d = docs[q["doc_id"]]; ev = set(s7.evidence(q)); text = s7.order_of(d)[2]; g = [norm(x) for x in gold[q["query_id"]] if x.strip()]
        conds = conditions(q, d, rk, P)
        conds["s2b_plain_3000"] = s7.pack(q, d, rk["s2b"][q["query_id"]], 3000, "plain", P)[0]
        conds["cr_plain_3000"] = s7.pack(q, d, rk["cr"][q["query_id"]], 3000, "plain", P)[0]
        conds["s2b_nb_3000"] = s7.pack(q, d, rk["s2b"][q["query_id"]], 3000, "nb", P)[0]
        for c, units in conds.items():
            t = " ".join(u["text"] for u in units); S[c]["tokens"].append(sum(P.n(u["text"]) for u in units))
            S[c]["answer"].append(any(x in norm(t) for x in g))
            gw = sum(len(text[x].split()) for x in ev); kw = sum(len(u["text"].split()) for u in units if set(u["chunks"]) & ev and not u.get("pruned")) + \
                 sum(len(u["text"].split()) * len(set(u["chunks"]) & ev) / len(u["chunks"]) for u in units if u.get("pruned") and set(u["chunks"]) & ev)
            S[c]["gold_words"].append(min(1.0, kw / gw) if gw else 0.0)
            S[c]["non_gold_share"].append(1 - min(1.0, kw / max(1, len(t.split()))))
    res = {c: {k: round(100 * float(np.mean(v)), 1) if k != "tokens" else round(float(np.mean(v))) for k, v in m.items()} for c, m in S.items()}
    for c, r in sorted(res.items()): print(f"{c:18s} tokens {r['tokens']:5d}  answer string in context {r['answer']:5.1f}%  gold-chunk words kept {r['gold_words']:5.1f}%  non-gold share {r['non_gold_share']:5.1f}%")
    (s7.OUT / f"prune_gate_{part}.json").write_text(json.dumps(res, indent=1))
    return res

def prep(part):
    docs, qs, gold, rk = s7.load(part); P = s7.Packer(s7.tok()); rows = []
    for q in qs:
        d = docs[q["doc_id"]]; ev = set(s7.evidence(q)); hp = s7.hops(q, d); s2_top10 = set(rk["s2b"][q["query_id"]][:10])
        for cond, units in conditions(q, d, rk, P).items():
            inctx = {x for u in units for x in u["chunks"]}
            msgs = cc.build_messages(q["question"], [{"text": u["text"]} for u in units])
            rows.append({"query_id": q["query_id"], "doc_id": q["doc_id"], "question": q["question"], "gold_answers": gold[q["query_id"]], "condition": cond, "messages": msgs,
                         "n_units": len(units), "context_tokens": sum(P.n(u["text"]) for u in units), "all_evidence_in_context": bool(ev) and ev <= inctx,
                         "all_evidence_in_s2b_top10": bool(ev) and ev <= s2_top10, "hops": hp})
    with gzip.open(s7.CACHE / f"contexts_{part}_p.jsonl.gz", "wt") as h:
        for r in rows: h.write(json.dumps(r) + "\n")
    print(f"[S7p] {part}: {len(rows)} contexts", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prep", "gate", "score"]); ap.add_argument("--part", default="dev"); a = ap.parse_args()
    sys.argv = ["x"]
    {"prep": prep, "gate": gate}.get(a.cmd, lambda p: None)(a.part)

if __name__ == "__main__":
    main()
