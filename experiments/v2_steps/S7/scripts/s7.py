"""S7: what the reader receives (MuSiQue-32K). Same reader, prompt and scoring as the rebuttal's C5 run
(Qwen3-30B-A3B-Instruct-2507, greedy, seed 42, 64 output tokens; c5_common.build_messages / score_answer).

  prep  --part dev|test   build every condition's context (reader tokens counted with the reader's tokenizer)
  read  --part dev|test   vLLM reader on GPUs 0-3 (tensor parallel 4); answers to the cache
  score --part dev|test   F1 per condition and the planned differences (documents resampled); test needs primary_S7.json

Conditions (rankings are the saved run files; no LLM at query time except the reader):
  diag_top10 / diag_gold / diag_gold_nb       plan's diagnostic (S2b top 10; gold chunks; gold + previous and next chunk)
  {sys}_{pack}_{B}  sys in bm25, cr, s2b; pack in plain (ranked chunks), nb (each chunk with its two neighbours,
                    document order, overlapping windows merged); B in 1000, 3000 reader tokens
  s2b_note_{B}      nb + one line from the memory record (linked to the chunk) that best matches the question
  cr_note_{B}       nb + the chunk's CR context sentence (the same kind of note from CR: control)
"""
import argparse, gzip, json, math, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "experiments/rebuttal/c5_end_to_end/scripts"))
import c5_common as cc
from v2 import registry, state, evalx, runs, metrics as M
from v2.scorer import tokenize

DS = "musique_32k"; CACHE = registry.CACHE / "S7"; OUT = registry.RESULTS / "S7"
READER = "Qwen/Qwen3-30B-A3B-Instruct-2507"; BUDGETS = (1000, 3000)
RUNS = {"bm25": ("S0", "bm25"), "cr": ("S0", "cr"), "s2b": ("S2b", "s2b_live")}
EXTRA = {"s1": ("S1", "bm25f_live_item_idftext"), "cr_rm3": ("S7", "cr_rm3"), "s1_rm3": ("S7", "s1_rm3"), "bm25_rm3": ("S7", "bm25_rm3")}
STOP = set("the a an of in on at to for and or is was were be by with from as that this which who whom whose what when where how did does do its it their his her he she they".split())

def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(READER)

def load(part):
    split = json.loads((registry.RESULTS / f"splits/{DS}.json").read_text())
    docs = state.load_documents(DS, split[part])
    qs = M.select(DS, part)
    gold = {r["query_id"]: r["gold_answers"] for r in cc.read_jsonl(ROOT / f"outputs/rebuttal/c5_end_to_end/contexts/{DS}/oracle.jsonl.gz")}
    rk = {k: runs.load_run(s, DS, m)["rankings"] for k, (s, m) in RUNS.items()}
    return docs, qs, gold, rk

def evidence(q):
    g = q["gold"] if isinstance(q["gold"], list) else eval(q["gold"])
    gr = q["groups"] if isinstance(q["groups"], list) else eval(q["groups"])
    return list(dict.fromkeys([*g, *[c for grp in gr for c in grp]]))

class Packer:
    def __init__(self, T):
        self.T = T; self.cache = {}
    def n(self, text):
        if text not in self.cache: self.cache[text] = len(self.T.encode(" ".join(text.split()), add_special_tokens=False)) + 4
        return self.cache[text]

HEAD = re.compile(r"doc_id=(\d)hop")

def hops(q, d):
    """hop count of the question's MuSiQue sample: the last '[Document k/20 | doc_id=Nhop...' header at or before its first evidence chunk"""
    ids, pos, text = order_of(d); ev = [c for c in evidence(q) if c in pos]
    if not ev: return None
    for i in range(min(pos[c] for c in ev), -1, -1):
        m = HEAD.findall(text[ids[i]])
        if m: return int(m[-1])
    return None

def order_of(d):
    ids = [c["id"] for c in sorted(d["chunks"], key=lambda c: int(c["step"]))]
    return ids, {c: i for i, c in enumerate(ids)}, {c["id"]: c["text"] for c in d["chunks"]}

def mem_note(d, cids, qterms):
    """best-matching linked record over the unit's chunks: 'Name (alias, alias): description' (no LLM)"""
    best, bs = None, 0.0
    for cid in cids:
        for n in d["links"].get(cid, []):
            r = d["records"].get(n)
            if not r: continue
            al = [a for a, _ in r.get("aliases", []) if a != n][:2]
            descs = [x for x, _ in r.get("descs", [])]
            head = set(tokenize(" ".join([n, *al])))
            sd = [(len(set(tokenize(x)) & qterms), x) for x in descs]
            s = 2.0 * len(head & qterms) + (max(sd)[0] if sd else 0)
            if s > bs:
                bs, best = s, (n, al, max(sd)[1] if sd else "")
    if not best: return None
    n, al, x = best
    return f"Note: {n}" + (f" (also {', '.join(al)})" if al else "") + (f": {x}" if x else "")

def rand_note(d, cids, qid):
    """placebo: a random linked record of the unit (seeded by question), same format, first description"""
    recs = [n for c in cids for n in d["links"].get(c, []) if n in d["records"]]
    if not recs: return None
    n = __import__("random").Random(f"42:{qid}:{cids[0]}").choice(sorted(set(recs))); r = d["records"][n]
    al = [a for a, _ in r.get("aliases", []) if a != n][:2]; descs = [x for x, _ in r.get("descs", [])]
    return f"Note: {n}" + (f" (also {', '.join(al)})" if al else "") + (f": {descs[0]}" if descs else "")

def cr_qnote(d, cids, qterms, max_words=30):
    """CR control matched to the memory note: the CR-context sentence of the unit with most question terms, <= 30 words"""
    best, bs = None, 0
    for c in cids:
        for sent in re.split(r"(?<=[.!?])\s+", d["cr"].get(c) or ""):
            sc = len(set(tokenize(sent)) & qterms)
            if sc > bs: bs, best = sc, sent
    return ("Note: " + " ".join(best.split()[:max_words])) if best else None

def pack(q, d, ranking, budget, mode, P, note=None):
    ids, pos, text = order_of(d); qterms = set(tokenize(q["question"])) - STOP
    taken, units, used = set(), [], 0
    for c in ranking:
        if c not in pos or c in taken: continue
        if mode == "plain": unit = [c]
        else:
            i = pos[c]; unit = [x for x in ids[max(0, i - 1): i + 2] if x not in taken]
            if mode == "dir":  # entity boundary: drop a neighbour that links only to records other than the hit's
                R = set(d["links"].get(c, []))
                unit = [x for x in unit if x == c or not d["links"].get(x) or not R or (set(d["links"][x]) & R)]
        t = " ".join(text[x] for x in unit)
        if note == "mem":
            nt = mem_note(d, unit, qterms); t = (nt + "\n" + t) if nt else t
        elif note == "cr":
            nt = d["cr"].get(c); t = (f"Context: {nt}\n" + t) if nt else t
        elif note == "rand":
            nt = rand_note(d, unit, q["query_id"]); t = (nt + "\n" + t) if nt else t
        elif note == "crq":
            nt = cr_qnote(d, unit, qterms); t = (nt + "\n" + t) if nt else t
        k = P.n(t)
        if budget and used + k > budget: continue
        units.append({"id": c, "chunks": unit, "text": t}); used += k; taken.update(unit)
        if budget and used >= budget - 20: break
    return units, used

def conditions(q, d, rk, P, part):
    """Final S7 design (loop rounds 1-3, judge must-fixes; fixed in primary_S7.json before any reader call)."""
    out = {}
    ev = evidence(q); ids, pos, text = order_of(d)
    one = lambda cs: [{"id": c, "chunks": [c], "text": text[c]} for c in cs]
    evs = [c for c in sorted(ev, key=lambda c: pos.get(c, 0)) if c in text]
    s2 = rk["s2b"][q["query_id"]]
    # plan's diagnostic
    out["diag_top10"] = one([c for c in s2[:10] if c in pos])
    out["diag_gold"] = one(evs)
    g_nb, taken = [], set()
    for c in evs:
        i = pos[c]; u = [x for x in ids[max(0, i - 1): i + 2] if x not in taken]
        if u: g_nb.append({"id": c, "chunks": u, "text": " ".join(text[x] for x in u)}); taken.update(u)
    out["diag_gold_nb"] = g_nb
    # noise ceiling: gold + a system's top-ranked non-gold chunks filled to 3K, document order (S2b and CR)
    for sysn in ("s2b", "cr"):
        used, keep = sum(P.n(text[c]) for c in evs), list(evs)
        for c in rk[sysn][q["query_id"]]:
            if c in pos and c not in set(keep) and used + P.n(text[c]) <= 3000: keep.append(c); used += P.n(text[c])
            if used >= 2980: break
        out[f"g2_{sysn}"] = one(sorted(keep, key=lambda c: pos[c]))
    # coverage to F1 at 3K (raw chunk text only)
    systems = ["s2b", "s1", "cr", "cr_rm3", "bm25"] + (["s6"] if part == "test" else [])
    for sysn in systems:
        for mode in ("plain", "nb"):
            out[f"{sysn}_{mode}_3000"] = pack(q, d, rk[sysn][q["query_id"]], 3000, mode, P)[0]
    # plan's controls at 1K and the plan's note (the note conditions are the only ones with index-time text)
    for sysn in ("s2b", "cr", "bm25"):
        out[f"{sysn}_nb_1000"] = pack(q, d, rk[sysn][q["query_id"]], 1000, "nb", P)[0]
    out["s2b_note_3000"] = pack(q, d, s2, 3000, "nb", P, note="mem")[0]
    out["cr_note_3000"] = pack(q, d, rk["cr"][q["query_id"]], 3000, "nb", P, note="cr")[0]
    return out

def conditions_x(q, d, rk, P, part):
    """exploratory controls added after the dev results (not in primary_S7.json): placebo memory note, question-matched CR note"""
    return {"s2b_rnote_3000": pack(q, d, rk["s2b"][q["query_id"]], 3000, "nb", P, note="rand")[0],
            "cr_qnote_3000": pack(q, d, rk["cr"][q["query_id"]], 3000, "nb", P, note="crq")[0]}

def prep(part):
    xp = part.endswith("_x"); split_part = part[:-2] if xp else part
    docs, qs, gold, rk = load(split_part); P = Packer(tok()); rows = []
    for k, (st, m) in EXTRA.items(): rk[k] = runs.load_run(st, DS, m)["rankings"]
    if split_part == "test": rk["s6"] = runs.load_run("S6", DS, "s6_s2b_live")["rankings"]
    for q in qs:
        d = docs[q["doc_id"]]; ev = set(evidence(q)); s2_top10 = set(rk["s2b"][q["query_id"]][:10]); hp = hops(q, d)
        for cond, units in (conditions_x if xp else conditions)(q, d, rk, P, split_part).items():
            inctx = {x for u in units for x in u["chunks"]}
            if "note" not in cond:  # audit: the reader sees raw chunk text only
                assert all(u["text"] == " ".join(order_of(d)[2][x] for x in u["chunks"]) for u in units), cond
            flat = [x for u in units for x in u["chunks"]]
            gold_pos = [i for i, x in enumerate(flat) if x in ev]
            msgs = cc.build_messages(q["question"], [{"text": u["text"]} for u in units])
            rows.append({"query_id": q["query_id"], "doc_id": q["doc_id"], "question": q["question"], "gold_answers": gold[q["query_id"]],
                         "condition": cond, "messages": msgs, "n_units": len(units), "context_tokens": sum(P.n(u["text"]) for u in units),
                         "all_evidence_in_context": bool(ev) and ev <= inctx, "all_evidence_in_s2b_top10": bool(ev) and ev <= s2_top10, "hops": hp,
                         "n_chunks": len(flat), "n_distinct": len(set(flat)), "first_gold_pos": gold_pos[0] if gold_pos else None})
    CACHE.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE / f"contexts_{part}.jsonl.gz", "wt") as h:
        for r in rows: h.write(json.dumps(r) + "\n")
    by = defaultdict(list)
    for r in rows: by[r["condition"]].append(r)
    for c, rs in by.items():
        fg = [r["first_gold_pos"] for r in rs if r["first_gold_pos"] is not None]
        print(f"{c:18s} chunks {np.mean([r['n_chunks'] for r in rs]):5.1f} distinct {np.mean([r['n_distinct'] for r in rs]):5.1f} first gold at {np.mean(fg) if fg else -1:5.1f} |", end=" ")
        print(f"n {len(rs)} tokens {np.mean([r['context_tokens'] for r in rs]):7.0f} units {np.mean([r['n_units'] for r in rs]):5.1f} evidence {100*np.mean([r['all_evidence_in_context'] for r in rs]):5.1f}", flush=True)

def read(part):
    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in gzip.open(CACHE / f"contexts_{part}.jsonl.gz", "rt")]
    llm = LLM(model=READER, tensor_parallel_size=4, max_model_len=32768, seed=42, gpu_memory_utilization=0.85)
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=64, seed=42)
    outs = llm.chat([r["messages"] for r in rows], sp, use_tqdm=True)
    with gzip.open(CACHE / f"answers_{part}.jsonl.gz", "wt") as h:
        for r, o in zip(rows, outs):
            text = o.outputs[0].text
            h.write(json.dumps({k: r[k] for k in ("query_id", "doc_id", "condition", "gold_answers", "context_tokens", "all_evidence_in_context", "all_evidence_in_s2b_top10", "hops")}
                               | {"output": text, "prompt_tokens": len(o.prompt_token_ids), "finish": o.outputs[0].finish_reason} | cc.score_answer(text, r["gold_answers"])) + "\n")
    print(f"[S7] {len(rows)} reader calls; prompt tokens {sum(len(o.prompt_token_ids) for o in outs)}", flush=True)

PRIMARY = {"C1": ("s2b_nb_3000", "cr_nb_3000"), "C2": ("s2b_plain_3000", "cr_plain_3000"),
           "C3": ("s2b_nb_3000", "cr_rm3_nb_3000"), "C4": ("s2b_nb_3000", "s1_nb_3000")}
SECONDARY = ([("diag_gold", "diag_top10", "sub"), ("diag_gold_nb", "diag_top10", "sub"), ("diag_gold_nb", "diag_gold", "all"),
              ("diag_gold", "g2_s2b", "all"), ("diag_gold", "g2_cr", "all"), ("g2_s2b", "g2_cr", "all")]
             + [(f"{s}_nb_3000", f"{s}_plain_3000", "all") for s in ("s2b", "s1", "cr", "cr_rm3", "bm25")]
             + [("s2b_note_3000", "s2b_nb_3000", "all"), ("cr_note_3000", "cr_nb_3000", "all"), ("s2b_note_3000", "cr_note_3000", "all"),
                ("s2b_nb_3000", "bm25_nb_3000", "all"), ("cr_nb_3000", "bm25_nb_3000", "all"),
                ("s2b_nb_1000", "cr_nb_1000", "all"), ("s2b_nb_1000", "bm25_nb_1000", "all"), ("cr_nb_1000", "bm25_nb_1000", "all")])
NONINF = {"S6": ("s6_nb_3000", "cr_nb_3000", -1.0)}  # test only: S6 (cheap build) non-inferior to CR within 1 F1 (one-sided 95%)

def lower5(a, b, docs, n_boot=evalx.N_BOOT, seed=evalx.SEED):
    """one-sided 95% lower bound of mean(a - b) in points, documents resampled (same scheme as evalx.cluster_bootstrap_diff)"""
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100.0; g = defaultdict(list)
    for i, x in enumerate(docs): g[x].append(i)
    keys = sorted(g); sums = np.array([d[g[k]].sum() for k in keys]); cnts = np.array([len(g[k]) for k in keys], float)
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(n_boot, len(keys)))
    return float(np.percentile(sums[idx].sum(1) / cnts[idx].sum(1), 5))

def score(part):
    if part == "test":
        assert (OUT / "primary_S7.json").exists(), "write and hash primary_S7.json before any test number"
    A = defaultdict(dict)
    for l in gzip.open(CACHE / f"answers_{part}.jsonl.gz", "rt"):
        r = json.loads(l); A[r["condition"]][r["query_id"]] = r
    qids = sorted(A["diag_top10"]); sub = [i for i in qids if A["diag_top10"][i]["all_evidence_in_s2b_top10"]]
    F = lambda c, ids: [A[c][i]["f1"] for i in ids]; D = lambda ids: [A["diag_top10"][i]["doc_id"] for i in ids]
    res = {"part": part, "n": len(qids), "n_all_gold_in_s2b_top10": len(sub), "n_by_hops": {str(h): sum(A["diag_top10"][i]["hops"] == h for i in qids) for h in (2, 3, 4)},
           "conditions": {}, "primary": {}, "secondary": {}, "noninferiority": {}, "discordant": {}}
    for c in sorted(A):
        res["conditions"][c] = {"f1": round(100 * np.mean(F(c, qids)), 2), "f1_sub": round(100 * np.mean(F(c, sub)), 2),
                                "evidence": round(100 * np.mean([A[c][i]["all_evidence_in_context"] for i in qids]), 1),
                                "tokens": round(float(np.mean([A[c][i]["context_tokens"] for i in qids]))),
                                "f1_by_hops": {str(h): round(100 * np.mean([A[c][i]["f1"] for i in qids if A[c][i]["hops"] == h]), 2) for h in (2, 3, 4)},
                                "evidence_by_hops": {str(h): round(100 * np.mean([A[c][i]["all_evidence_in_context"] for i in qids if A[c][i]["hops"] == h]), 1) for h in (2, 3, 4)}}
        print(f"{c:16s} F1 {res['conditions'][c]['f1']:5.1f} (all-gold-in-top10 subset {res['conditions'][c]['f1_sub']:5.1f})  evidence {res['conditions'][c]['evidence']:5.1f}  tokens {res['conditions'][c]['tokens']:5d}  by hops {res['conditions'][c]['f1_by_hops']}", flush=True)
    ps = {}
    for k, (a, b) in PRIMARY.items():
        bs = evalx.cluster_bootstrap_diff(F(a, qids), F(b, qids), D(qids)); ps[k] = bs["p_two_sided"]
        cov = evalx.mcnemar_exact([A[a][i]["all_evidence_in_context"] for i in qids], [A[b][i]["all_evidence_in_context"] for i in qids])
        res["primary"][k] = {"a": a, "b": b, "diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"], "p": bs["p_two_sided"], "coverage_mcnemar": cov,
                             "by_hops": {str(h): round(100 * (np.mean([A[a][i]["f1"] for i in qids if A[a][i]["hops"] == h]) - np.mean([A[b][i]["f1"] for i in qids if A[b][i]["hops"] == h])), 2) for h in (2, 3, 4)}}
    for k, ph in evalx.holm(ps).items(): res["primary"][k]["p_holm"] = ph
    for k, v in res["primary"].items():
        print(f"PRIMARY {k} {v['a']} - {v['b']}: {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] Holm p {v['p_holm']:.3f}; by hops {v['by_hops']}; coverage McNemar {v['coverage_mcnemar']}", flush=True)
    for a, b, on in SECONDARY:
        if a in A and b in A:
            ids = sub if on == "sub" else qids
            bs = evalx.cluster_bootstrap_diff(F(a, ids), F(b, ids), D(ids))
            res["secondary"][f"{a} - {b} ({on})"] = {"diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"]}
            print(f"secondary {a:15s} - {b:15s} ({on}) {evalx.fmt_diff(bs)}", flush=True)
    for k, (a, b, m) in NONINF.items():
        if a in A:
            bs = evalx.cluster_bootstrap_diff(F(a, qids), F(b, qids), D(qids)); lo90 = lower5(F(a, qids), F(b, qids), D(qids))
            res["noninferiority"][k] = {"a": a, "b": b, "margin": m, "diff": bs["diff"], "lo95": bs["lo"], "hi95": bs["hi"], "one_sided_lower_95": lo90,
                                        "noninferior": (lo90 is not None and lo90 > m)}
            print(f"NONINF {k} {a} - {b}: {bs['diff']:+.2f}, one-sided 95% lower bound {lo90}, margin {m}", flush=True)
    # mechanism only (sets chosen by coverage, so the F1 gap there follows by construction)
    ca = lambda c, i: A[c][i]["all_evidence_in_context"]
    sets = {"a_s2b_only": [i for i in qids if ca("s2b_nb_3000", i) and not ca("cr_nb_3000", i)], "b_cr_only": [i for i in qids if ca("cr_nb_3000", i) and not ca("s2b_nb_3000", i)],
            "both": [i for i in qids if ca("s2b_nb_3000", i) and ca("cr_nb_3000", i)], "neither": [i for i in qids if not ca("s2b_nb_3000", i) and not ca("cr_nb_3000", i)]}
    for k, ids in sets.items():
        if ids:
            dd = [A["s2b_nb_3000"][i]["f1"] - A["cr_nb_3000"][i]["f1"] for i in ids]
            res["discordant"][k] = {"n": len(ids), "diff": round(100 * np.mean(dd), 2), "by_hops": {str(h): [sum(A[c][i]["hops"] == h for i in ids) for c in ("diag_top10",)][0] for h in (2, 3, 4)}}
            print(f"set {k:10s} n {len(ids):3d}  S2b - CR F1 {100*np.mean(dd):+6.2f}", flush=True)
    (OUT / f"scores_{part}.json").write_text(json.dumps(res, indent=1, default=float))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prep", "read", "score"]); ap.add_argument("--part", default="dev")
    a = ap.parse_args(); {"prep": prep, "read": read, "score": score}[a.cmd](a.part)
