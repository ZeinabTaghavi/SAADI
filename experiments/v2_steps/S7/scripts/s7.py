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

def pack(q, d, ranking, budget, mode, P, note=None):
    ids, pos, text = order_of(d); qterms = set(tokenize(q["question"])) - STOP
    taken, units, used = set(), [], 0
    for c in ranking:
        if c not in pos or c in taken: continue
        if mode == "plain": unit = [c]
        else:
            i = pos[c]; unit = [x for x in ids[max(0, i - 1): i + 2] if x not in taken]
        t = " ".join(text[x] for x in unit)
        if note == "mem":
            nt = mem_note(d, unit, qterms); t = (nt + "\n" + t) if nt else t
        elif note == "cr":
            nt = d["cr"].get(c); t = (f"Context: {nt}\n" + t) if nt else t
        k = P.n(t)
        if budget and used + k > budget: continue
        units.append({"id": c, "chunks": unit, "text": t}); used += k; taken.update(unit)
        if budget and used >= budget - 20: break
    return units, used

def conditions(q, d, rk, P):
    out = {}
    ev = evidence(q); ids, pos, text = order_of(d)
    s2 = rk["s2b"][q["query_id"]]
    out["diag_top10"] = [{"id": c, "chunks": [c], "text": text[c]} for c in s2[:10]]
    out["diag_gold"] = [{"id": c, "chunks": [c], "text": text[c]} for c in sorted(ev, key=lambda c: pos.get(c, 0)) if c in text]
    g_nb, taken = [], set()
    for c in sorted(ev, key=lambda c: pos.get(c, 0)):
        if c not in pos: continue
        i = pos[c]; u = [x for x in ids[max(0, i - 1): i + 2] if x not in taken]
        if u: g_nb.append({"id": c, "chunks": u, "text": " ".join(text[x] for x in u)}); taken.update(u)
    out["diag_gold_nb"] = g_nb
    # widened diagnostic (S7 loop, idea 0): count vs hardness vs order of distractors
    one = lambda cs: [{"id": c, "chunks": [c], "text": text[c]} for c in cs]
    evs = [c for c in sorted(ev, key=lambda c: pos.get(c, 0)) if c in text]
    rng = __import__("random").Random(f"42:{q['query_id']}")
    sh = evs[:]; rng.shuffle(sh); out["diag_gold_shuffled"] = one(sh)
    pool = [c for c in ids if c not in set(evs)]
    for k in (2, 5):
        out[f"diag_gold_rand{k}"] = one(sorted(evs + rng.sample(pool, k), key=lambda c: pos[c]))
    hard = [c for c in s2 if c not in set(evs) and c in pos][: max(0, 10 - len(evs))]
    out["diag_gold_hard"] = one(sorted(evs + hard, key=lambda c: pos[c]))
    out["diag_top10_docorder"] = one(sorted([c for c in s2[:10] if c in pos], key=lambda c: pos[c]))
    for B in BUDGETS:
        for sysn in RUNS:
            for mode in ("plain", "nb"):
                out[f"{sysn}_{mode}_{B}"] = pack(q, d, rk[sysn][q["query_id"]], B, mode, P)[0]
        out[f"s2b_note_{B}"] = pack(q, d, s2, B, "nb", P, note="mem")[0]
        out[f"cr_note_{B}"] = pack(q, d, rk["cr"][q["query_id"]], B, "nb", P, note="cr")[0]
    return out

def prep(part):
    docs, qs, gold, rk = load(part); P = Packer(tok()); rows = []
    for q in qs:
        d = docs[q["doc_id"]]; ev = set(evidence(q)); s2_top10 = set(rk["s2b"][q["query_id"]][:10])
        for cond, units in conditions(q, d, rk, P).items():
            inctx = {x for u in units for x in u["chunks"]}
            msgs = cc.build_messages(q["question"], [{"text": u["text"]} for u in units])
            rows.append({"query_id": q["query_id"], "doc_id": q["doc_id"], "question": q["question"], "gold_answers": gold[q["query_id"]],
                         "condition": cond, "messages": msgs, "n_units": len(units), "context_tokens": sum(P.n(u["text"]) for u in units),
                         "all_evidence_in_context": bool(ev) and ev <= inctx, "all_evidence_in_s2b_top10": bool(ev) and ev <= s2_top10})
    CACHE.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE / f"contexts_{part}.jsonl.gz", "wt") as h:
        for r in rows: h.write(json.dumps(r) + "\n")
    by = defaultdict(list)
    for r in rows: by[r["condition"]].append(r)
    for c, rs in by.items():
        print(f"{c:18s} n {len(rs)} tokens {np.mean([r['context_tokens'] for r in rs]):7.0f} units {np.mean([r['n_units'] for r in rs]):5.1f} evidence {100*np.mean([r['all_evidence_in_context'] for r in rs]):5.1f}", flush=True)

def read(part):
    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in gzip.open(CACHE / f"contexts_{part}.jsonl.gz", "rt")]
    llm = LLM(model=READER, tensor_parallel_size=4, max_model_len=32768, seed=42, gpu_memory_utilization=0.85)
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=64, seed=42)
    outs = llm.chat([r["messages"] for r in rows], sp, use_tqdm=True)
    with gzip.open(CACHE / f"answers_{part}.jsonl.gz", "wt") as h:
        for r, o in zip(rows, outs):
            text = o.outputs[0].text
            h.write(json.dumps({k: r[k] for k in ("query_id", "doc_id", "condition", "gold_answers", "context_tokens", "all_evidence_in_context", "all_evidence_in_s2b_top10")}
                               | {"output": text, "prompt_tokens": len(o.prompt_token_ids), "finish": o.outputs[0].finish_reason} | cc.score_answer(text, r["gold_answers"])) + "\n")
    print(f"[S7] {len(rows)} reader calls; prompt tokens {sum(len(o.prompt_token_ids) for o in outs)}", flush=True)

COMPARE = ([("diag_gold", "diag_top10", "sub"), ("diag_gold_nb", "diag_gold", "sub"), ("diag_gold_nb", "diag_top10", "sub"),
            ("diag_gold_shuffled", "diag_gold", "sub"), ("diag_gold_rand2", "diag_gold", "sub"), ("diag_gold_rand5", "diag_gold", "sub"),
            ("diag_gold_hard", "diag_gold", "sub"), ("diag_gold_hard", "diag_top10_docorder", "sub"), ("diag_top10_docorder", "diag_top10", "sub")]
           + [(f"{s}_nb_{B}", f"{s}_plain_{B}", "all") for s in RUNS for B in BUDGETS]
           + [(f"s2b_note_{B}", f"s2b_nb_{B}", "all") for B in BUDGETS] + [(f"cr_note_{B}", f"cr_nb_{B}", "all") for B in BUDGETS]
           + [(f"s2b_note_{B}", f"cr_note_{B}", "all") for B in BUDGETS] + [(f"s2b_nb_{B}", f"cr_nb_{B}", "all") for B in BUDGETS]
           + [(f"s2b_nb_{B}", f"bm25_nb_{B}", "all") for B in BUDGETS])

def score(part):
    if part == "test":
        assert (OUT / "primary_S7.json").exists(), "write and hash primary_S7.json before any test number"
    A = defaultdict(dict)
    for l in gzip.open(CACHE / f"answers_{part}.jsonl.gz", "rt"):
        r = json.loads(l); A[r["condition"]][r["query_id"]] = r
    qids = sorted(A["diag_top10"]); sub = [i for i in qids if A["diag_top10"][i]["all_evidence_in_s2b_top10"]]
    res = {"part": part, "n": len(qids), "n_all_gold_in_s2b_top10": len(sub), "f1": {}, "f1_sub": {}, "evidence": {}, "tokens": {}, "diffs": {}}
    for c in A:
        res["f1"][c] = round(100 * np.mean([A[c][i]["f1"] for i in qids]), 2)
        res["f1_sub"][c] = round(100 * np.mean([A[c][i]["f1"] for i in sub]), 2)
        res["evidence"][c] = round(100 * np.mean([A[c][i]["all_evidence_in_context"] for i in qids]), 1)
        res["tokens"][c] = round(float(np.mean([A[c][i]["context_tokens"] for i in qids])))
    for a, b, on in COMPARE:
        ids = sub if on == "sub" else qids
        bs = evalx.cluster_bootstrap_diff([A[a][i]["f1"] for i in ids], [A[b][i]["f1"] for i in ids], [A[a][i]["doc_id"] for i in ids])
        res["diffs"][f"{a} - {b} ({on})"] = {"diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"]}
        print(f"{a:16s} - {b:16s} ({on}) {evalx.fmt_diff(bs)}", flush=True)
    for c in sorted(A): print(f"{c:18s} F1 {res['f1'][c]:5.1f}  sub {res['f1_sub'][c]:5.1f}  evidence {res['evidence'][c]:5.1f}  tokens {res['tokens'][c]}", flush=True)
    (OUT / f"scores_{part}.json").write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prep", "read", "score"]); ap.add_argument("--part", default="dev")
    a = ap.parse_args(); {"prep": prep, "read": read, "score": score}[a.cmd](a.part)
